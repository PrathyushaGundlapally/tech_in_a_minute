"""Tiny LLM client: Gemini (free tier) -> Groq -> Ollama. Model names come from config."""
from __future__ import annotations

import json
import os
import re
import time

import requests

from .common import log


class LLMError(Exception):
    pass


def _extract_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise LLMError("no JSON object in response")
        return json.loads(m.group(0))


GEMINI_FALLBACKS = ["gemini-flash-latest", "gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"]
_gemini_bad: set[str] = set()      # model names that don't exist for this key
_gemini_good: list[str] = []       # last model that worked goes first next time
TRANSIENT = (" 429", " 500", " 502", " 503", " 504", "timed out", "Timeout", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "high demand")


def _is_transient(msg: str) -> bool:
    return any(t in msg for t in TRANSIENT)


def _gemini(system: str, user: str, c: dict) -> str:
    """Try the configured model, then other Flash models.

    404 -> that name is skipped for the rest of the run.
    503/429/timeout (Google overloaded) -> wait and retry, then move on to the next model,
    because the lighter models are often free when the main one is busy.
    """
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise LLMError("GEMINI_API_KEY not set")
    names = _gemini_good + [c["gemini_model"]] + GEMINI_FALLBACKS
    names = list(dict.fromkeys(names))
    last = None
    for model in names:
        if model in _gemini_bad:
            continue
        for wait in (0, 15, 40):
            if wait:
                log.info("gemini %s busy, waiting %ss", model, wait)
                time.sleep(wait)
            try:
                out = _gemini_call(system, user, c, key, model)
                _gemini_good[:] = [model]
                return out
            except requests.RequestException as e:   # timeouts, connection resets
                last = LLMError(f"gemini {model} timed out: {e}")
            except LLMError as e:
                msg = str(e)
                if " 404" in msg or "not found" in msg.lower():
                    log.warning("gemini model %s not available, trying next", model)
                    _gemini_bad.add(model)
                    last = e
                    break
                if not _is_transient(msg):
                    raise
                last = e
        else:
            log.warning("gemini %s still busy after retries, trying next model", model)
    raise LLMError(f"all Gemini models failed: {last}")


def _gemini_call(system: str, user: str, c: dict, key: str, model: str) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {"temperature": c.get("temperature", 0.3),
                             "responseMimeType": "application/json", "maxOutputTokens": 4096},
    }
    r = requests.post(url, json=body, headers={"x-goog-api-key": key}, timeout=60)
    if r.status_code != 200:
        raise LLMError(f"gemini {model} {r.status_code}: {r.text[:300]}")
    data = r.json()
    try:
        return "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
    except (KeyError, IndexError):
        raise LLMError(f"gemini empty response: {str(data)[:300]}")


def _groq(system: str, user: str, c: dict) -> str:
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise LLMError("GROQ_API_KEY not set")
    r = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={"model": c["groq_model"], "temperature": c.get("temperature", 0.3),
              "response_format": {"type": "json_object"},
              "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
        timeout=90,
    )
    if r.status_code != 200:
        raise LLMError(f"groq {r.status_code}: {r.text[:300]}")
    return r.json()["choices"][0]["message"]["content"]


def _ollama(system: str, user: str, c: dict) -> str:
    base = os.getenv("OLLAMA_URL", c.get("ollama_url", "http://localhost:11434"))
    try:
        r = requests.post(f"{base}/api/chat", timeout=300, json={
            "model": c["ollama_model"], "stream": False, "format": "json",
            "options": {"temperature": c.get("temperature", 0.3)},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
    except requests.RequestException as e:
        raise LLMError(f"ollama unreachable: {e}")
    if r.status_code != 200:
        raise LLMError(f"ollama {r.status_code}: {r.text[:300]}")
    return r.json()["message"]["content"]


PROVIDERS = {"gemini": _gemini, "groq": _groq, "ollama": _ollama}


class LLM:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.order = [p for p in cfg.get("order", ["gemini", "groq", "ollama"]) if p in PROVIDERS]
        self.dead: set[str] = set()   # providers that hard-failed this run (no key, quota gone)
        self.gap = float(cfg.get("seconds_between_calls", 6))
        self._last = 0.0
        self.calls = 0
        self.errors: list[str] = []
        self.fails: dict[str, int] = {}

    def json(self, system: str, user: str) -> tuple[dict, str]:
        errors = []
        for name in self.order:
            if name in self.dead:
                continue
            wait = self.gap - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            try:
                self.calls += 1
                out = _extract_json(PROVIDERS[name](system, user, self.cfg)), name
                self.fails[name] = 0
                return out
            except (LLMError, json.JSONDecodeError, requests.RequestException) as e:
                msg = str(e)
                errors.append(f"{name}: {msg[:200]}")
                if any(x in msg for x in ("not set", "unreachable", " 401", " 403", "API_KEY_INVALID")):
                    self.dead.add(name)
                    continue
                self.fails[name] = self.fails.get(name, 0) + 1
                if self.fails[name] >= 3:
                    log.warning("%s failed 3 stories in a row, not using it for the rest of this run", name)
                    self.dead.add(name)
        self.errors += errors
        raise LLMError("; ".join(errors) or "no LLM provider configured")
