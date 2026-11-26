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


GEMINI_FALLBACKS = ["gemini-flash-latest", "gemini-flash-lite-latest", "gemini-2.5-flash", "gemini-2.5-flash-lite"]
_SKIP_WORDS = ("image", "tts", "audio", "live", "embedding", "vision", "exp", "preview", "computer", "robotics", "native")
_gemini_models: list[str] | None = None   # discovered once per run
_gemini_bad: set[str] = set()             # names that 404 or have no free quota
_gemini_good: list[str] = []              # last model that worked goes first next time
model_notes: dict[str, str] = {}          # model -> last error, shown in the run summary
TRANSIENT = (" 500", " 502", " 503", " 504", "timed out", "Timeout", "UNAVAILABLE", "high demand", "empty response")


def _is_transient(msg: str) -> bool:
    return any(t in msg for t in TRANSIENT)


def _discover_gemini(key: str, configured: str) -> list[str]:
    """Ask Google which models this key can use, so retired names never break the job."""
    names: list[str] = []
    try:
        url = "https://generativelanguage.googleapis.com/v1beta/models?pageSize=1000"
        r = requests.get(url, headers={"x-goog-api-key": key}, timeout=30)
        r.raise_for_status()
        for m in r.json().get("models", []):
            n = m.get("name", "").removeprefix("models/")
            if "generateContent" not in m.get("supportedGenerationMethods", []):
                continue
            if "flash" not in n or any(w in n for w in _SKIP_WORDS):
                continue
            names.append(n)
    except Exception as e:  # discovery is a nice-to-have
        log.warning("could not list Gemini models: %s", e)

    def rank(n: str):
        # newest version first, full Flash before Lite
        m = re.search(r"(\d+)(?:\.(\d+))?", n)
        major, minor = (int(m.group(1)), int(m.group(2) or 0)) if m else (0, 0)
        return (-major, -minor, "lite" in n, len(n), n)

    found = sorted(set(names), key=rank)
    order = [configured] + [n for n in found if n.endswith("-latest")] + found + GEMINI_FALLBACKS
    order = list(dict.fromkeys(order))
    if names:
        order = [n for n in order if n in names or n == configured]
    log.info("Gemini models to try: %s", ", ".join(order[:8]))
    return order[:8]


def _gemini(system: str, user: str, c: dict) -> str:
    """Try available Flash models in order.

    404 / no free quota -> skip that model for the rest of the run.
    503 / timeout / empty reply (Google busy) -> one retry, then the next model.
    """
    global _gemini_models
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise LLMError("GEMINI_API_KEY not set")
    if _gemini_models is None:
        _gemini_models = _discover_gemini(key, c["gemini_model"])
    names = list(dict.fromkeys(_gemini_good + _gemini_models))
    for model in names:
        if model in _gemini_bad:
            continue
        for wait in (0, 20):
            if wait:
                time.sleep(wait)
            try:
                out = _gemini_call(system, user, c, key, model)
                _gemini_good[:] = [model]
                return out
            except requests.RequestException as e:
                msg = f"timed out: {e}"
            except LLMError as e:
                msg = str(e)
            model_notes[model] = msg[:220]
            if " 404" in msg or " 400" in msg:
                _gemini_bad.add(model)
                break
            if " 429" in msg or "RESOURCE_EXHAUSTED" in msg:
                # per-minute limit -> wait once; per-day / zero quota -> give up on this model
                if "PerDay" in msg or "per day" in msg.lower() or "limit: 0" in msg or wait:
                    _gemini_bad.add(model)
                    break
                time.sleep(40)
                continue
            if " 401" in msg or " 403" in msg or "API_KEY_INVALID" in msg:
                raise LLMError(msg)
            if not _is_transient(msg):
                break
        log.warning("gemini %s failed: %s", model, model_notes.get(model, "")[:160])
    raise LLMError("all Gemini models failed this time: " +
                   " | ".join(f"{m}: {model_notes.get(m, '')[:120]}" for m in names[:4]))


def _gemini_call(system: str, user: str, c: dict, key: str, model: str) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {"temperature": c.get("temperature", 0.3),
                             "responseMimeType": "application/json", "maxOutputTokens": 8192},
    }
    r = requests.post(url, json=body, headers={"x-goog-api-key": key}, timeout=75)
    if r.status_code != 200:
        raise LLMError(f"gemini {model} {r.status_code}: {r.text[:400]}")
    data = r.json()
    cand = (data.get("candidates") or [{}])[0]
    text = "".join(p.get("text", "") for p in (cand.get("content") or {}).get("parts", []) if not p.get("thought"))
    if not text.strip():
        raise LLMError(f"gemini {model} empty response (finishReason={cand.get('finishReason')}, "
                       f"block={data.get('promptFeedback', {}).get('blockReason')})")
    return text


_groq_model: str | None = None


def _groq_pick(key: str, configured: str) -> str:
    """If the configured Groq model was retired, pick a current large chat model instead."""
    try:
        r = requests.get("https://api.groq.com/openai/v1/models", headers={"Authorization": f"Bearer {key}"}, timeout=30)
        ids = [m["id"] for m in r.json().get("data", []) if m.get("active", True)]
    except Exception:
        return configured
    if configured in ids:
        return configured
    pref = ["gpt-oss-120b", "llama-4-maverick", "llama-3.3-70b", "qwen3-32b", "kimi-k2", "llama"]
    for p in pref:
        for i in ids:
            if p in i and not any(w in i for w in ("guard", "whisper", "tts", "prompt")):
                log.info("groq model %s not available, using %s", configured, i)
                return i
    return configured


def _groq(system: str, user: str, c: dict) -> str:
    global _groq_model
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise LLMError("GROQ_API_KEY not set")
    if _groq_model is None:
        _groq_model = _groq_pick(key, c["groq_model"])
    r = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={"model": _groq_model, "temperature": c.get("temperature", 0.3),
              "response_format": {"type": "json_object"},
              "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
        timeout=90,
    )
    if r.status_code == 429:
        time.sleep(20)
        raise LLMError(f"groq busy 429: {r.text[:200]}")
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
                if self.fails[name] >= 6:
                    log.warning("%s failed 6 stories in a row, not using it for the rest of this run", name)
                    self.dead.add(name)
                elif all(p in self.dead or p == name for p in self.order):
                    time.sleep(30)  # nothing else to fall back on: give Google a moment before the next story
        self.errors += errors
        raise LLMError("; ".join(errors) or "no LLM provider configured")
