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


def _gemini(system: str, user: str, c: dict) -> str:
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise LLMError("GEMINI_API_KEY not set")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{c['gemini_model']}:generateContent"
    body = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {"temperature": c.get("temperature", 0.3),
                             "responseMimeType": "application/json", "maxOutputTokens": 4096},
    }
    r = requests.post(url, json=body, headers={"x-goog-api-key": key}, timeout=90)
    if r.status_code != 200:
        raise LLMError(f"gemini {r.status_code}: {r.text[:300]}")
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

    def json(self, system: str, user: str) -> tuple[dict, str]:
        errors = []
        for name in self.order:
            if name in self.dead:
                continue
            for attempt in range(2):
                wait = self.gap - (time.time() - self._last)
                if wait > 0:
                    time.sleep(wait)
                self._last = time.time()
                try:
                    self.calls += 1
                    return _extract_json(PROVIDERS[name](system, user, self.cfg)), name
                except (LLMError, json.JSONDecodeError, requests.RequestException) as e:
                    msg = str(e)
                    errors.append(f"{name}: {msg[:160]}")
                    if "not set" in msg or "unreachable" in msg:
                        self.dead.add(name)
                        break
                    if " 429" in msg or "429:" in msg or "RESOURCE_EXHAUSTED" in msg:
                        if attempt == 0:
                            time.sleep(30)
                            continue
                        self.dead.add(name)
                    break
        raise LLMError("; ".join(errors) or "no LLM provider configured")
