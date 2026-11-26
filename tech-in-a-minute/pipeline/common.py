"""Shared helpers: config, HTTP, text cleanup, keyword matching."""
from __future__ import annotations

import html
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode

import requests
import yaml

ROOT = Path(__file__).resolve().parent.parent
log = logging.getLogger("tim")

UA = "tech-in-a-minute/1.0 (+https://github.com)"
SESSION = requests.Session()
SESSION.headers["User-Agent"] = UA


def load_config(path: Path | None = None) -> dict:
    with open(path or ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def http_get(url: str, *, timeout: int = 20, retries: int = 2, **kw) -> requests.Response:
    last = None
    for attempt in range(retries + 1):
        try:
            r = SESSION.get(url, timeout=timeout, **kw)
            if r.status_code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(2 * (attempt + 1))
                continue
            r.raise_for_status()
            return r
        except requests.RequestException as e:  # noqa: PERF203
            last = e
            if attempt < retries:
                time.sleep(2 * (attempt + 1))
    raise last  # type: ignore[misc]


_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")
_DROP_BLOCKS = re.compile(
    r"<(script|style|noscript|svg|nav|footer|header|aside|form|iframe)\b.*?</\1>", re.S | re.I
)


def html_to_text(s: str) -> str:
    s = _DROP_BLOCKS.sub(" ", s or "")
    s = re.sub(r"<(br|p|div|li|h\d)\b[^>]*>", "\n", s, flags=re.I)
    s = _TAG.sub(" ", s)
    s = html.unescape(s)
    return _WS.sub(" ", s).strip()


def words(s: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9][A-Za-z0-9'’\-\.%/+]*", s or "")


def word_count(s: str) -> int:
    return len(words(s))


def truncate_words(s: str, n: int) -> str:
    w = (s or "").split()
    return " ".join(w[:n])


_TRACKING = {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "ref", "source", "fbclid", "gclid"}


def normalize_url(url: str) -> str:
    try:
        p = urlsplit(url.strip())
        q = urlencode([(k, v) for k, v in parse_qsl(p.query) if k.lower() not in _TRACKING])
        host = p.netloc.lower().removeprefix("www.")
        path = p.path.rstrip("/")
        if host in ("arxiv.org",):
            path = re.sub(r"^/(pdf|html)/", "/abs/", path)
            path = re.sub(r"v\d+$", "", path).removesuffix(".pdf")
        return urlunsplit(("https", host, path, q, ""))
    except Exception:
        return url


def compile_keywords(keywords: list[str]) -> re.Pattern | None:
    kws = [k.strip() for k in keywords or [] if k.strip()]
    if not kws:
        return None
    alts = sorted((re.escape(k) for k in kws), key=len, reverse=True)
    return re.compile(r"(?<![A-Za-z0-9])(" + "|".join(alts) + r")(?![A-Za-z0-9])", re.I)


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class Item:
    """One collected article/paper/repo/post."""
    title: str
    url: str
    source: str                 # display name, e.g. "Hugging Face"
    kind: str                   # rss | arxiv | hf_papers | hackernews | github
    published: datetime
    text: str = ""              # whatever body text we have so far
    quality: float = 0.5
    popularity: float = 0.0     # 0..1, normalised points/stars/upvotes
    require_match: bool = False
    extra: dict = field(default_factory=dict)

    @property
    def key(self) -> str:
        return normalize_url(self.url)


@dataclass
class Story:
    """A cluster of items about the same thing."""
    items: list[Item]
    score: float = 0.0
    topic: str = ""
    breakdown: dict = field(default_factory=dict)

    @property
    def lead(self) -> Item:
        return max(self.items, key=lambda i: (i.quality, len(i.text)))

    @property
    def coverage(self) -> int:
        return len({i.source for i in self.items})

    @property
    def published(self) -> datetime:
        return min(i.published for i in self.items)

    @property
    def popularity(self) -> float:
        return max(i.popularity for i in self.items)

    @property
    def quality(self) -> float:
        return max(i.quality for i in self.items)

    def combined_text(self) -> str:
        return " ".join(f"{i.title}. {i.text}" for i in self.items)
