"""Collect raw items from every configured source. No LLM here.

Each collector is isolated: if one source fails, it is logged and skipped.
"""
from __future__ import annotations

import math
import os
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime

import feedparser

from .common import Item, html_to_text, http_get, log, now_utc, truncate_words


def _pop(value: float, scale: float) -> float:
    """Map points/stars/upvotes onto 0..1 on a log scale (scale = value that maps to ~1)."""
    if not value or value <= 0:
        return 0.0
    return min(1.0, math.log1p(value) / math.log1p(scale))


def _entry_time(e) -> datetime | None:
    for k in ("published_parsed", "updated_parsed", "created_parsed"):
        t = e.get(k)
        if t:
            return datetime(*t[:6], tzinfo=timezone.utc)
    for k in ("published", "updated"):
        if e.get(k):
            try:
                d = parsedate_to_datetime(e[k])
                return d if d.tzinfo else d.replace(tzinfo=timezone.utc)
            except Exception:
                pass
    return None


def collect_rss(cfg: dict, since: datetime) -> list[Item]:
    out: list[Item] = []
    for src in cfg.get("rss", []):
        try:
            r = http_get(src["url"], timeout=25)
            feed = feedparser.parse(r.content)
            n = 0
            for e in feed.entries:
                when = _entry_time(e)
                if not when or when < since or not e.get("link"):
                    continue
                body = ""
                if e.get("content"):
                    body = " ".join(c.get("value", "") for c in e.content)
                body = body or e.get("summary", "")
                out.append(Item(
                    title=html_to_text(e.get("title", "")),
                    url=e.link,
                    source=src["name"],
                    kind="rss",
                    published=when,
                    text=truncate_words(html_to_text(body), 1500),
                    quality=float(src.get("quality", 0.6)),
                    require_match=bool(src.get("require_match", False)),
                ))
                n += 1
            log.info("rss %-20s %d items", src["name"], n)
        except Exception as ex:
            log.warning("rss %s failed: %s", src.get("name"), ex)
    return out


def collect_arxiv(cfg: dict, since: datetime) -> list[Item]:
    c = cfg.get("arxiv") or {}
    if not c.get("enabled"):
        return []
    q = "+OR+".join(f"cat:{cat}" for cat in c.get("categories", ["cs.CL"]))
    url = (f"https://export.arxiv.org/api/query?search_query={q}&sortBy=submittedDate"
           f"&sortOrder=descending&max_results={int(c.get('max_results', 100))}")
    try:
        feed = feedparser.parse(http_get(url, timeout=40).content)
    except Exception as ex:
        log.warning("arxiv failed: %s", ex)
        return []
    out = []
    for e in feed.entries:
        when = _entry_time(e)
        # arXiv announces in batches; allow an extra day of slack
        if not when or when < since - timedelta(days=1):
            continue
        out.append(Item(
            title=" ".join(e.title.split()),
            url=e.link,
            source="arXiv",
            kind="arxiv",
            published=when,
            text=" ".join(e.get("summary", "").split()),
            quality=float(c.get("quality", 0.6)),
            require_match=bool(c.get("require_match", True)),
        ))
    log.info("arxiv %d items", len(out))
    return out


def collect_hf_papers(cfg: dict, since: datetime) -> list[Item]:
    c = cfg.get("huggingface_papers") or {}
    if not c.get("enabled"):
        return []
    out = []
    try:
        data = http_get("https://huggingface.co/api/daily_papers?limit=100", timeout=30).json()
    except Exception as ex:
        log.warning("hf papers failed: %s", ex)
        return []
    for row in data:
        p = row.get("paper", row)
        up = int(p.get("upvotes") or row.get("upvotes") or 0)
        if up < int(c.get("min_upvotes", 0)):
            continue
        ts = row.get("publishedAt") or p.get("publishedAt")
        try:
            when = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        except Exception:
            continue
        if when < since - timedelta(days=1):
            continue
        pid = p.get("id")
        out.append(Item(
            title=" ".join((p.get("title") or row.get("title") or "").split()),
            url=f"https://arxiv.org/abs/{pid}" if pid else row.get("url", ""),
            source="Hugging Face Papers",
            kind="hf_papers",
            published=when,
            text=" ".join((p.get("summary") or row.get("summary") or "").split()),
            quality=float(c.get("quality", 0.8)),
            popularity=_pop(up, 100),
            extra={"upvotes": up, "hf_url": f"https://huggingface.co/papers/{pid}" if pid else ""},
        ))
    log.info("hf papers %d items", len(out))
    return out


def collect_hackernews(cfg: dict, since: datetime) -> list[Item]:
    c = cfg.get("hackernews") or {}
    if not c.get("enabled"):
        return []
    ts = int(since.timestamp())
    url = ("https://hn.algolia.com/api/v1/search?tags=story&hitsPerPage=100"
           f"&numericFilters=created_at_i>{ts},points>={int(c.get('min_points', 50))}")
    try:
        hits = http_get(url, timeout=25).json().get("hits", [])
    except Exception as ex:
        log.warning("hackernews failed: %s", ex)
        return []
    out = []
    for h in hits:
        link = h.get("url") or f"https://news.ycombinator.com/item?id={h['objectID']}"
        out.append(Item(
            title=h.get("title", ""),
            url=link,
            source="Hacker News",
            kind="hackernews",
            published=datetime.fromtimestamp(h["created_at_i"], tz=timezone.utc),
            text=html_to_text(h.get("story_text") or ""),
            quality=float(c.get("quality", 0.6)),
            popularity=_pop(h.get("points", 0), 800),
            require_match=bool(c.get("require_match", True)),
            extra={"points": h.get("points", 0),
                   "hn_url": f"https://news.ycombinator.com/item?id={h['objectID']}"},
        ))
    log.info("hackernews %d items", len(out))
    return out


def collect_github(cfg: dict, since: datetime) -> list[Item]:
    """'Trending' approximation: new repos with the most stars (GitHub has no trending API)."""
    c = cfg.get("github") or {}
    if not c.get("enabled"):
        return []
    created = (now_utc() - timedelta(days=int(c.get("created_within_days", 7)))).strftime("%Y-%m-%d")
    q = f"created:>{created} stars:>={int(c.get('min_stars', 100))}"
    headers = {"Accept": "application/vnd.github+json"}
    if os.getenv("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"
    try:
        repos = http_get("https://api.github.com/search/repositories", headers=headers, timeout=25,
                         params={"q": q, "sort": "stars", "order": "desc", "per_page": 40}).json().get("items", [])
    except Exception as ex:
        log.warning("github failed: %s", ex)
        return []
    out = []
    for r in repos:
        desc = r.get("description") or ""
        topics = " ".join(r.get("topics") or [])
        out.append(Item(
            title=f"{r['full_name']}: {desc}"[:200] if desc else r["full_name"],
            url=r["html_url"],
            source="GitHub",
            kind="github",
            # treat "now" as its news date: it is trending today
            published=now_utc(),
            text=f"{desc} Topics: {topics}. Language: {r.get('language') or 'n/a'}.",
            quality=float(c.get("quality", 0.6)),
            popularity=_pop(r.get("stargazers_count", 0), 5000),
            require_match=bool(c.get("require_match", True)),
            extra={"stars": r.get("stargazers_count", 0), "full_name": r["full_name"]},
        ))
    log.info("github %d items", len(out))
    return out


def collect_all(cfg: dict, since: datetime) -> list[Item]:
    src = cfg["sources"]
    items = []
    for fn in (collect_rss, collect_arxiv, collect_hf_papers, collect_hackernews, collect_github):
        items += fn(src, since)
    items = [i for i in items if i.title and i.url]
    log.info("collected %d items total", len(items))
    return items


# ---------- enrichment: fetch fuller text for the few stories that made the cut ----------

def enrich(item: Item, min_words: int) -> None:
    """Make sure the lead item has enough real source text for the card writer."""
    if len(item.text.split()) >= max(min_words, 150):
        return
    try:
        if item.kind == "github":
            name = item.extra.get("full_name")
            headers = {"Accept": "application/vnd.github.raw"}
            if os.getenv("GITHUB_TOKEN"):
                headers["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"
            readme = http_get(f"https://api.github.com/repos/{name}/readme", headers=headers, timeout=20).text
            item.text = (item.text + " " + truncate_words(html_to_text(readme), 1200)).strip()
            return
        if "news.ycombinator.com" in item.url:
            return
        r = http_get(item.url, timeout=20)
        if "html" not in r.headers.get("content-type", ""):
            return
        page = r.text
        # prefer <article> / <main> if present
        import re
        m = re.search(r"<article\b.*?</article>", page, re.S | re.I) or re.search(r"<main\b.*?</main>", page, re.S | re.I)
        body = html_to_text(m.group(0) if m else page)
        if len(body.split()) > len(item.text.split()):
            item.text = truncate_words(body, 1500)
    except Exception as ex:
        log.info("enrich failed for %s: %s", item.url, ex)
