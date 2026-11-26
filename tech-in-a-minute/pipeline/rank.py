"""Score stories in plain code: profile match, source quality, popularity, coverage, recency."""
from __future__ import annotations

import math

from .common import Story, compile_keywords, now_utc

WEIGHTS = {"profile": 0.40, "quality": 0.20, "popularity": 0.20, "coverage": 0.10, "recency": 0.10}


class Ranker:
    def __init__(self, profile: dict):
        self.topics = [(t["name"], float(t["weight"]), compile_keywords(t["keywords"])) for t in profile["topics"]]
        self.stack = compile_keywords(profile.get("stack_keywords", []))
        self.domain = compile_keywords(profile.get("domain_keywords", []))
        self.negative = compile_keywords(profile.get("negative_keywords", []))
        self.stack_boost = float(profile.get("stack_boost", 0.15))
        self.domain_boost = float(profile.get("domain_boost", 0.1))

    def profile_match(self, title: str, text: str) -> tuple[float, str, list[str]]:
        """0..1 relevance and the best topic. Title hits count double."""
        hits: list[tuple[float, str]] = []
        matched: list[str] = []
        body = f"{title} {text[:4000]}"
        for name, w, rx in self.topics:
            if not rx:
                continue
            n_title = len(rx.findall(title))
            n_body = len(rx.findall(body))
            if n_title or n_body:
                strength = min(1.0, 0.45 + 0.25 * n_title + 0.08 * n_body)
                hits.append((w * strength, name))
                matched.append(name)
        if not hits:
            base, topic = 0.0, ""
        else:
            hits.sort(reverse=True)
            base = hits[0][0] + 0.1 * sum(h for h, _ in hits[1:3])
            topic = hits[0][1]
        if self.stack and self.stack.search(body):
            base += self.stack_boost
            matched.append("stack")
        if self.domain and self.domain.search(body):
            base += self.domain_boost
            matched.append("domain")
        if self.negative and self.negative.search(title):
            base -= 0.4
        return max(0.0, min(1.0, base)), topic, matched

    def score(self, s: Story) -> None:
        lead = s.lead
        prof, topic, matched = self.profile_match(lead.title, s.combined_text())
        age_h = max(0.0, (now_utc() - s.published).total_seconds() / 3600)
        parts = {
            "profile": prof,
            "quality": s.quality,
            "popularity": s.popularity,
            "coverage": min(1.0, (s.coverage - 1) / 3),
            "recency": math.exp(-age_h / 48),
        }
        s.score = round(sum(WEIGHTS[k] * v for k, v in parts.items()), 4)
        s.topic = topic
        s.breakdown = {k: round(v, 3) for k, v in parts.items()} | {"matched": matched}


def select(stories: list[Story], profile: dict, limit: int, per_kind: int, skip_keys: set[str],
           skip_titles: list[str], per_kind_override: dict | None = None, min_noisy: float = 0.5) -> list[Story]:
    from .dedupe import jaccard
    r = Ranker(profile)
    keep = []
    for s in stories:
        r.score(s)
        if s.breakdown["profile"] <= 0:
            continue  # off-topic for this team
        if any(i.require_match for i in s.items) and all(i.require_match for i in s.items) and s.breakdown["profile"] < min_noisy:
            continue
        if any(i.key in skip_keys for i in s.items):
            continue  # already made a card for this on a previous day
        if any(jaccard(s.lead.title, t) >= 0.6 for t in skip_titles):
            continue
        keep.append(s)
    keep.sort(key=lambda s: s.score, reverse=True)
    out, counts = [], {}
    for s in keep:
        k = s.lead.kind
        if counts.get(k, 0) >= (per_kind_override or {}).get(k, per_kind):
            continue
        counts[k] = counts.get(k, 0) + 1
        out.append(s)
    return out[: limit * 2]  # keep spares: some will be dropped for thin text or bad cards
