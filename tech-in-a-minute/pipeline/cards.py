"""Turn a story into a short, strict card. Code enforces the rules; the LLM only writes."""
from __future__ import annotations

import hashlib
import json
import re

from .common import Story, log, truncate_words, word_count
from .llm import LLM, LLMError

LABELS = ("act now", "watch", "skip")
REJECTIONS: list[str] = []   # why cards failed validation, for the run summary
TYPES = ("Release", "Paper", "Tool", "Technique", "News", "Buzzword")

LIMITS = {"title": 9, "hook": 22, "what": 40, "how_bullet": 18, "how_total": 48, "why": 38, "total": 150}

FILLER = [
    "game-changer", "game changer", "revolutionize", "revolutionise", "revolutionary", "groundbreaking",
    "cutting-edge", "cutting edge", "in today's", "delve", "landscape", "paradigm shift", "seamless",
    "seamlessly", "unlock the power", "unleash", "harness the power", "it's worth noting", "it is worth noting",
    "in conclusion", "a testament to", "ever-evolving", "dive into", "deep dive", "supercharge",
    "next-level", "transformative", "stay tuned", "exciting", "robust and scalable", "leverage the power",
    "the world of", "elevate", "empower",
]
_FILLER_RX = re.compile(r"(?<![a-z])(" + "|".join(re.escape(f) for f in FILLER) + r")(?![a-z])", re.I)

SYSTEM = """You write "Tech in a minute" cards: tiny explainers a busy engineer reads in under 90 seconds.

Audience: {audience}

Hard rules:
- Use ONLY facts in the SOURCE text. If the source does not say it, do not write it. No invented numbers, names, dates or benchmarks.
- Plain words. Explain any jargon in the same sentence. No hype, no marketing words, no exclamation marks.
- Word caps (strict): title <= 9, hook <= 22 (one sentence a colleague could repeat aloud), what <= 40,
  how = 2 or 3 bullets of <= 18 words each, why <= 38. Whole card <= 150 words.
- why = what changes for this audience's work, concretely. End with whether to act now, watch, or skip.
- label: "act now" (usable today by this audience), "watch" (important, not yet actionable), "skip" (minor for them).
- type: one of Release, Paper, Tool, Technique, News, Buzzword.
- tags: 1 to 3 short lowercase tags.
- Return ONLY a JSON object with keys: title, hook, what, how, why, label, type, tags.

Example card 1:
{ex1}

Example card 2:
{ex2}
"""

EX1 = {
    "title": "Speculative decoding",
    "hook": "A small model drafts the answer, the big model only checks it, so replies come out faster.",
    "what": "A way to speed up text generation from a large language model without changing what it would have written.",
    "how": ["A small, fast model guesses the next several words",
            "The large model checks all the guesses in one pass",
            "Correct guesses are kept; at the first wrong one the large model takes over"],
    "why": "Explains why many model servers got faster recently. Useful if you host your own models; nothing to do if you only call an API. Watch.",
    "label": "watch", "type": "Technique", "tags": ["inference", "latency"],
}
EX2 = {
    "title": "MCP servers for your internal tools",
    "hook": "Wrap a tool once as an MCP server and any MCP-aware assistant or agent can use it.",
    "what": "Model Context Protocol is an open standard for how AI apps call outside tools and data. Think of it as USB-C for AI integrations.",
    "how": ["You run a small server that lists tools, like 'search tickets'",
            "An MCP-aware client discovers those tools and calls them",
            "One server works across many assistants and IDEs"],
    "why": "If your team builds agents, one MCP server per data source replaces custom glue for each app. Act now if you are building agents.",
    "label": "act now", "type": "Buzzword", "tags": ["agents", "mcp"],
}


def system_prompt(audience: str) -> str:
    return SYSTEM.format(audience=audience.strip(), ex1=json.dumps(EX1, indent=1), ex2=json.dumps(EX2, indent=1))


def user_prompt(story: Story, errors: list[str] | None = None) -> str:
    lead = story.lead
    parts = [f"SOURCE ({lead.source}, {lead.published:%Y-%m-%d}): {lead.title}\n{truncate_words(lead.text, 900)}"]
    for it in story.items:
        if it is lead or not it.text:
            continue
        parts.append(f"ALSO COVERED BY {it.source}: {it.title}\n{truncate_words(it.text, 200)}")
        if len(parts) >= 3:
            break
    msg = "\n\n".join(parts) + "\n\nWrite one card as JSON."
    if errors:
        msg += "\n\nYour previous card broke these rules, fix them all:\n- " + "\n- ".join(errors)
    return msg


_NUM = re.compile(r"\d+(?:[.,]\d+)?")


def validate(card: dict, source_text: str) -> list[str]:
    errs: list[str] = []
    for k in ("title", "hook", "what", "why", "label", "type"):
        if not isinstance(card.get(k), str) or not card[k].strip():
            errs.append(f"'{k}' must be a non-empty string")
    how = card.get("how")
    if isinstance(how, str):
        how = [h.strip(" -•") for h in re.split(r"\n|(?<=\.)\s+(?=[A-Z])", how) if h.strip()]
        card["how"] = how
    if not isinstance(how, list) or not 2 <= len(how) <= 3 or not all(isinstance(h, str) and h.strip() for h in how):
        errs.append("'how' must be a list of 2 or 3 short bullet strings")
        how = []
    if errs:
        return errs

    card["label"] = card["label"].strip().lower()
    if card["label"] not in LABELS:
        errs.append(f"label must be one of {LABELS}")
    t = card["type"].strip().title()
    card["type"] = next((x for x in TYPES if x.lower() == t.lower()), t)
    if card["type"] not in TYPES:
        errs.append(f"type must be one of {TYPES}")
    tags = card.get("tags") or []
    card["tags"] = [str(x).lower().strip()[:24] for x in tags if str(x).strip()][:3] if isinstance(tags, list) else []

    for k in ("title", "hook", "what", "why"):
        n = word_count(card[k])
        if n > LIMITS[k]:
            errs.append(f"'{k}' has {n} words, max {LIMITS[k]}")
    for i, h in enumerate(how):
        n = word_count(h)
        if n > LIMITS["how_bullet"]:
            errs.append(f"how bullet {i + 1} has {n} words, max {LIMITS['how_bullet']}")
    if sum(word_count(h) for h in how) > LIMITS["how_total"]:
        errs.append(f"'how' bullets total more than {LIMITS['how_total']} words")
    total = sum(word_count(card[k]) for k in ("title", "hook", "what", "why")) + sum(word_count(h) for h in how)
    if total > LIMITS["total"]:
        errs.append(f"card has {total} words, max {LIMITS['total']}")

    blob = " ".join([card["title"], card["hook"], card["what"], card["why"], *how])
    bad = sorted({m.group(0).lower() for m in _FILLER_RX.finditer(blob)})
    if bad:
        errs.append("remove filler/hype words: " + ", ".join(bad))
    if "!" in blob:
        errs.append("no exclamation marks")

    # grounding: every number in the card must appear in the source text
    src_nums = {n.replace(",", "") for n in _NUM.findall(source_text)}
    invented = sorted({n for n in (x.replace(",", "") for x in _NUM.findall(blob)) if n not in src_nums})
    if invented:
        errs.append("these numbers are not in the source, remove them: " + ", ".join(invented))
    return errs


def links_for(story: Story) -> list[dict]:
    seen, out = set(), []
    for it in sorted(story.items, key=lambda i: -i.quality):
        for name, url in ((it.source, it.url), ("HN discussion", it.extra.get("hn_url")),
                          ("HF paper page", it.extra.get("hf_url"))):
            if url and url not in seen:
                seen.add(url)
                out.append({"name": name, "url": url})
    return out[:4]


def write_card(story: Story, llm: LLM, audience: str) -> dict | None:
    source = story.combined_text()
    system = system_prompt(audience)
    errors = None
    for attempt in range(2):  # one try + one retry, then drop
        try:
            card, provider = llm.json(system, user_prompt(story, errors))
        except LLMError as e:
            log.warning("LLM failed for %r: %s", story.lead.title[:60], e)
            return None
        errors = validate(card, source)
        if not errors:
            lead = story.lead
            return {
                "id": hashlib.sha1(lead.key.encode()).hexdigest()[:12],
                "title": card["title"].strip(), "hook": card["hook"].strip(), "what": card["what"].strip(),
                "how": [h.strip() for h in card["how"]], "why": card["why"].strip(),
                "label": card["label"], "type": card["type"], "tags": card["tags"],
                "topic": story.topic, "score": story.score,
                "published": story.published.isoformat(timespec="seconds"),
                "sources": links_for(story), "model": f"{provider}",
            }
        log.info("card rejected (attempt %d) for %r: %s", attempt + 1, story.lead.title[:60], errors)
        REJECTIONS.append("; ".join(errors)[:200])
    return None
