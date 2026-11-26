"""Daily job: collect -> dedupe -> rank -> write cards -> save JSON -> (optional) notify.

Usage:
  python -m pipeline.run                 # normal daily run
  python -m pipeline.run --dry-run       # collect + rank only, print the top stories, no LLM
  python -m pipeline.run --fixtures tests/fixtures/items.json --mock-llm   # offline test
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import datetime, timedelta, timezone

from .cards import write_card
from .collect import collect_all, enrich
from .common import ROOT, Item, load_config, log, now_utc
from .dedupe import cluster
from .llm import LLM
from .notify import post_top
from .rank import select

DATA = ROOT / "site" / "data"
STATE = ROOT / "state" / "history.json"


def load_history() -> dict:
    if STATE.exists():
        return json.loads(STATE.read_text())
    return {"keys": {}, "titles": []}


def save_history(h: dict, keep_days: int) -> None:
    cutoff = (now_utc() - timedelta(days=keep_days)).date().isoformat()
    h["keys"] = {k: d for k, d in h["keys"].items() if d >= cutoff}
    h["titles"] = [t for t in h["titles"] if t[1] >= cutoff]
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(h, indent=0))


def load_fixture_items(path: str) -> list[Item]:
    rows = json.loads(open(path, encoding="utf-8").read())
    out = []
    for r in rows:
        r = dict(r)
        hours = r.pop("hours_ago", 3)
        r["published"] = now_utc() - timedelta(hours=hours)
        out.append(Item(**r))
    return out


class MockLLM:
    """Offline stand-in that returns a valid card built from the source text (for tests)."""
    calls = 0

    def json(self, system, user):
        self.calls += 1
        title = user.split("\n", 1)[0].split(": ", 1)[-1]
        return ({"title": " ".join(title.split()[:7]), "hook": "A short test hook sentence for this story.",
                 "what": "Test card generated offline from the source text.",
                 "how": ["First step of how it works", "Second step of how it works"],
                 "why": "Lets you check the site and pipeline without an API key. Watch.",
                 "label": "watch", "type": "News", "tags": ["test"]}, "mock")


def update_index(date: str) -> None:
    idx_path = DATA / "index.json"
    idx = json.loads(idx_path.read_text()) if idx_path.exists() else {"days": []}
    days = sorted(set(idx["days"]) | {date}, reverse=True)
    idx["days"] = days[:120]  # four months of history on the site
    idx["updated"] = now_utc().isoformat(timespec="seconds")
    idx_path.write_text(json.dumps(idx, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="no LLM, just print the ranked stories")
    ap.add_argument("--fixtures", help="load items from a JSON file instead of the internet")
    ap.add_argument("--mock-llm", action="store_true", help="use a fake LLM (offline testing)")
    ap.add_argument("--no-notify", action="store_true")
    ap.add_argument("--date", help="override the output date (YYYY-MM-DD)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = load_config()
    run = cfg["run"]
    since = now_utc() - timedelta(hours=int(run["lookback_hours"]))
    date = args.date or now_utc().date().isoformat()

    items = load_fixture_items(args.fixtures) if args.fixtures else collect_all(cfg, since)
    stories = cluster(items, cfg.get("dedupe", {}))

    hist = load_history()
    picked = select(stories, cfg["profile"], int(run["max_cards_per_day"]), int(run["max_per_source_kind"]),
                    skip_keys=set(hist["keys"]), skip_titles=[t[0] for t in hist["titles"]],
                    per_kind_override=run.get("max_per_kind_override"), min_noisy=float(run.get("min_profile_noisy", 0.5)))

    if args.dry_run:
        for s in picked:
            print(f"{s.score:.3f}  [{s.lead.kind:10}] {s.lead.title[:90]}  {s.breakdown}")
        return 0

    llm = MockLLM() if args.mock_llm else LLM(cfg["llm"])
    audience = cfg["profile"]["audience"]
    min_words = int(run["min_source_words"])
    cards: list[dict] = []
    thin = rejected = 0
    for s in picked:
        if len(cards) >= int(run["max_cards_per_day"]):
            break
        if not args.fixtures:
            enrich(s.lead, min_words)
        if len(s.combined_text().split()) < min_words:
            log.info("skip (thin source text): %s", s.lead.title[:70])
            thin += 1
            continue
        card = write_card(s, llm, audience)
        if card:
            cards.append(card)
            for it in s.items:
                hist["keys"][it.key] = date
            hist["titles"].append([s.lead.title, date])
        else:
            rejected += 1

    # within a day: act now > watch > skip, then score
    rank = {"act now": 0, "watch": 1, "skip": 2}
    cards.sort(key=lambda c: (rank.get(c["label"], 1), -c["score"]))

    DATA.joinpath("days").mkdir(parents=True, exist_ok=True)
    out = DATA / "days" / f"{date}.json"
    if out.exists():  # re-run on the same day: keep earlier cards too
        prev = json.loads(out.read_text()).get("cards", [])
        ids = {c["id"] for c in cards}
        cards = cards + [c for c in prev if c["id"] not in ids]
    out.write_text(json.dumps({"date": date, "generated_at": now_utc().isoformat(timespec="seconds"),
                               "cards": cards}, indent=1, ensure_ascii=False))
    update_index(date)
    if not args.fixtures:
        save_history(hist, int(run["history_days"]))
    log.info("wrote %d cards to %s (%d LLM calls)", len(cards), out.relative_to(ROOT), llm.calls)

    llm_errors = getattr(llm, "errors", [])
    summary = [
        "## Tech in a minute run",
        f"- Items collected: **{len(items)}** (from {len({i.source for i in items})} sources)",
        f"- Stories after merging duplicates: **{len(stories)}**",
        f"- On-topic stories picked for cards: **{len(picked)}**",
        f"- Skipped for too little source text: {thin}",
        f"- Card failed (LLM error or broke the rules twice): {rejected}",
        f"- **Cards written: {len(cards)}** ({llm.calls} LLM calls)",
    ]
    from .cards import REJECTIONS
    from .llm import model_notes
    if llm_errors:
        summary.append(f"- Last LLM error: `{llm_errors[-1][:400]}`")
    for m, note in list(model_notes.items())[:6]:
        summary.append(f"  - `{m}`: {note[:200]}")
    if REJECTIONS:
        summary.append(f"- Example rule failures: `{' | '.join(REJECTIONS[:3])}`")
    if not os.getenv("GEMINI_API_KEY") and not args.mock_llm:
        summary.append("- **GEMINI_API_KEY is not set.** Add it under Settings > Secrets and variables > Actions.")
    print("\n".join(summary))
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write("\n".join(summary) + "\n")

    if not args.no_notify and not args.fixtures and cards:
        post_top(cards, int(cfg.get("notify", {}).get("top_n", 5)), date)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
