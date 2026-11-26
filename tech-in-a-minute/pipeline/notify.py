"""Optional: post the morning top N to Slack and/or Teams via incoming webhooks."""
from __future__ import annotations

import os

import requests

from .common import log

ICON = {"act now": "🟢", "watch": "🟡", "skip": "⚪"}


def post_top(cards: list[dict], n: int, date: str) -> None:
    top = cards[:n]
    if not top:
        return
    site = os.getenv("SITE_URL", "").rstrip("/")
    lines = [f"*Tech in a minute: top {len(top)} for {date}*"]
    for c in top:
        link = f"{site}/#card={c['id']}" if site else c["sources"][0]["url"]
        lines.append(f"{ICON.get(c['label'], '•')} *{c['title']}*: {c['hook']} <{link}|read card>")
    if site:
        lines.append(f"<{site}|Open the full deck>")
    text = "\n".join(lines)

    slack = os.getenv("SLACK_WEBHOOK_URL")
    if slack:
        try:
            requests.post(slack, json={"text": text}, timeout=20).raise_for_status()
            log.info("posted to Slack")
        except Exception as e:
            log.warning("Slack post failed: %s", e)

    teams = os.getenv("TEAMS_WEBHOOK_URL")
    if teams:
        # Teams workflows/incoming webhooks accept simple markdown text in a MessageCard
        md = text.replace("*", "**")
        import re
        md = re.sub(r"<([^|>]+)\|([^>]+)>", r"[\2](\1)", md).replace("\n", "\n\n")
        try:
            requests.post(teams, json={"@type": "MessageCard", "@context": "https://schema.org/extensions",
                                       "summary": "Tech in a minute", "text": md}, timeout=20).raise_for_status()
            log.info("posted to Teams")
        except Exception as e:
            log.warning("Teams post failed: %s", e)
