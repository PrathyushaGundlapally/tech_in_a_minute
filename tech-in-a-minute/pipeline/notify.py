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
        # Teams "Workflows" webhooks (Power Automate) expect an Adaptive Card wrapped in a message.
        body = [{"type": "TextBlock", "size": "Large", "weight": "Bolder", "wrap": True,
                 "text": f"Tech in a minute: top {len(top)} for {date}"}]
        for c in top:
            link = f"{site}/#card={c['id']}" if site else c["sources"][0]["url"]
            body.append({"type": "TextBlock", "wrap": True, "spacing": "Medium",
                         "text": f"{ICON.get(c['label'], '•')} **[{c['title']}]({link})**"})
            body.append({"type": "TextBlock", "wrap": True, "spacing": "None", "isSubtle": True, "text": c["hook"]})
        card = {"$schema": "http://adaptivecards.io/schemas/adaptive-card.json", "type": "AdaptiveCard",
                "version": "1.4", "body": body}
        if site:
            card["actions"] = [{"type": "Action.OpenUrl", "title": "Open the full deck", "url": site}]
        payload = {"type": "message", "attachments": [
            {"contentType": "application/vnd.microsoft.card.adaptive", "contentUrl": None, "content": card}]}
        try:
            r = requests.post(teams, json=payload, timeout=30)
            r.raise_for_status()
            log.info("posted to Teams (%s)", r.status_code)
        except Exception as e:
            log.warning("Teams post failed: %s", e)
