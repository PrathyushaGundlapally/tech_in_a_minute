# Tech in a minute

A daily deck of short explainer cards on what's new in AI, data and dev tools. Each card answers
**what it is, how it works, why it matters** in about 120 words, labelled *act now*, *watch* or *skip*.

- Runs free: a Python job on GitHub Actions once a day, a static site on GitHub Pages.
- Code does most of the work (collect, dedupe, rank). An LLM only writes ~15 short cards a day.
- LLM: Gemini Flash free tier, then Groq, then a local Ollama. Model names live in `config.yaml`.

## How it works

1. **Collect** (`pipeline/collect.py`): RSS from AI lab, Databricks, Copilot Studio, MLflow and other blogs,
   arXiv, Hugging Face daily papers, Hacker News, new GitHub repos with many stars, plus two pharma feeds.
2. **Dedupe** (`pipeline/dedupe.py`): a small local embedding model (`bge-small`) merges write-ups of the same story.
3. **Rank** (`pipeline/rank.py`): score = profile match 40%, source quality 20%, HN points/stars/upvotes 20%,
   number of outlets 10%, recency 10%. Stories already carded on earlier days are skipped.
4. **Write** (`pipeline/cards.py`): strict JSON card, two example cards in the prompt, source text only.
   Code checks word caps, filler words and **numbers that don't appear in the source**. One retry, then the story is dropped.
5. **Publish**: `site/data/days/YYYY-MM-DD.json` is committed, the site redeploys, and optionally the top 5 go to Slack or Teams.

The site (`site/`) has the eight time ranges, computed in the viewer's own time zone:
last 24 hours, yesterday, last 2 days, last 10 days, last week, this week, last month, this month.
Longer ranges show only the top-scored cards (15 / 20 / 25) so the deck stays short.

## Setup (about 10 minutes)

1. **Create the repo** on GitHub and push this folder to `main`.
2. **Get a free Gemini API key** at https://aistudio.google.com/apikey (sign in, "Create API key").
3. **Add it as a secret**: repo → Settings → Secrets and variables → Actions → New repository secret,
   name `GEMINI_API_KEY`, paste the key.
   Optional backup: a free Groq key from https://console.groq.com/keys as `GROQ_API_KEY`.
4. **Turn on Pages**: Settings → Pages → Build and deployment → Source: **GitHub Actions**.
5. **Run it once**: Actions tab → "Daily cards" → Run workflow. After ~3 minutes the site is at
   `https://<your-user>.github.io/<repo>/`. From then on it runs every day at 05:30 UTC.
6. Optional: set a repo **variable** `SITE_URL` to that address (used for links in chat posts), and a secret
   `SLACK_WEBHOOK_URL` or `TEAMS_WEBHOOK_URL` to post the morning top 5.

## Tuning

Everything is in `config.yaml`:
- `profile.topics`: topics, weights and keywords that decide relevance. `stack_keywords` and
  `domain_keywords` give a small boost (Databricks, Genie, Copilot Studio, PySpark, SHAP, pharma).
- `sources`: add or remove feeds; `quality` is how much you trust a source; `require_match: true`
  keeps only on-topic items from noisy sources.
- `llm`: provider order and model names. Free-tier model names change; if Gemini errors with 404,
  set `gemini_model` to a current Flash model name from https://ai.google.dev/gemini-api/docs/models.

## Running locally

```bash
pip install -r requirements.txt
python -m pipeline.run --dry-run                                   # see what would be picked, no LLM
GEMINI_API_KEY=... python -m pipeline.run --no-notify              # real run
python -m pipeline.run --fixtures tests/fixtures/items.json --mock-llm --date 2099-01-01   # offline test
python -m http.server -d site 8000                                 # view the site at localhost:8000
python -m pytest -q tests
```

Ollama fallback: install Ollama, `ollama pull qwen2.5:7b-instruct`, and it is used automatically when
the hosted providers fail (local runs only; GitHub's runners don't have it).
