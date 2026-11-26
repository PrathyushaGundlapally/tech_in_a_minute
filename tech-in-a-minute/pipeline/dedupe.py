"""Merge items that describe the same story.

1. exact URL match, 2. embedding similarity with a small local model (fastembed, CPU),
falling back to title word overlap if the model can't be loaded.
"""
from __future__ import annotations

import re

import numpy as np

from .common import Item, Story, log, truncate_words

_STOP = set("a an the of for and or to in on with by from at is are new how why what your you we our this that it its as via using into".split())


def _tokens(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in _STOP and len(w) > 1}


def jaccard(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def same_title(a: str, b: str) -> bool:
    """Fallback duplicate test: most words of the shorter title appear in the longer one."""
    ta, tb = _tokens(a), _tokens(b)
    shared = len(ta & tb)
    return shared >= 3 and shared / max(1, min(len(ta), len(tb))) >= 0.6


_model = None


def embed(texts: list[str], model_name: str) -> np.ndarray | None:
    global _model
    try:
        if _model is None:
            from fastembed import TextEmbedding
            _model = TextEmbedding(model_name=model_name)
        vecs = np.array(list(_model.embed(texts)), dtype=np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
        return vecs
    except Exception as ex:
        log.warning("embedding model unavailable (%s); using title-overlap dedupe", ex)
        return None


def cluster(items: list[Item], cfg: dict) -> list[Story]:
    # 1) exact URL
    by_url: dict[str, list[Item]] = {}
    for it in items:
        by_url.setdefault(it.key, []).append(it)
    groups = list(by_url.values())
    if not groups:
        return []

    # 2) semantic
    reps = [max(g, key=lambda i: (i.quality, len(i.text))) for g in groups]
    texts = [f"{r.title}. {truncate_words(r.text, 60)}" for r in reps]
    thr = float(cfg.get("similarity", 0.86))
    vecs = embed(texts, cfg.get("embed_model", "BAAI/bge-small-en-v1.5"))

    parent = list(range(len(groups)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    n = len(groups)
    if vecs is not None:
        sims = vecs @ vecs.T
        for i in range(n):
            for j in range(i + 1, n):
                if sims[i, j] >= thr:
                    parent[find(i)] = find(j)
    else:
        for i in range(n):
            for j in range(i + 1, n):
                if same_title(reps[i].title, reps[j].title):
                    parent[find(i)] = find(j)

    merged: dict[int, list[Item]] = {}
    for i, g in enumerate(groups):
        merged.setdefault(find(i), []).extend(g)
    stories = [Story(items=v) for v in merged.values()]
    log.info("deduped %d items into %d stories", len(items), len(stories))
    return stories
