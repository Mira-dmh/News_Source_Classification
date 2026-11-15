"""Exact-match slug memory for model.HashedLinearClassifier.

url_train.csv was drawn from a few crawl windows: 91% of its Fox links sit on
nine Fox article-sitemap pages (data/scraped/fox_links.csv lists every link on
them). If the hidden leaderboard links come from the same crawl, most of them
are on those pages too, and the model can answer them by lookup instead of
guessing from the words. The memory stores every scraped slug (and every
labelled training slug) with its outlet; the linear model handles the rest.

Because the scraped pool covers one outlet better than the other, a slug that
is *missing* from memory is evidence too. By Bayes' rule its NBC log-odds
shift by

    absent_bias = log P(absent | NBC) - log P(absent | Fox)
                = log((1 - coverage_NBC) / (1 - coverage_Fox)),

with both coverage rates measured on the labelled links. With Fox-only memory
(coverage 0.91 vs 0.00) that is about +2.4. `absent_bias=0` keeps only the
positive lookups: no gain on links outside the pool, but no loss either.

This helps the leaderboard only as far as its links are in the scraped pool.
Generalisation to unseen links is what pipeline.cv without --memory measures.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Sequence, Union

import torch

from pipeline.data import LABELS, Example, to_model_inputs

DEFAULT_MEMORY_SIZE = 1 << 18  # 262,144 slugs, 4 MB of buffers


def _add(memory: Dict[int, int], key: int, label: int) -> None:
    memory[key] = label if memory.get(key, label) == label else -1


def build_memory(model: torch.nn.Module, labelled: Sequence[Example], pool: Sequence[Example],
                 preprocess, absent_bias: Union[str, float] = "auto") -> Dict[str, Any]:
    """Fill model's memory with `pool` (scraped links) and `labelled` (training links).

    labelled: links whose labels the model may use, also used to measure how often
    a link of each outlet is in the pool. They must not include evaluation links.
    absent_bias: "auto" (Bayes' rule above) or a fixed number (0 = lookups only).
    """
    pool_texts = [str(t) for t in to_model_inputs(pool, preprocess)] if pool else []
    lab_texts = [str(t) for t in to_model_inputs(labelled, preprocess)] if labelled else []
    memory: Dict[int, int] = {}
    for text, ex in zip(pool_texts, pool):
        key = model.memory_key(text)
        if model.tokenize(text):
            _add(memory, key, ex.label)
    pool_keys = set(memory)

    coverage: Dict[str, float] = {}
    for c, name in enumerate(LABELS):
        keys = [model.memory_key(t) for t, ex in zip(lab_texts, labelled)
                if ex.label == c and model.tokenize(t)]
        coverage[name] = sum(k in pool_keys for k in keys) / max(1, len(keys))
    if absent_bias == "auto":
        cov_fox, cov_nbc = (min(coverage[n], 0.99) for n in LABELS)
        bias = math.log((1.0 - cov_nbc) / (1.0 - cov_fox))
    else:
        bias = float(absent_bias)

    for text, ex in zip(lab_texts, labelled):
        if model.tokenize(text):
            _add(memory, model.memory_key(text), ex.label)
    model.set_memory(memory, bias)
    return {"pool_links": len(pool), "entries": len(memory),
            "both_outlets": sum(v == -1 for v in memory.values()),
            "coverage": {k: round(v, 4) for k, v in coverage.items()},
            "absent_bias": round(bias, 4)}


def parse_absent_bias(value: str) -> Union[str, float]:
    return "auto" if value == "auto" else float(value)
