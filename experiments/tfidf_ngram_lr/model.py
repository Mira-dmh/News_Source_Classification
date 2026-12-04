"""Hashed TF-IDF (word 1-2 grams + char 1-6 grams + length) -> logistic regression.

Optional NB-SVM weighting (Wang & Manning 2012): each feature is scaled by its
Naive-Bayes log-count ratio r = log(P(f|NBC) / P(f|Fox)) before the linear layer.
r is stored in the `nb_r` buffer; all ones means plain TF-IDF + LR.

Pure PyTorch at inference time (no sklearn needed), so it loads anywhere the
baseline loads. Everything the model needs at inference (IDF weights and the
linear layer) lives in the state_dict, so `model.pt` is a plain state_dict.
"""
from __future__ import annotations

import math
import re
import warnings
import zlib
from typing import Iterable, List, Tuple

import torch
import torch.nn as nn

LABELS = ["FoxNews", "NBC"]

WORD_BUCKETS = 2 ** 18
CHAR_BUCKETS = 2 ** 18
LEN_BUCKETS = 32
WORD_NGRAMS = (1, 2)
CHAR_NGRAMS = (1, 6)
NUM_FEATURES = WORD_BUCKETS + CHAR_BUCKETS + LEN_BUCKETS


def tokenize(text: str) -> List[str]:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).split()


def _h(s: str, mod: int) -> int:
    # crc32 is deterministic across runs/platforms (unlike Python's hash()).
    return zlib.crc32(s.encode("utf-8")) % mod


def _counts(keys: Iterable[int]) -> dict:
    out: dict = {}
    for k in keys:
        out[k] = out.get(k, 0) + 1
    return out


def featurize(text: str) -> List[Tuple[int, int, float]]:
    """Return (block, column, raw_count) triples. block: 0=word, 1=char, 2=length."""
    toks = tokenize(text)
    word_keys = []
    for n in range(WORD_NGRAMS[0], WORD_NGRAMS[1] + 1):
        for i in range(len(toks) - n + 1):
            word_keys.append(_h("w|" + " ".join(toks[i:i + n]), WORD_BUCKETS))
    char_keys = []
    for tok in toks:  # like sklearn's char_wb: n-grams inside space-padded words
        padded = f" {tok} "
        for n in range(CHAR_NGRAMS[0], CHAR_NGRAMS[1] + 1):
            for i in range(len(padded) - n + 1):
                char_keys.append(_h("c|" + padded[i:i + n], CHAR_BUCKETS))
    feats = [(0, k, float(c)) for k, c in _counts(word_keys).items()]
    feats += [(1, k, float(c)) for k, c in _counts(char_keys).items()]
    feats.append((2, min(len(toks), LEN_BUCKETS - 1), 1.0))
    return feats


_OFFSETS = (0, WORD_BUCKETS, WORD_BUCKETS + CHAR_BUCKETS)


def build_sparse(texts: Iterable[str], idf: torch.Tensor, scale: torch.Tensor | None = None) -> torch.Tensor:
    """Sublinear-TF * IDF, L2-normalised per block (word / char), then optionally
    multiplied column-wise by `scale` (the NB ratio). Returns a sparse COO tensor."""
    texts = list(texts)
    rows, cols, tfs, blocks = [], [], [], []
    for r, text in enumerate(texts):
        for block, k, c in featurize(text):
            rows.append(r)
            cols.append(_OFFSETS[block] + k)
            tfs.append(1.0 + math.log(c))
            blocks.append(block)
    rows_t = torch.tensor(rows, dtype=torch.long)
    cols_t = torch.tensor(cols, dtype=torch.long)
    blocks_t = torch.tensor(blocks, dtype=torch.long)
    vals = torch.tensor(tfs, dtype=torch.float32) * idf[cols_t]
    vals = torch.where(blocks_t == 2, torch.ones_like(vals), vals)  # length one-hot stays 1
    # per-(row, block) L2 norm
    group = rows_t * 3 + blocks_t
    sq = torch.zeros(len(texts) * 3).index_add_(0, group, vals * vals)
    norm = sq.sqrt().clamp_min(1e-12)[group]
    vals = torch.where(blocks_t == 2, vals, vals / norm)
    if scale is not None:
        vals = vals * scale[cols_t]
    idx = torch.stack([rows_t, cols_t])
    with warnings.catch_warnings():  # torch>=2 warns about skipped invariant checks; indices are valid by construction
        warnings.simplefilter("ignore", UserWarning)
        return torch.sparse_coo_tensor(idx, vals, (len(texts), NUM_FEATURES)).coalesce()


class NewsClassifier(nn.Module):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        self.register_buffer("idf", torch.ones(NUM_FEATURES))
        self.register_buffer("nb_r", torch.ones(NUM_FEATURES))
        self.linear = nn.Linear(NUM_FEATURES, len(LABELS))
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x_sparse: torch.Tensor) -> torch.Tensor:
        return torch.sparse.mm(x_sparse, self.linear.weight.t()) + self.linear.bias

    @torch.no_grad()
    def predict(self, batch: Iterable[str]) -> List[str]:
        texts = list(batch)
        if not texts:
            return []
        logits = self(build_sparse(texts, self.idf, self.nb_r))
        return [LABELS[i] for i in logits.argmax(dim=-1).tolist()]


class Model(NewsClassifier):
    """Alias required by the project submission contract."""


def get_model() -> NewsClassifier:
    return NewsClassifier()
