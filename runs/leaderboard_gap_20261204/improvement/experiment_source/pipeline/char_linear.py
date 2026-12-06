"""An optional character TF-IDF block for the existing word/shape classifier.

The class body below is also embedded verbatim into standalone submissions.
Inference uses torch and the stdlib; sklearn/scipy are training-only imports.
"""
from collections import Counter
import math

import torch
import torch.nn as nn

from model import HashedLinearClassifier, _bag, _bucket

# STANDALONE_CLASS
class CharLinearClassifier(HashedLinearClassifier):
    """Joint word/shape/within-word character logistic regression; no lookup."""

    def __init__(self, char_buckets=1 << 19, min_char_n=3, max_char_n=5,
                 char_scale=0.5, **kwargs):
        if kwargs.get("memory_size", 0):
            raise ValueError("Character experiment must remain memory-free")
        super().__init__(**kwargs)
        if not math.isfinite(char_scale) or char_scale <= 0:
            raise ValueError("char_scale must be finite and positive")
        if not 0 < min_char_n <= max_char_n:
            raise ValueError("invalid character n-gram range")
        self.char_buckets = char_buckets
        self.min_char_n = min_char_n
        self.max_char_n = max_char_n
        self.char_scale = float(char_scale)
        self.char_weight = nn.EmbeddingBag(char_buckets, 1, mode="sum")
        nn.init.zeros_(self.char_weight.weight)
        self.register_buffer("char_idf", torch.zeros(char_buckets))

    def encode(self, text):
        base = super().encode(text)
        grams = []
        for word in self.tokenize(text):
            padded = "<" + word + ">"
            for n in range(self.min_char_n, self.max_char_n + 1):
                grams.extend(padded[i:i+n] for i in range(len(padded) - n + 1))
        counts = Counter(_bucket("char:" + g, self.char_buckets) for g in grams)
        ids = sorted(counts)
        tf = [1.0 + math.log(counts[i]) for i in ids]
        return (*base, ids, tf)

    def collate(self, encoded):
        base = super().collate(encoded)
        ids, offsets = _bag([e[4] for e in encoded])
        tf = torch.tensor([v for e in encoded for v in e[5]], dtype=torch.float32)
        return (*base, ids, offsets, tf)

    def forward(self, ids, offsets, tf, shape_ids, shape_offsets, keys,
                char_ids, char_offsets, char_tf):
        logits = super().forward(ids, offsets, tf, shape_ids, shape_offsets, keys)
        w = char_tf * self.char_idf[char_ids]
        lengths = torch.diff(char_offsets, append=torch.tensor(
            [char_ids.numel()], device=char_offsets.device))
        bag = torch.repeat_interleave(torch.arange(char_offsets.numel(), device=char_offsets.device), lengths)
        norms = torch.zeros(char_offsets.numel(), device=w.device).index_add_(0, bag, w * w)
        w = w / norms.sqrt().clamp_min(1e-12)[bag]
        score = self.char_weight(char_ids, char_offsets, per_sample_weights=w).squeeze(-1)
        return logits + torch.stack([-score / 2, score / 2], dim=-1)

