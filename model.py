"""Submission model file for the News Source Classification leaderboard.

The leaderboard instantiates `Model()` with no arguments, loads model.pt into it
as a state_dict, and calls `predict(batch_of_texts)`. So this file must be
self-contained (torch + stdlib only), and `Model` must build exactly the
architecture and config the submitted model.pt was trained with.

Architectures (pick one with SUBMISSION_ARCH at the bottom):
- "baseline": the course's hashed-word baseline, unchanged so the TA weights load.
- "ngram":    fastText-style bag of hashed word uni/bi-grams and character
              n-grams, plus a learned embedding of the headline length.
- "linear":   logistic regression on TF-IDF word 1-3-grams plus slug-shape
              features (word count, character length, truncated last word).
Words are hashed into buckets with md5, so no vocabulary has to be stored
outside the state_dict.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import torch
import torch.nn as nn


def _tokenize(text: str) -> List[str]:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).split()


def _bucket(token: str, size: int) -> int:
    return int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % size


def _bag(id_lists: Sequence[List[int]]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Flatten per-text id lists into EmbeddingBag (ids, offsets)."""
    ids: List[int] = []
    offsets: List[int] = []
    for current in id_lists:
        offsets.append(len(ids))
        ids.extend(current)
    return torch.tensor(ids, dtype=torch.long), torch.tensor(offsets, dtype=torch.long)


class HashedTextClassifier(nn.Module):
    """Shared interface: encode(text) once, collate a batch, forward -> logits.

    The training pipeline caches encode() per example; predict() runs the same
    steps, so training and leaderboard inference see identical inputs.
    """

    tokenize = staticmethod(_tokenize)

    def encode(self, text: str) -> Any:
        raise NotImplementedError

    def collate(self, encoded: Sequence[Any]) -> Tuple[torch.Tensor, ...]:
        raise NotImplementedError

    @torch.no_grad()
    def predict(self, batch: Iterable[str]) -> List[int]:
        self.eval()
        device = next(self.parameters()).device
        inputs = self.collate([self.encode(str(text)) for text in batch])
        logits = self(*(t.to(device) for t in inputs))
        return logits.argmax(dim=-1).cpu().tolist()


class HashedBagClassifier(HashedTextClassifier):
    """Course baseline: hashed words -> mean EmbeddingBag -> MLP -> 2 logits."""

    def __init__(self, num_buckets: int = 50000, embed_dim: int = 128,
                 hidden_dim: int = 128, num_classes: int = 2) -> None:
        super().__init__()
        self.num_buckets = num_buckets
        self.embedding = nn.EmbeddingBag(num_buckets, embed_dim, mode="mean")
        self.fc = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, num_classes)
        )

    def encode(self, text: str) -> List[int]:
        return [_bucket(token, self.num_buckets) for token in _tokenize(text)] or [0]

    def collate(self, encoded: Sequence[List[int]]) -> Tuple[torch.Tensor, ...]:
        return _bag(encoded)

    def forward(self, token_ids: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        return self.fc(self.embedding(token_ids, offsets))


class NgramClassifier(HashedTextClassifier):
    """fastText-style linear classifier over hashed n-gram features.

    Features per headline: words ("w:"), word n-grams up to `word_ngrams` ("g:"),
    and character n-grams of each word padded as <word> ("c:"). Their mean
    embedding, plus an embedding of the word count (Fox slugs run longer than
    NBC ones), goes through dropout and one linear layer.
    """

    def __init__(self, num_buckets: int = 1 << 18, embed_dim: int = 32,
                 word_ngrams: int = 2, min_char_n: int = 3, max_char_n: int = 5,
                 use_length: bool = True, max_length: int = 24, dropout: float = 0.0,
                 num_classes: int = 2) -> None:
        super().__init__()
        self.num_buckets = num_buckets
        self.word_ngrams = word_ngrams
        self.min_char_n = min_char_n
        self.max_char_n = max_char_n
        self.max_length = max_length
        self.embedding = nn.EmbeddingBag(num_buckets, embed_dim, mode="mean")
        # Small init so hash buckets never seen in training add little noise at test time.
        nn.init.uniform_(self.embedding.weight, -1.0 / embed_dim, 1.0 / embed_dim)
        self.length_embedding = nn.Embedding(max_length + 1, embed_dim) if use_length else None
        if self.length_embedding is not None:
            nn.init.uniform_(self.length_embedding.weight, -1.0 / embed_dim, 1.0 / embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(embed_dim, num_classes)

    def features(self, words: List[str]) -> List[str]:
        feats = ["w:" + w for w in words]
        for n in range(2, self.word_ngrams + 1):
            feats += ["g:" + " ".join(words[i:i + n]) for i in range(len(words) - n + 1)]
        if self.max_char_n >= self.min_char_n > 0:
            for w in words:
                padded = f"<{w}>"
                for n in range(self.min_char_n, self.max_char_n + 1):
                    feats += ["c:" + padded[i:i + n] for i in range(len(padded) - n + 1)]
        return feats

    def encode(self, text: str) -> Tuple[List[int], int]:
        words = _tokenize(text)
        ids = [_bucket(f, self.num_buckets) for f in self.features(words)] or [0]
        return ids, min(len(words), self.max_length)

    def collate(self, encoded: Sequence[Tuple[List[int], int]]) -> Tuple[torch.Tensor, ...]:
        ids, offsets = _bag([ids for ids, _ in encoded])
        lengths = torch.tensor([length for _, length in encoded], dtype=torch.long)
        return ids, offsets, lengths

    def forward(self, token_ids: torch.Tensor, offsets: torch.Tensor,
                lengths: torch.Tensor) -> torch.Tensor:
        pooled = self.embedding(token_ids, offsets)
        if self.length_embedding is not None:
            pooled = pooled + self.length_embedding(lengths)
        return self.fc(self.dropout(pooled))


class HashedLinearClassifier(HashedTextClassifier):
    """Logistic regression on TF-IDF word n-grams plus slug-shape features.

    The weights are fitted outside this file (pipeline/linear.py, scikit-learn)
    and stored in the state_dict like any other tensors, so inference is torch
    only. The shape features capture how each outlet builds its slugs:
    - word count and character length: NBC article slugs are capped at 70
      characters, while Fox slugs average 74 and often run past 90;
    - whether the last word is a known complete word: NBC's cap often cuts the
      last word ("...laid-rest-homet"). `known_words` is a hashed bitmap of
      words seen in non-final positions in the training slugs.
    """

    def __init__(self, num_buckets: int = 1 << 21, max_ngram: int = 3,
                 vocab_buckets: int = 1 << 20, max_words: int = 25, max_chars: int = 130,
                 num_classes: int = 2) -> None:
        super().__init__()
        if num_classes != 2:
            raise ValueError("HashedLinearClassifier is binary")
        self.num_buckets = num_buckets
        self.max_ngram = max_ngram
        self.vocab_buckets = vocab_buckets
        self.max_words = max_words
        self.max_chars = max_chars
        # Shape-feature layout: word-count one-hot | char-length one-hot (2-char bins) |
        # char-length >= k thresholds | last word known/unknown | unknown x length (3-char bins)
        self._thresholds = list(range(20, max_chars + 1, 2))
        sizes = [max_words + 1, max_chars // 2 + 1, len(self._thresholds), 2, max_chars // 3 + 1]
        self._shape_offsets = [sum(sizes[:i]) for i in range(len(sizes))]
        self.num_shape_features = sum(sizes)
        self.ngram_weight = nn.EmbeddingBag(num_buckets, 1, mode="sum")
        self.shape_weight = nn.EmbeddingBag(self.num_shape_features, 1, mode="sum")
        self.bias = nn.Parameter(torch.zeros(1))
        nn.init.zeros_(self.ngram_weight.weight)
        nn.init.zeros_(self.shape_weight.weight)
        self.register_buffer("idf", torch.ones(num_buckets))
        self.register_buffer("known_words", torch.zeros(vocab_buckets, dtype=torch.bool))

    def _word_bucket(self, word: str) -> int:
        return _bucket("v:" + word, self.vocab_buckets)

    def add_known_words(self, words: Iterable[str]) -> None:
        idx = sorted({self._word_bucket(w) for w in words})
        if idx:
            self.known_words[torch.tensor(idx, dtype=torch.long)] = True

    def shape_indices(self, words: List[str]) -> List[int]:
        n_words = min(len(words), self.max_words)
        n_chars = min(len("-".join(words)), self.max_chars)
        known = bool(words) and bool(self.known_words[self._word_bucket(words[-1])])
        o = self._shape_offsets
        idx = [o[0] + n_words, o[1] + n_chars // 2]
        idx += [o[2] + i for i, k in enumerate(self._thresholds) if n_chars >= k]
        idx.append(o[3] + (0 if known else 1))
        if not known:
            idx.append(o[4] + n_chars // 3)
        return idx

    def encode(self, text: str) -> Tuple[List[int], List[float], List[int]]:
        words = _tokenize(text)
        grams = [f"{n}:" + " ".join(words[i:i + n])
                 for n in range(1, self.max_ngram + 1) for i in range(len(words) - n + 1)]
        counts = Counter(_bucket(g, self.num_buckets) for g in grams)
        ids = sorted(counts)
        tf = [1.0 + math.log(counts[i]) for i in ids]  # sublinear tf, as in the sklearn fit
        return ids, tf, self.shape_indices(words)

    def collate(self, encoded: Sequence[Tuple[List[int], List[float], List[int]]]
                ) -> Tuple[torch.Tensor, ...]:
        ids, offsets = _bag([e[0] for e in encoded])
        tf = torch.tensor([v for e in encoded for v in e[1]], dtype=torch.float32)
        shape_ids, shape_offsets = _bag([e[2] for e in encoded])
        return ids, offsets, tf, shape_ids, shape_offsets

    def forward(self, ids: torch.Tensor, offsets: torch.Tensor, tf: torch.Tensor,
                shape_ids: torch.Tensor, shape_offsets: torch.Tensor) -> torch.Tensor:
        # L2-normalised tf-idf weights per headline, then a sparse dot product.
        weights = tf * self.idf[ids]
        lengths = torch.diff(offsets, append=torch.tensor([ids.numel()], device=offsets.device))
        bag = torch.repeat_interleave(torch.arange(offsets.numel(), device=offsets.device), lengths)
        norms = torch.zeros(offsets.numel(), device=weights.device).index_add_(0, bag, weights * weights)
        weights = weights / norms.sqrt().clamp_min(1e-12)[bag]
        score = (self.ngram_weight(ids, offsets, per_sample_weights=weights).squeeze(-1)
                 + self.shape_weight(shape_ids, shape_offsets).squeeze(-1) + self.bias)
        return torch.stack([-score / 2, score / 2], dim=-1)  # softmax == sigmoid(score)


ARCHITECTURES = {"baseline": HashedBagClassifier, "ngram": NgramClassifier,
                 "linear": HashedLinearClassifier}

# ---------------------------------------------------------------------------
# Submission entry points. The leaderboard calls Model() (or NewsClassifier() /
# get_model()) with no arguments, so these two settings must match the submitted
# model.pt. `python -m pipeline.train --export model.pt` checks that and prints
# the values to paste here if they differ.
SUBMISSION_ARCH = "linear"
SUBMISSION_CONFIG: Dict[str, Any] = {}


class Model(ARCHITECTURES[SUBMISSION_ARCH]):
    def __init__(self) -> None:
        super().__init__(**SUBMISSION_CONFIG)


NewsClassifier = Model


def get_model() -> nn.Module:
    return Model()
