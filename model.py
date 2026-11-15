"""Submission model file for the News Source Classification leaderboard.

The leaderboard instantiates `Model()` with no arguments, loads model.pt into it
as a state_dict, and calls `predict(batch_of_texts)`. So this file must be
self-contained (torch + stdlib only), and `Model` must build exactly the
architecture and config the submitted model.pt was trained with.

Architectures (pick one with SUBMISSION_ARCH at the bottom):
- "baseline": the course's hashed-word baseline, unchanged so the TA weights load.
- "ngram":    fastText-style bag of hashed word uni/bi-grams and character
              n-grams, plus a learned embedding of the headline length.
Words are hashed into buckets with md5, so no vocabulary has to be stored
outside the state_dict.
"""
from __future__ import annotations

import hashlib
import re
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


ARCHITECTURES = {"baseline": HashedBagClassifier, "ngram": NgramClassifier}

# ---------------------------------------------------------------------------
# Submission entry points. The leaderboard calls Model() (or NewsClassifier() /
# get_model()) with no arguments, so these two settings must match the submitted
# model.pt. `python -m pipeline.train --export model.pt` checks that and prints
# the values to paste here if they differ.
SUBMISSION_ARCH = "ngram"
SUBMISSION_CONFIG: Dict[str, Any] = {"max_char_n": 0}


class Model(ARCHITECTURES[SUBMISSION_ARCH]):
    def __init__(self) -> None:
        super().__init__(**SUBMISSION_CONFIG)


NewsClassifier = Model


def get_model() -> nn.Module:
    return Model()
