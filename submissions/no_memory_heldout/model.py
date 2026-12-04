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
              features (word count, character length, truncated last word),
              optionally with an exact-match memory of known slugs (see the
              class docstring and pipeline/memory.py).
Words are hashed into buckets with md5, so no vocabulary has to be stored
outside the state_dict.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


def _tokenize(text: str) -> List[str]:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).split()


def _bucket(token: str, size: int) -> int:
    return int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % size


_EMPTY_KEY = (1 << 63) - 1  # padding of the sorted memory_keys buffer; also "no slug"
MEMORY_SCORE = 30.0  # |score| for a slug found in memory: overrides the n-gram evidence


def _memory_key(words: Sequence[str]) -> int:
    """Signed 64-bit md5 key of a whole slug, for exact-match lookup."""
    if not words:
        return _EMPTY_KEY
    digest = hashlib.md5(("m:" + " ".join(words)).encode("utf-8")).digest()
    return min(int.from_bytes(digest[:8], "big", signed=True), _EMPTY_KEY - 1)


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

    With memory_size > 0 the model also keeps an exact-match memory of known
    slugs (sorted 64-bit keys plus a label each: 0 Fox, 1 NBC, -1 both). A slug
    found there gets the stored label outright; a slug not found gets
    `absent_bias` added to its score, because the memory covers one outlet's
    links better than the other's (pipeline/memory.py sets it with Bayes' rule).

    With max_char_n >= min_char_n > 0 it also adds TF-IDF character n-grams of
    each word padded as " word " (like scikit-learn's char_wb). They share the
    hashed weight table with the word n-grams but are L2-normalised as their own
    block (then scaled by char_scale), like a FeatureUnion of two TF-IDF vectorisers. They help on rare and
    truncated words. Off by default (max_char_n=0), so older checkpoints load.
    """

    def __init__(self, num_buckets: int = 1 << 21, max_ngram: int = 3,
                 vocab_buckets: int = 1 << 20, max_words: int = 25, max_chars: int = 130,
                 num_classes: int = 2, memory_size: int = 0,
                 min_char_n: int = 1, max_char_n: int = 0, char_scale: float = 1.0) -> None:
        super().__init__()
        if num_classes != 2:
            raise ValueError("HashedLinearClassifier is binary")
        self.num_buckets = num_buckets
        self.max_ngram = max_ngram
        self.min_char_n = min_char_n
        self.max_char_n = max_char_n
        self.char_scale = char_scale  # weight of the char block relative to the word block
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
        self.memory_size = memory_size
        if memory_size:
            self.register_buffer("memory_keys", torch.full((memory_size,), _EMPTY_KEY, dtype=torch.long))
            self.register_buffer("memory_labels", torch.full((memory_size,), -1, dtype=torch.long))
            self.register_buffer("absent_bias", torch.zeros(1))

    def _word_bucket(self, word: str) -> int:
        return _bucket("v:" + word, self.vocab_buckets)

    def add_known_words(self, words: Iterable[str]) -> None:
        idx = sorted({self._word_bucket(w) for w in words})
        if idx:
            self.known_words[torch.tensor(idx, dtype=torch.long)] = True

    def memory_key(self, text: str) -> int:
        return _memory_key(_tokenize(text))

    def set_memory(self, labels: Dict[int, int], absent_bias: float = 0.0) -> None:
        """Replace the memory with {memory_key: label}; label -1 = seen under both outlets."""
        if not self.memory_size:
            raise ValueError("this model has no memory; construct it with memory_size > 0")
        if len(labels) > self.memory_size:
            raise ValueError(f"{len(labels)} memory entries exceed memory_size={self.memory_size}")
        keys = sorted(labels)
        self.memory_keys.fill_(_EMPTY_KEY)
        self.memory_labels.fill_(-1)
        if keys:
            self.memory_keys[:len(keys)] = torch.tensor(keys, dtype=torch.long)
            self.memory_labels[:len(keys)] = torch.tensor([labels[k] for k in keys], dtype=torch.long)
        self.absent_bias.fill_(absent_bias)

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

    def _sublinear_tf(self, grams: Iterable[str]) -> Tuple[List[int], List[float]]:
        counts = Counter(_bucket(g, self.num_buckets) for g in grams)
        ids = sorted(counts)
        return ids, [1.0 + math.log(counts[i]) for i in ids]  # sublinear tf, as in the sklearn fit

    def char_grams(self, words: List[str]) -> List[str]:
        grams: List[str] = []
        if self.max_char_n >= self.min_char_n > 0:
            for w in words:
                padded = f" {w} "
                for n in range(self.min_char_n, self.max_char_n + 1):
                    grams += ["c:" + padded[i:i + n] for i in range(len(padded) - n + 1)]
        return grams

    def encode(self, text: str) -> Tuple[List[int], List[float], List[int], int, List[int], List[float]]:
        """(word ids, word tf, shape ids, memory key, char ids, char tf); char lists are empty when off."""
        words = _tokenize(text)
        grams = [f"{n}:" + " ".join(words[i:i + n])
                 for n in range(1, self.max_ngram + 1) for i in range(len(words) - n + 1)]
        ids, tf = self._sublinear_tf(grams)
        cids, ctf = self._sublinear_tf(self.char_grams(words))
        return ids, tf, self.shape_indices(words), _memory_key(words), cids, ctf

    def collate(self, encoded: Sequence[Tuple]) -> Tuple[torch.Tensor, ...]:
        ids, offsets = _bag([e[0] for e in encoded])
        tf = torch.tensor([v for e in encoded for v in e[1]], dtype=torch.float32)
        shape_ids, shape_offsets = _bag([e[2] for e in encoded])
        keys = torch.tensor([e[3] for e in encoded], dtype=torch.long)
        out = (ids, offsets, tf, shape_ids, shape_offsets, keys)
        if self.max_char_n >= self.min_char_n > 0:
            cids, coffsets = _bag([e[4] for e in encoded])
            ctf = torch.tensor([v for e in encoded for v in e[5]], dtype=torch.float32)
            out += (cids, coffsets, ctf)
        return out

    def _apply_memory(self, score: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        pos = torch.searchsorted(self.memory_keys, keys).clamp_max(self.memory_size - 1)
        valid = keys != _EMPTY_KEY
        hit = valid & (self.memory_keys[pos] == keys)
        label = torch.where(hit, self.memory_labels[pos], torch.full_like(keys, -1))
        score = torch.where(valid & ~hit, score + self.absent_bias, score)
        score = torch.where(label == 0, torch.full_like(score, -MEMORY_SCORE), score)
        return torch.where(label == 1, torch.full_like(score, MEMORY_SCORE), score)

    def _tfidf_score(self, ids: torch.Tensor, offsets: torch.Tensor, tf: torch.Tensor) -> torch.Tensor:
        """L2-normalised tf-idf weights per headline, then a sparse dot product."""
        weights = tf * self.idf[ids]
        lengths = torch.diff(offsets, append=torch.tensor([ids.numel()], device=offsets.device))
        bag = torch.repeat_interleave(torch.arange(offsets.numel(), device=offsets.device), lengths)
        norms = torch.zeros(offsets.numel(), device=weights.device).index_add_(0, bag, weights * weights)
        weights = weights / norms.sqrt().clamp_min(1e-12)[bag]
        return self.ngram_weight(ids, offsets, per_sample_weights=weights).squeeze(-1)

    def forward(self, ids: torch.Tensor, offsets: torch.Tensor, tf: torch.Tensor,
                shape_ids: torch.Tensor, shape_offsets: torch.Tensor,
                keys: Optional[torch.Tensor] = None, char_ids: Optional[torch.Tensor] = None,
                char_offsets: Optional[torch.Tensor] = None,
                char_tf: Optional[torch.Tensor] = None) -> torch.Tensor:
        score = (self._tfidf_score(ids, offsets, tf)
                 + self.shape_weight(shape_ids, shape_offsets).squeeze(-1) + self.bias)
        if char_ids is not None:
            score = score + self.char_scale * self._tfidf_score(char_ids, char_offsets, char_tf)
        if self.memory_size and keys is not None:
            score = self._apply_memory(score, keys)
        return torch.stack([-score / 2, score / 2], dim=-1)  # softmax == sigmoid(score)


ARCHITECTURES = {"baseline": HashedBagClassifier, "ngram": NgramClassifier,
                 "linear": HashedLinearClassifier}

# ---------------------------------------------------------------------------
# Submission entry points. The leaderboard calls Model() (or NewsClassifier() /
# get_model()) with no arguments, so these two settings must match the submitted
# model.pt. `python -m pipeline.train --export model.pt` checks that and prints
# the values to paste here if they differ.
SUBMISSION_ARCH = "linear"
SUBMISSION_CONFIG: Dict[str, Any] = {}  # no slug memory: predictions come from the TF-IDF classifier only


class Model(ARCHITECTURES[SUBMISSION_ARCH]):
    def __init__(self) -> None:
        super().__init__(**SUBMISSION_CONFIG)


NewsClassifier = Model


def get_model() -> nn.Module:
    return Model()
