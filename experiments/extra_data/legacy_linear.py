"""Fit model.HashedLinearClassifier with scikit-learn and copy the weights in.

Only training uses scikit-learn; the fitted model runs on torch alone. The
design matrix is built from the model's own encode() and buffers, so the
fitted coefficients mean exactly what model.forward() computes.
"""
from __future__ import annotations

from typing import Iterable, List, Optional, Sequence

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.linear_model import LogisticRegression


def design_matrix(model: torch.nn.Module, encoded: Sequence) -> sp.csr_matrix:
    """[L2-normalised tf-idf of hashed n-grams | binary shape features], one row per text.

    Word and (optional) character n-grams are normalised as separate blocks but
    share the hashed columns, as in model.forward(); duplicates are summed.
    """
    idf = model.idf.double().numpy()
    rows, cols, vals = [], [], []
    for r, e in enumerate(encoded):
        ids, tf, shape = e[0], e[1], e[2]
        char_block = (e[4], e[5], getattr(model, "char_scale", 1.0)) if len(e) > 5 else ((), (), 0.0)
        for block_ids, block_tf, scale in ((ids, tf, 1.0), char_block):
            if len(block_ids):
                w = np.asarray(block_tf) * idf[block_ids]
                w *= scale / max(np.sqrt((w * w).sum()), 1e-12)
                rows.extend([r] * len(block_ids)); cols.extend(block_ids); vals.extend(w)
        rows.extend([r] * len(shape)); cols.extend(model.num_buckets + i for i in shape)
        vals.extend([1.0] * len(shape))
    shape = (len(encoded), model.num_buckets + model.num_shape_features)
    return sp.csr_matrix((vals, (rows, cols)), shape=shape)


def fit_linear(model: torch.nn.Module, texts: Sequence[str], labels: Sequence[int],
               C: float = 30.0, vocab_texts: Iterable[str] = (),
               class_weight: Optional[Sequence[float]] = None,
               sample_weight: Optional[Sequence[float]] = None) -> List:
    """Fit known-word vocabulary, idf and logistic-regression weights; returns the encodings.

    class_weight: optional per-class loss weights (index = class id).
    sample_weight: optional per-example loss weights, e.g. < 1 for scraped links.
    """
    texts = [str(t) for t in texts]
    # Known complete words: anything seen before the last position of a slug.
    vocab = set()
    for t in list(texts) + [str(t) for t in vocab_texts]:
        vocab.update(model.tokenize(t)[:-1])
    model.known_words.zero_()
    model.add_known_words(vocab)

    encoded = [model.encode(t) for t in texts]
    # document frequency over word and (if on) char n-gram ids
    df = np.bincount(np.fromiter((i for e in encoded for i in [*e[0], *(e[4] if len(e) > 4 else ())]),
                                 dtype=np.int64), minlength=model.num_buckets)
    n = len(encoded)
    idf = np.log((1 + n) / (1 + df)) + 1.0  # scikit-learn's smooth idf
    # n-grams never seen in training get idf 0, as if dropped from the vocabulary.
    # Otherwise they would carry the largest idf and inflate each headline's L2
    # norm at test time, shrinking the known n-grams (cost ~2 points of accuracy).
    idf[df == 0] = 0.0
    model.idf.copy_(torch.from_numpy(idf).float())

    X = design_matrix(model, encoded)
    # Fit on the columns that occur (an all-zero column's L2-optimal weight is 0),
    # which is ~10x faster than handing lbfgs two million empty columns.
    used = np.unique(X.indices)
    weights = dict(enumerate(class_weight)) if class_weight is not None else None
    clf = LogisticRegression(C=C, max_iter=10000, class_weight=weights).fit(
        X[:, used], np.asarray(labels),
        sample_weight=None if sample_weight is None else np.asarray(sample_weight, dtype=float))
    full = np.zeros(X.shape[1])
    full[used] = clf.coef_[0]
    coef = torch.from_numpy(full).float()
    with torch.no_grad():
        model.ngram_weight.weight[:, 0] = coef[:model.num_buckets]
        model.shape_weight.weight[:, 0] = coef[model.num_buckets:]
        model.bias.fill_(float(clf.intercept_[0]))
    return encoded
