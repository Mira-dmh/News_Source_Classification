"""Training-only domain weighting for the existing linear serving architecture.

Loss weights, weighted IDF counts, and the vocabulary used for last-word shape
features are independent controls. No validation/test data belong in any input.
The state_dict and inference code remain unchanged.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from pipeline.linear import design_matrix


def validate_weights(weights, n, name):
    if weights is None:
        return None
    values = np.asarray(weights, dtype=np.float64)
    if values.shape != (n,) or not np.isfinite(values).all() or (values < 0).any() or values.sum() <= 0:
        raise ValueError(f"{name} must have {n} finite nonnegative entries and positive total mass")
    return values


def fit_weighted(model, texts, labels, *, C=300, sample_weight=None,
                 statistics_weight=None, statistics_texts=None, vocabulary_texts=None):
    if model.nb_alpha != 0:
        raise ValueError("This controlled experiment keeps NB disabled")
    texts = [str(t) for t in texts]
    labels = np.asarray(labels)
    if labels.shape != (len(texts),) or set(labels.tolist()) != {0, 1}:
        raise ValueError("Need aligned binary labels with both classes")
    loss_weights = validate_weights(sample_weight, len(texts), "sample_weight")
    stat_texts = texts if statistics_texts is None else [str(t) for t in statistics_texts]
    stat_weights = validate_weights(statistics_weight, len(stat_texts), "statistics_weight")
    vocab_texts = texts if vocabulary_texts is None else vocabulary_texts
    vocab = set()
    for text in vocab_texts:
        vocab.update(model.tokenize(str(text))[:-1])
    model.known_words.zero_()
    model.add_known_words(vocab)
    encoded = [model.encode(text) for text in texts]
    stat_encoded = encoded if statistics_texts is None else [model.encode(text) for text in stat_texts]
    indices = np.fromiter((i for e in stat_encoded for i in e[0]), dtype=np.int64)
    if stat_weights is None:
        df = np.bincount(indices, minlength=model.num_buckets)
        n = len(stat_encoded)
    else:
        occurrence_weights = np.repeat(stat_weights, [len(e[0]) for e in stat_encoded])
        df = np.bincount(indices, weights=occurrence_weights, minlength=model.num_buckets)
        n = float(stat_weights.sum())
    idf = np.log((1+n)/(1+df))+1.0
    idf[df == 0] = 0.0
    model.idf.copy_(torch.from_numpy(idf).float())
    X = design_matrix(model, encoded)
    X.eliminate_zeros()
    used = np.unique(X.indices)
    clf = LogisticRegression(C=C, max_iter=10000)
    clf.fit(X[:, used], labels, sample_weight=loss_weights)
    full = np.zeros(X.shape[1])
    full[used] = clf.coef_[0]
    full[model.num_buckets:] *= model.shape_scale
    with torch.no_grad():
        model.ngram_weight.weight[:, 0] = torch.from_numpy(full[:model.num_buckets]).float()
        model.shape_weight.weight[:, 0] = torch.from_numpy(full[model.num_buckets:]).float()
        model.bias.fill_(float(clf.intercept_[0]))
        probe = encoded[:min(32, len(encoded))]
        logits = model(*model.collate(probe)).cpu().numpy()
    np.testing.assert_allclose(logits[:, 1]-logits[:, 0], clf.decision_function(X[:len(probe), used]), rtol=2e-5, atol=2e-5)
    return {"loss_weight_sum": float(loss_weights.sum()) if loss_weights is not None else len(texts),
            "idf_document_mass": float(n), "known_word_buckets": int(model.known_words.sum()),
            "nonzero_idf_buckets": int((model.idf != 0).sum())}
