"""Train the hashed TF-IDF logistic regression and save a state_dict to model.pt.

Examples (run from the repo root):
  # k-fold CV to compare settings
  python experiments/tfidf_ngram_lr/train.py --csv url_train.csv --cv 5
  # hold out 20% as a CSV you can feed to eval_project_b.py
  python experiments/tfidf_ngram_lr/train.py --csv url_train.csv --holdout 0.2 --val-csv-out /tmp/val.csv
  # final model on all data
  python experiments/tfidf_ngram_lr/train.py --csv url_train.csv
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import random
import sys
import tempfile
from typing import List, Sequence, Tuple

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from model import LABELS, NUM_FEATURES, NewsClassifier, _OFFSETS, build_sparse, featurize  # noqa: E402
from preprocess import prepare_data  # noqa: E402


def read_urls(csv_path: str) -> List[str]:
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = [r[0].strip() for r in csv.reader(f) if r and r[0].strip()]
    if rows and rows[0].lower() == "url":
        rows = rows[1:]
    return rows


def write_urls(urls: Sequence[str], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["url"])
        w.writerows([[u] for u in urls])


def texts_labels(urls: Sequence[str]) -> Tuple[List[str], torch.Tensor]:
    tmp = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False)
    tmp.close()
    write_urls(urls, tmp.name)
    texts, labels = prepare_data(tmp.name)
    os.unlink(tmp.name)
    keep = [i for i, l in enumerate(labels) if l in LABELS]
    return [texts[i] for i in keep], torch.tensor([LABELS.index(labels[i]) for i in keep])


def compute_idf(texts: Sequence[str]) -> torch.Tensor:
    """Smooth IDF as in sklearn: ln((1+n)/(1+df)) + 1."""
    df = torch.zeros(NUM_FEATURES)
    for t in texts:
        cols = {_OFFSETS[b] + k for b, k, _ in featurize(t)}
        df[torch.tensor(sorted(cols))] += 1
    return torch.log((1 + len(texts)) / (1 + df)) + 1


def nb_ratio(X: torch.Tensor, y: torch.Tensor, alpha: float) -> torch.Tensor:
    """NB log-count ratio on binarised features: log((p/|p|_1) / (q/|q|_1)), p=NBC, q=Fox."""
    X = X.coalesce()
    rows, cols = X.indices()
    is_pos = (y[rows] == 1).float()
    p = torch.full((NUM_FEATURES,), alpha).index_add_(0, cols, is_pos)
    q = torch.full((NUM_FEATURES,), alpha).index_add_(0, cols, 1 - is_pos)
    r = torch.log((p / p.sum()) / (q / q.sum()))
    r[_OFFSETS[2]:] = 1.0  # leave the length one-hot unscaled
    return r


def fit(texts: Sequence[str], y: torch.Tensor, C: float, nb_alpha: float = 0.0,
        max_iter: int = 200) -> NewsClassifier:
    model = NewsClassifier()
    model.idf.copy_(compute_idf(texts))
    X = build_sparse(texts, model.idf)
    if nb_alpha > 0:
        model.nb_r.copy_(nb_ratio(X, y, nb_alpha))
        X = build_sparse(texts, model.idf, model.nb_r)
    n = len(texts)
    params = [model.linear.weight, model.linear.bias]
    opt = torch.optim.LBFGS(params, lr=1, max_iter=max_iter, history_size=20,
                            tolerance_grad=1e-6, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        # sklearn-style objective: sum(CE) + ||W||^2 / (2C), divided by n
        loss = F.cross_entropy(model(X), y) + model.linear.weight.pow(2).sum() / (2 * C * n)
        loss.backward()
        return loss

    opt.step(closure)
    model.eval()
    return model


def accuracy(model: NewsClassifier, texts: Sequence[str], y: torch.Tensor) -> float:
    preds = model.predict(texts)
    return sum(int(p == LABELS[t]) for p, t in zip(preds, y.tolist())) / max(1, len(texts))


def split(urls: List[str], frac: float, seed: int) -> Tuple[List[str], List[str]]:
    """Stratified by outlet."""
    rng = random.Random(seed)
    train, val = [], []
    for key in ("foxnews", "nbcnews"):
        group = [u for u in urls if key in u.lower()]
        rng.shuffle(group)
        k = int(round(len(group) * frac))
        val += group[:k]
        train += group[k:]
    return train, val


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="url_train.csv")
    ap.add_argument("--output", default=os.path.join(HERE, "model.pt"))
    ap.add_argument("--C", type=float, default=4.0, help="inverse L2 strength (sklearn convention)")
    ap.add_argument("--nb", type=float, default=1.0,
                    help="NB-SVM smoothing alpha (e.g. 1.0); 0 = plain TF-IDF + LR")
    ap.add_argument("--cv", type=int, default=0, help="run k-fold CV and exit")
    ap.add_argument("--holdout", type=float, default=0.0, help="fraction held out from training")
    ap.add_argument("--val-csv-out", default=None, help="where to write held-out URLs")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    urls = [u for u in read_urls(args.csv) if "foxnews" in u.lower() or "nbcnews" in u.lower()]

    if args.cv:
        rng = random.Random(args.seed)
        rng.shuffle(urls)
        folds = [urls[i::args.cv] for i in range(args.cv)]
        scores = []
        for i in range(args.cv):
            tr = [u for j, f in enumerate(folds) if j != i for u in f]
            Xtr, ytr = texts_labels(tr)
            Xva, yva = texts_labels(folds[i])
            acc = accuracy(fit(Xtr, ytr, args.C, args.nb), Xva, yva)
            scores.append(acc)
            print(f"fold {i + 1}/{args.cv}: {acc:.4f}", flush=True)
        mean = sum(scores) / len(scores)
        std = math.sqrt(sum((s - mean) ** 2 for s in scores) / len(scores))
        print(f"CV accuracy (C={args.C}, nb={args.nb}): {mean:.4f} ± {std:.4f}")
        return

    train_urls = urls
    if args.holdout > 0:
        train_urls, val_urls = split(urls, args.holdout, args.seed)
        if args.val_csv_out:
            write_urls(val_urls, args.val_csv_out)
            print(f"wrote {len(val_urls)} held-out URLs to {args.val_csv_out}")

    Xtr, ytr = texts_labels(train_urls)
    model = fit(Xtr, ytr, args.C, args.nb)
    print(f"train accuracy: {accuracy(model, Xtr, ytr):.4f}  (n={len(Xtr)})")
    if args.holdout > 0:
        Xva, yva = texts_labels(val_urls)
        print(f"held-out accuracy: {accuracy(model, Xva, yva):.4f}  (n={len(Xva)})")

    torch.save(model.state_dict(), args.output)
    print(f"saved state_dict to {args.output}")


if __name__ == "__main__":
    main()
