"""K-fold cross-validation over all labelled links.

One 716-link val split is noisy (±1.4 points), so compare models here before
committing to one. Folds are stratified and grouped by reduced headline over
all of url_train.csv (train+val+test of the fixed splits). Each call appends
mean, std and per-fold accuracy to runs/cv_summary.csv.

    python -m pipeline.cv --name linear_C30 --arch linear --C 30
    python -m pipeline.cv --name ngram_nochar --arch ngram --arch-config '{"max_char_n": 0}' --epochs 9 --lr 5e-3
    # extra (scraped) links are added to every training fold, class-balanced
    python -m pipeline.cv --name linear_scraped --arch linear --extra data/scraped/fox_links.csv data/scraped/nbc_links.csv
    # exact-match slug memory: estimates leaderboard accuracy if its links come from
    # the same crawl as url_train (not generalisation; see pipeline/memory.py)
    python -m pipeline.cv --name linear_mem --arch linear --memory data/scraped/fox_links.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold

from pipeline.data import (BALANCE_MODES, DEFAULT_SPLITS_DIR, add_extra_training_data,
                           class_weights, load_labeled, load_splits, to_model_inputs)
from pipeline.memory import DEFAULT_MEMORY_SIZE, build_memory, parse_absent_bias
from pipeline.train import CLOSED_FORM, REPO_ROOT, load_module, run_epoch, set_seed

FIELDS = ["name", "arch", "arch_config", "C", "epochs", "lr", "batch_size", "extra", "memory", "folds",
          "mean_acc", "std_acc", "fold_accs", "seconds", "timestamp"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--arch", required=True)
    p.add_argument("--arch-config", default="{}")
    p.add_argument("--C", type=float, default=30.0)
    p.add_argument("--epochs", type=int, default=9)
    p.add_argument("--lr", type=float, default=5e-3)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0, help="fold assignment and training seed")
    p.add_argument("--extra", nargs="*", default=[])
    p.add_argument("--extra-balance", choices=BALANCE_MODES, default="sample",
                   help="as in pipeline.train: sample | weight | none")
    p.add_argument("--memory", nargs="*", default=[],
                   help="CSVs of scraped links for the slug memory (linear only)")
    p.add_argument("--absent-bias", type=parse_absent_bias, default="auto",
                   help="as in pipeline.train: auto or a number")
    p.add_argument("--splits-dir", default=str(REPO_ROOT / DEFAULT_SPLITS_DIR))
    p.add_argument("--out", default=str(REPO_ROOT / "runs" / "cv_summary.csv"))
    args = p.parse_args()

    arch_config = json.loads(args.arch_config)
    if args.memory and not arch_config.get("memory_size"):
        arch_config["memory_size"] = DEFAULT_MEMORY_SIZE
    pool = load_labeled(args.memory) if args.memory else []
    model_mod = load_module(REPO_ROOT / "model.py", "submission_model")
    preprocess = load_module(REPO_ROOT / "preprocess.py", "submission_preprocess")
    splits = load_splits(args.splits_dir)
    examples = splits["train"] + splits["val"] + splits["test"]
    texts = np.array(to_model_inputs(examples, preprocess), dtype=object)
    labels = np.array([ex.label for ex in examples])
    groups = np.array([ex.reduced for ex in examples])
    kfold = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)

    accs, t0 = [], time.perf_counter()
    for k, (tr, te) in enumerate(kfold.split(texts, labels, groups), 1):
        set_seed(args.seed + k)
        tr_texts, tr_labels = list(texts[tr]), list(labels[tr])
        if args.extra:
            fold = {"train": [examples[i] for i in tr], "val": [examples[i] for i in te]}
            n_before = len(fold["train"])
            add_extra_training_data(fold, args.extra, balance=args.extra_balance, seed=args.seed + k)
            added = fold["train"][n_before:]
            tr_texts += to_model_inputs(added, preprocess)
            tr_labels += [ex.label for ex in added]
        cw = class_weights(tr_labels) if args.extra and args.extra_balance == "weight" else None
        model = model_mod.ARCHITECTURES[args.arch](**arch_config)
        y_tr = torch.tensor(tr_labels)
        if args.arch in CLOSED_FORM:
            CLOSED_FORM[args.arch](model, tr_texts, y_tr.numpy(), C=args.C, class_weight=cw)
        else:
            enc = [model.encode(str(t)) for t in tr_texts]
            opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            rng = np.random.default_rng(args.seed + k)
            for _ in range(args.epochs):
                run_epoch(model, enc, y_tr, batch_size=args.batch_size, device="cpu",
                          optimizer=opt, rng=rng, class_weights=cw)
        if args.memory:
            info = build_memory(model, [examples[i] for i in tr], pool, preprocess, args.absent_bias)
            print(f"  memory: coverage {info['coverage']} absent_bias {info['absent_bias']}", flush=True)
        _, acc = run_epoch(model, [model.encode(str(t)) for t in texts[te]],
                           torch.tensor(labels[te]), batch_size=256, device="cpu")
        accs.append(acc)
        print(f"fold {k}: train={len(tr_texts)} test={len(te)} acc={acc:.4f}", flush=True)

    mean, std = float(np.mean(accs)), float(np.std(accs))
    print(f"[{args.name}] {args.folds}-fold CV accuracy {mean:.4f} ± {std:.4f}")
    out = Path(args.out)
    rows = []
    if out.is_file():
        with open(out, newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["name"] != args.name]
    closed = args.arch in CLOSED_FORM
    rows.append({"name": args.name, "arch": args.arch, "arch_config": json.dumps(arch_config),
                 "C": args.C if closed else "", "epochs": "" if closed else args.epochs,
                 "lr": "" if closed else args.lr, "batch_size": "" if closed else args.batch_size,
                 "extra": (" ".join(args.extra) + f" [{args.extra_balance}]") if args.extra else "",
                 "memory": (" ".join(args.memory) + f" [bias {args.absent_bias}]") if args.memory else "",
                 "folds": args.folds, "mean_acc": round(mean, 5),
                 "std_acc": round(std, 5), "fold_accs": " ".join(f"{a:.4f}" for a in accs),
                 "seconds": round(time.perf_counter() - t0, 1),
                 "timestamp": datetime.now().isoformat(timespec="seconds")})
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
