"""Train one model on the fixed splits, log per-epoch metrics, keep the best checkpoint.

Run from the repo root (create the splits first with `python -m pipeline.data`):

    # course baseline with the TA's settings (tested baseline/train_baseline.py)
    python -m pipeline.train --name baseline --arch baseline --epochs 5 --lr 1e-3
    # n-gram model; architecture settings go in --arch-config
    python -m pipeline.train --name ngram --arch ngram --epochs 15 --lr 5e-3
    python -m pipeline.train --name ngram_d64 --arch ngram --arch-config '{"embed_dim": 64}'
    # TF-IDF logistic regression + slug-shape features, fitted in one shot (no epochs)
    python -m pipeline.train --name linear --arch linear --C 30
    # add scraped links to the training split only (val/test stay fixed)
    python -m pipeline.train --name ngram_scraped --arch ngram --extra data/scraped.csv
    # exact-match memory of scraped slugs (see pipeline/memory.py); val/test then
    # estimate leaderboard accuracy if its links come from the same crawl
    python -m pipeline.train --name linear_mem --arch linear --memory data/scraped/fox_links.csv
    # final model on every labelled link, exported as the submission weights
    python -m pipeline.train --name ngram_final --arch ngram --epochs 8 --final --export model.pt

Each run writes runs/<name>/{config.json, metrics.csv, model.pt, summary.json} and
upserts one row in runs/summary.csv. Model selection uses val accuracy only; the
test split is scored once, with the best-val checkpoint, at the end of the run.
Plot the runs with `python -m pipeline.plot`.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from pipeline.data import (BALANCE_MODES, DEFAULT_SPLITS_DIR, Example, add_extra_training_data,
                           class_weights, load_labeled, load_splits, to_model_inputs)
from pipeline.linear import fit_linear
from pipeline.memory import DEFAULT_MEMORY_SIZE, build_memory, parse_absent_bias

REPO_ROOT = Path(__file__).resolve().parent.parent
# Architectures fitted in one shot instead of by SGD epochs: arch -> fit(model, texts, labels, C)
CLOSED_FORM = {"linear": fit_linear}
SUMMARY_FIELDS = ["run", "arch", "final", "epochs", "best_epoch", "val_acc", "test_acc",
                  "n_train", "extra", "memory", "lr", "batch_size", "weight_decay", "C", "seed",
                  "arch_config", "params", "ckpt_mb", "ms_per_example", "train_s", "timestamp"]


def load_module(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model: torch.nn.Module, encoded: Sequence[Any], labels: torch.Tensor, *,
              batch_size: int, device: str,
              optimizer: Optional[torch.optim.Optimizer] = None,
              rng: Optional[np.random.Generator] = None,
              class_weights: Optional[Sequence[float]] = None) -> Tuple[float, float]:
    """One pass over the data; trains if an optimizer is given. Returns (loss, accuracy).

    class_weights (training only) weight the cross-entropy per class.
    """
    weight = (torch.tensor(class_weights, dtype=torch.float32, device=device)
              if class_weights is not None and optimizer is not None else None)
    training = optimizer is not None
    model.train(training)
    order = rng.permutation(len(encoded)) if (training and rng is not None) else np.arange(len(encoded))
    total_loss, correct = 0.0, 0
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        inputs = model.collate([encoded[i] for i in idx])
        targets = labels[idx].to(device)
        with torch.set_grad_enabled(training):
            logits = model(*(t.to(device) for t in inputs))
            loss = F.cross_entropy(logits, targets, weight=weight)
        if training:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * len(idx)
        correct += (logits.argmax(dim=-1) == targets).sum().item()
    n = max(1, len(order))
    return total_loss / n, correct / n


def time_predict(model: torch.nn.Module, texts: Sequence[str], batch_size: int = 32) -> float:
    """CPU-style inference time per example in ms, including encoding, like the leaderboard."""
    start = time.perf_counter()
    for i in range(0, len(texts), batch_size):
        model.predict(texts[i:i + batch_size])
    return (time.perf_counter() - start) / max(1, len(texts)) * 1000.0


def upsert_summary(path: Path, row: Dict[str, Any]) -> None:
    rows: List[Dict[str, Any]] = []
    if path.is_file():
        with open(path, newline="") as f:
            rows = [r for r in csv.DictReader(f) if r.get("run") != row["run"]]
    rows.append(row)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def check_submission(model_mod: ModuleType, arch: str, arch_config: Dict[str, Any],
                     state_dict: Dict[str, torch.Tensor]) -> bool:
    """Does model.py's no-argument Model() match this checkpoint exactly?"""
    try:
        sub_sd = model_mod.Model().state_dict()
    except Exception as exc:  # noqa: BLE001 - report any construction failure
        print(f"  model.Model() failed to build: {exc!r}")
        return False
    same = (sub_sd.keys() == state_dict.keys()
            and all(sub_sd[k].shape == state_dict[k].shape for k in sub_sd))
    if not same or getattr(model_mod, "SUBMISSION_ARCH", None) != arch:
        print("  model.py's Model() does not match this checkpoint. Set in model.py:\n"
              f"    SUBMISSION_ARCH = {arch!r}\n"
              f"    SUBMISSION_CONFIG = {arch_config!r}")
        return False
    if dict(getattr(model_mod, "SUBMISSION_CONFIG", {})) != arch_config:
        print("  Shapes match, but SUBMISSION_CONFIG differs from the training config "
              f"({arch_config!r}); non-shape settings such as n-gram ranges may differ.")
        return False
    return True


def run_official_eval(weights: Path, csv_path: Path) -> Optional[float]:
    cmd = [sys.executable, str(REPO_ROOT / "eval_project_b.py"),
           "--model", str(REPO_ROOT / "model.py"), "--preprocess", str(REPO_ROOT / "preprocess.py"),
           "--csv", str(csv_path), "--weights", str(weights)]
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        print(f"  eval_project_b.py failed on {csv_path.name}:\n{out.stderr.strip()[-2000:]}")
        return None
    match = re.search(r"accuracy:\s*([0-9.]+)", out.stdout)
    return float(match.group(1)) if match else None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="run name; output goes to runs/<name>/")
    p.add_argument("--arch", required=True, help="key of model.ARCHITECTURES, e.g. baseline or ngram")
    p.add_argument("--arch-config", default="{}", help="JSON of constructor overrides")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--C", type=float, default=30.0,
                   help="inverse L2 strength for closed-form archs (linear)")
    p.add_argument("--patience", type=int, default=0,
                   help="stop after this many epochs without val improvement (0 = never)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    p.add_argument("--splits-dir", default=str(REPO_ROOT / DEFAULT_SPLITS_DIR))
    p.add_argument("--extra", nargs="*", default=[], help="extra labelled CSVs, train split only")
    p.add_argument("--extra-balance", choices=BALANCE_MODES, default="sample",
                   help="sample: draw equal numbers of extra links per class (default); "
                        "weight: keep all extra links and weight the classes in the loss; "
                        "none: keep all, unweighted")
    p.add_argument("--memory", nargs="*", default=[],
                   help="CSVs of scraped links for the exact-match slug memory (linear only); "
                        "training links are added to it too")
    p.add_argument("--absent-bias", type=parse_absent_bias, default="auto",
                   help="score shift for slugs not in memory: auto (Bayes' rule) or a number")
    p.add_argument("--final", action="store_true",
                   help="train on train+val+test(+extra) for --epochs, no model selection")
    p.add_argument("--export", default=None,
                   help="copy the checkpoint here (e.g. model.pt) and verify it with eval_project_b.py")
    p.add_argument("--runs-dir", default=str(REPO_ROOT / "runs"))
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    arch_config: Dict[str, Any] = json.loads(args.arch_config)
    if args.memory and not arch_config.get("memory_size"):
        arch_config["memory_size"] = DEFAULT_MEMORY_SIZE
    run_dir = Path(args.runs_dir) / args.name
    if run_dir.exists() and not args.overwrite:
        raise SystemExit(f"{run_dir} exists; pick another --name or pass --overwrite.")
    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    model_mod = load_module(REPO_ROOT / "model.py", "submission_model")
    preprocess = load_module(REPO_ROOT / "preprocess.py", "submission_preprocess")
    if args.arch not in model_mod.ARCHITECTURES:
        raise SystemExit(f"--arch must be one of {sorted(model_mod.ARCHITECTURES)}")

    splits = load_splits(args.splits_dir)
    # labelled links for the memory: the provided links only, before extras are mixed in
    memory_labelled = (splits["train"] + splits["val"] + splits["test"]) if args.final \
        else list(splits["train"])
    extra_info = (add_extra_training_data(splits, args.extra, balance=args.extra_balance,
                                          seed=args.seed) if args.extra else None)
    if extra_info:
        print(f"Extra training links: {extra_info}")
        if not extra_info["added"]:
            print("  (nothing added: sampling needs extra links from both outlets; "
                  "use --extra-balance weight or none to add them anyway)")
    if args.final:
        train_examples: List[Example] = splits["train"] + splits["val"] + splits["test"]
        eval_sets: Dict[str, List[Example]] = {}
    else:
        train_examples = splits["train"]
        eval_sets = {"val": splits["val"], "test": splits["test"]}

    model = model_mod.ARCHITECTURES[args.arch](**arch_config).to(args.device)
    n_params = sum(p.numel() for p in model.parameters())

    closed_form = args.arch in CLOSED_FORM
    t0 = time.perf_counter()
    texts = {"train": to_model_inputs(train_examples, preprocess)}
    texts.update({k: to_model_inputs(v, preprocess) for k, v in eval_sets.items()})
    labels = {"train": torch.tensor([ex.label for ex in train_examples])}
    labels.update({k: torch.tensor([ex.label for ex in v]) for k, v in eval_sets.items()})
    cw = (class_weights(labels["train"].tolist())
          if args.extra and args.extra_balance == "weight" else None)
    fit_s = 0.0
    if closed_form:  # fit first: encode() depends on the fitted vocabulary
        CLOSED_FORM[args.arch](model, texts["train"], labels["train"].numpy(), C=args.C,
                               class_weight=cw)
        fit_s = time.perf_counter() - t0
    memory_info = None
    if args.memory:
        if not hasattr(model, "set_memory"):
            raise SystemExit(f"--memory needs an arch with a slug memory (linear), not {args.arch}")
        memory_info = build_memory(model, memory_labelled, load_labeled(args.memory), preprocess,
                                   args.absent_bias)
        print(f"Slug memory: {memory_info}")
    encoded = {k: [model.encode(str(t)) for t in v] for k, v in texts.items()}
    print(f"[{args.name}] arch={args.arch} params={n_params:,} train={len(train_examples)} "
          + " ".join(f"{k}={len(v)}" for k, v in eval_sets.items())
          + f" | {'fitted and ' if closed_form else ''}encoded in {time.perf_counter() - t0:.1f}s")

    config = {**vars(args), "arch_config": arch_config, "params": n_params,
              "n_train": len(train_examples), "extra_info": extra_info,
              "memory_info": memory_info}
    for key in ("splits_dir", "runs_dir", "export"):  # repo-relative, so configs are portable
        if config[key] and Path(config[key]).resolve().is_relative_to(REPO_ROOT):
            config[key] = str(Path(config[key]).resolve().relative_to(REPO_ROOT))
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    # Closed-form archs are already fitted: one "epoch" that only evaluates.
    optimizer = None if closed_form else torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    rng = np.random.default_rng(args.seed)
    ckpt_path = run_dir / "model.pt"
    best_val, best_epoch, stale = -1.0, 0, 0
    metrics: List[Dict[str, Any]] = []
    t_train = time.perf_counter() - fit_s
    for epoch in range(1, (1 if closed_form else args.epochs) + 1):
        t_epoch = time.perf_counter()
        tr_loss, tr_acc = run_epoch(model, encoded["train"], labels["train"],
                                    batch_size=args.batch_size if optimizer else 256,
                                    device=args.device, optimizer=optimizer, rng=rng,
                                    class_weights=cw)
        row: Dict[str, Any] = {"epoch": epoch, "train_loss": round(tr_loss, 5),
                               "train_acc": round(tr_acc, 5)}
        msg = f"epoch {epoch:3d} | train loss {tr_loss:.4f} acc {tr_acc:.4f}"
        if "val" in encoded:
            va_loss, va_acc = run_epoch(model, encoded["val"], labels["val"],
                                        batch_size=256, device=args.device)
            row.update(val_loss=round(va_loss, 5), val_acc=round(va_acc, 5))
            msg += f" | val loss {va_loss:.4f} acc {va_acc:.4f}"
            if va_acc > best_val:
                best_val, best_epoch, stale = va_acc, epoch, 0
                torch.save(model.state_dict(), ckpt_path)
                msg += " *"
            else:
                stale += 1
        row["seconds"] = round(time.perf_counter() - t_epoch, 2)
        metrics.append(row)
        print(msg)
        if args.patience and stale >= args.patience:
            print(f"early stop: no val improvement for {args.patience} epochs")
            break
    train_s = time.perf_counter() - t_train

    with open(run_dir / "metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics[0].keys()))
        writer.writeheader()
        writer.writerows(metrics)

    if args.final:
        torch.save(model.state_dict(), ckpt_path)
        best_epoch = len(metrics)
    state_dict = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.to("cpu")

    test_acc = None
    if "test" in encoded:
        _, test_acc = run_epoch(model, encoded["test"], labels["test"], batch_size=256, device="cpu")
    timing_texts = texts.get("val", texts["train"])[:1000]
    ms_per_example = time_predict(model, timing_texts)
    summary = {
        "run": args.name, "arch": args.arch, "final": args.final, "epochs": len(metrics),
        "best_epoch": best_epoch, "val_acc": round(best_val, 5) if best_val >= 0 else "",
        "test_acc": round(test_acc, 5) if test_acc is not None else "",
        "n_train": len(train_examples), "extra": " ".join(args.extra),
        "memory": (" ".join(args.memory) + f" [bias {memory_info['absent_bias']}]") if memory_info else "",
        "lr": args.lr,
        "batch_size": args.batch_size, "weight_decay": args.weight_decay,
        "C": args.C if closed_form else "", "seed": args.seed,
        "arch_config": json.dumps(arch_config), "params": n_params,
        "ckpt_mb": round(ckpt_path.stat().st_size / 2**20, 1),
        "ms_per_example": round(ms_per_example, 3), "train_s": round(train_s, 1),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    upsert_summary(Path(args.runs_dir) / "summary.csv", summary)
    print(f"[{args.name}] best epoch {best_epoch} val_acc {summary['val_acc']} "
          f"test_acc {summary['test_acc']} | {ms_per_example:.3f} ms/example | {ckpt_path}")

    if args.export:
        export_path = Path(args.export)
        if not export_path.is_absolute():
            export_path = REPO_ROOT / export_path
        shutil.copyfile(ckpt_path, export_path)
        print(f"Exported checkpoint to {export_path}")
        if check_submission(model_mod, args.arch, arch_config, state_dict):
            for name in ("val", "test"):
                acc = run_official_eval(export_path, Path(args.splits_dir) / f"{name}.csv")
                note = " (in training data)" if args.final else ""
                print(f"  eval_project_b.py on {name}.csv: accuracy {acc}{note}")


if __name__ == "__main__":
    main()
