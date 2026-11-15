"""Labelled data, fixed splits, and the leaderboard's link reduction.

The leaderboard never shows the model a full link: it cuts every URL down to its
headline part (no website, section or words with digits) before calling
preprocess.prepare_data. `reduce_url` copies that reduction from
eval_project_b._hide_answers, and `to_model_inputs` sends the reduced links
through the real prepare_data, so training inputs are exactly what the
leaderboard feeds the model.

Create the fixed splits once (and keep them fixed so runs stay comparable):

    python -m pipeline.data --csv url_train.csv

Splits are grouped by reduced headline, so two links that reduce to the same
input never land on both sides of a split.
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import re
import tempfile
from collections import Counter
from dataclasses import dataclass
from types import ModuleType
from typing import Dict, Iterable, List, Optional, Sequence
from urllib.parse import unquote, urlparse

from sklearn.model_selection import train_test_split

LABELS = ("FoxNews", "NBC")  # class id = position in this tuple
LABEL_TO_ID = {name: i for i, name in enumerate(LABELS)}
SPLIT_NAMES = ("train", "val", "test")
DEFAULT_SPLITS_DIR = "data/splits"


@dataclass(frozen=True)
class Example:
    url: str
    label: int
    reduced: str  # the headline-only link the leaderboard would show, e.g. "/some-headline"


def label_from_url(url: str) -> Optional[int]:
    host = urlparse(url.strip()).netloc.lower()
    if "foxnews" in host:
        return LABEL_TO_ID["FoxNews"]
    if "nbcnews" in host:
        return LABEL_TO_ID["NBC"]
    return None


def reduce_url(url: str) -> str:
    """Same reduction as eval_project_b._hide_answers (keep the two in sync)."""
    parsed = urlparse(url.strip())
    segments = [s for s in parsed.path.split("/") if s]
    last = unquote(segments[-1]) if segments else ""
    last = re.sub(r"\.(html?|shtml|php)$", "", last, flags=re.IGNORECASE)
    words = [w for w in re.split(r"[-_]+", last) if w and not re.search(r"\d", w)]
    return "/" + "-".join(words)


def _read_urls(path: str) -> List[str]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = [row for row in csv.reader(f) if row and row[0].strip()]
    if rows and rows[0][0].strip().lower() == "url":
        rows = rows[1:]
    return [row[0].strip() for row in rows]


def load_labeled(paths: Iterable[str]) -> List[Example]:
    """Read one or more CSVs of full Fox/NBC links (first column, optional 'url' header).

    Links from other sites and exact duplicate URLs are dropped.
    """
    seen = set()
    examples: List[Example] = []
    for path in paths:
        for url in _read_urls(path):
            label = label_from_url(url)
            if label is None or url in seen:
                continue
            seen.add(url)
            examples.append(Example(url=url, label=label, reduced=reduce_url(url)))
    return examples


def make_splits(examples: Sequence[Example], val_frac: float, test_frac: float,
                seed: int) -> Dict[str, List[Example]]:
    """Stratified split grouped by reduced headline."""
    groups: Dict[str, List[Example]] = {}
    for ex in examples:
        groups.setdefault(ex.reduced, []).append(ex)
    keys = sorted(groups)
    # A headline that appears under both outlets is stratified by its majority label.
    strat = [Counter(ex.label for ex in groups[k]).most_common(1)[0][0] for k in keys]
    train_keys, hold_keys, _, hold_strat = train_test_split(
        keys, strat, test_size=val_frac + test_frac, stratify=strat, random_state=seed)
    val_keys, test_keys = train_test_split(
        hold_keys, test_size=test_frac / (val_frac + test_frac), stratify=hold_strat,
        random_state=seed)
    return {name: [ex for k in sorted(ks) for ex in groups[k]]
            for name, ks in zip(SPLIT_NAMES, (train_keys, val_keys, test_keys))}


def write_urls(examples: Sequence[Example], path: str) -> None:
    """Full links with a 'url' header, so eval_project_b.py can run on the file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["url"])
        writer.writerows([ex.url] for ex in examples)


def load_splits(splits_dir: str = DEFAULT_SPLITS_DIR) -> Dict[str, List[Example]]:
    missing = [n for n in SPLIT_NAMES if not os.path.isfile(os.path.join(splits_dir, f"{n}.csv"))]
    if missing:
        raise SystemExit(f"Missing splits {missing} in {splits_dir}. "
                         "Create them with: python -m pipeline.data --csv url_train.csv")
    return {n: load_labeled([os.path.join(splits_dir, f"{n}.csv")]) for n in SPLIT_NAMES}


BALANCE_MODES = ("sample", "weight", "none")


def add_extra_training_data(splits: Dict[str, List[Example]], extra_paths: Sequence[str],
                            balance: str = "sample", seed: int = 0) -> Dict[str, object]:
    """Append extra links (e.g. scraped ones) to the train split only.

    Val and test stay fixed so every run is scored on the same links. Extra links
    whose reduced headline already appears in any split (or earlier in the extra
    files) are skipped, which keeps val/test leak-free and avoids duplicates.
    balance="sample": each class contributes the same number of extra links (a
    random sample down to the smaller class), so one-sided extra data cannot skew
    the class prior. "weight" keeps every link and expects the trainer to weight
    the classes instead (no data thrown away); "none" keeps everything unweighted.
    """
    if balance not in BALANCE_MODES:
        raise ValueError(f"balance must be one of {BALANCE_MODES}")
    known_reduced = {ex.reduced for exs in splits.values() for ex in exs}
    candidates: List[Example] = []
    skipped = 0
    for ex in load_labeled(extra_paths):
        if ex.reduced in known_reduced:
            skipped += 1
            continue
        known_reduced.add(ex.reduced)
        candidates.append(ex)
    available = Counter(LABELS[ex.label] for ex in candidates)
    if balance == "sample":
        by_label = {i: [ex for ex in candidates if ex.label == i] for i in range(len(LABELS))}
        n = min(len(v) for v in by_label.values())
        rng = random.Random(seed)
        candidates = [ex for i in range(len(LABELS)) for ex in rng.sample(by_label[i], n)]
    splits["train"].extend(candidates)
    return {"added": dict(Counter(LABELS[ex.label] for ex in candidates)),
            "available": dict(available), "skipped_overlap": skipped, "balance": balance}


def class_weights(labels: Sequence[int]) -> List[float]:
    """'balanced' class weights n / (k * n_c), as in scikit-learn."""
    counts = Counter(int(y) for y in labels)
    return [len(labels) / (len(LABELS) * max(1, counts[c])) for c in range(len(LABELS))]


def to_model_inputs(examples: Sequence[Example], preprocess: ModuleType) -> List:
    """Run the submission's prepare_data on the reduced links, as the leaderboard does."""
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, newline="",
                                     encoding="utf-8") as tmp:
        writer = csv.writer(tmp)
        writer.writerow(["url"])
        writer.writerows([ex.reduced] for ex in examples)
    try:
        X, _ = preprocess.prepare_data(tmp.name)
    finally:
        os.unlink(tmp.name)
    X = list(X)
    if len(X) != len(examples):
        raise RuntimeError(f"prepare_data returned {len(X)} inputs for {len(examples)} links; "
                           "the leaderboard requires exactly one per row.")
    return X


def _describe(name: str, examples: Sequence[Example]) -> str:
    counts = Counter(LABELS[ex.label] for ex in examples)
    return f"{name:5s} {len(examples):5d} links  " + "  ".join(f"{k}={counts[k]}" for k in LABELS)


def main() -> None:
    p = argparse.ArgumentParser(description="Create fixed train/val/test splits.")
    p.add_argument("--csv", nargs="+", default=["url_train.csv"],
                   help="CSV(s) of full links to split (scraped links usually go to "
                        "pipeline.train --extra instead, so val/test stay fixed)")
    p.add_argument("--out", default=DEFAULT_SPLITS_DIR)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force", action="store_true", help="overwrite existing splits")
    args = p.parse_args()

    if os.path.isfile(os.path.join(args.out, "train.csv")) and not args.force:
        raise SystemExit(f"Splits already exist in {args.out}; pass --force to overwrite "
                         "(runs made on the old splits will no longer be comparable).")
    examples = load_labeled(args.csv)
    splits = make_splits(examples, args.val_frac, args.test_frac, args.seed)
    for name, exs in splits.items():
        write_urls(exs, os.path.join(args.out, f"{name}.csv"))
        print(_describe(name, exs))
    print(f"Wrote splits to {args.out}/ (seed {args.seed}, grouped by reduced headline)")


if __name__ == "__main__":
    main()
