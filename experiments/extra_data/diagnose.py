"""Why does adding scraped links lower accuracy? Checks you can rerun.

Part 1 · distribution checks (no model training, ~10 s)
  - how many scraped links are new (not already a labelled headline)
  - which months the labelled links come from vs the scraped links
    (labelled links have no date, so they are dated by matching them to scraped links)
  - slug length and very short slugs, per class
  - adversarial validation: can a classifier tell labelled links from scraped
    links of the SAME outlet? AUC ~0.5 = same distribution, near 1.0 = shift.

Part 2 · controlled CV ablations (the repo's linear model, C=30)
  Every setting uses the same 5 grouped folds as pipeline.cv, so the results are
  paired: each fold's accuracy is compared with the no-extra run on that fold.
  Only the training folds get extra links; the test fold is always labelled data.
  coreK picks sitemaps by where ALL labelled links live (as the Fox scrape did), so it
  estimates the leaderboard case (links from the same crawl), not unseen time periods.

Run from the repo root:
    python experiments/extra_data/diagnose.py                      # everything
    python experiments/extra_data/diagnose.py --skip-cv            # part 1 only
    python experiments/extra_data/diagnose.py --settings none n2000 w0.1
Results are also written to runs/extra_data_diagnosis.csv.
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score  # noqa: E402

from pipeline.data import (LABELS, Example, label_from_url, load_splits,  # noqa: E402
                           reduce_url, to_model_inputs)
from pipeline.linear import fit_linear  # noqa: E402
from pipeline.train import load_module, run_epoch, set_seed  # noqa: E402

FOX, NBC = 0, 1
SCRAPED = {"fox": REPO_ROOT / "data/scraped/fox_links.csv",
           "nbc": REPO_ROOT / "data/scraped/nbc_links.csv"}


# =========================================================
# Loading
# =========================================================
SITEMAP_OF: Dict[str, str] = {}   # url -> sitemap it was listed in (if the CSV records it)
CORE_COUNTS: Counter = Counter()  # sitemap -> number of labelled links it lists


def load_scraped() -> List[Tuple[Example, str]]:
    """(example, 'YYYY-MM') for every scraped link; month from lastmod (Fox) or month (NBC)."""
    out, seen = [], set()
    for path in SCRAPED.values():
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                url = row["url"].strip()
                label = label_from_url(url)
                if label is None or url in seen:
                    continue
                seen.add(url)
                if row.get("sitemap"):
                    SITEMAP_OF[url] = row["sitemap"]
                month = (row.get("lastmod") or row.get("month") or "")[:7]
                out.append((Example(url=url, label=label, reduced=reduce_url(url)), month))
    return out


def n_words(reduced: str) -> int:
    return len([w for w in reduced.strip("/").split("-") if w])


# =========================================================
# Part 1 · distribution checks
# =========================================================
def month_summary(months: List[str]) -> str:
    months = sorted(m for m in months if m)
    if not months:
        return "no dates"
    c = Counter(months)
    top = ", ".join(f"{m} ({n})" for m, n in c.most_common(3))
    return f"{months[0]} → {months[-1]}  ({len(c)} months; most: {top})"


def adversarial_auc(a: List[str], b: List[str], seed: int = 0) -> float:
    """5-fold AUC of a TF-IDF + LR classifier separating slug set a from slug set b."""
    rng = random.Random(seed)
    n = min(len(a), len(b))
    a, b = rng.sample(a, n), rng.sample(b, n)
    texts = [t.strip("/").replace("-", " ") for t in a + b]
    y = np.array([0] * n + [1] * n)
    X = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit_transform(texts)
    return float(cross_val_score(LogisticRegression(C=4, max_iter=2000), X, y, cv=5,
                                 scoring="roc_auc").mean())


def distribution_checks(labelled: List[Example], scraped: List[Tuple[Example, str]]) -> List[Dict]:
    rows = []
    month_of = {}
    for ex, m in scraped:
        month_of.setdefault(ex.reduced, m)
    known = {ex.reduced for ex in labelled}
    new = [(ex, m) for ex, m in scraped if ex.reduced not in known]

    print("\n=== 1. Distribution checks ===")
    for c, name in enumerate(LABELS):
        lab = [ex for ex in labelled if ex.label == c]
        scr = [(ex, m) for ex, m in scraped if ex.label == c]
        ext = [(ex, m) for ex, m in new if ex.label == c]
        matched = [month_of[ex.reduced] for ex in lab if ex.reduced in month_of]
        lab_len = np.mean([n_words(ex.reduced) for ex in lab])
        ext_len = np.mean([n_words(ex.reduced) for ex, _ in ext]) if ext else float("nan")
        lab_short = np.mean([n_words(ex.reduced) < 3 for ex in lab])
        ext_short = np.mean([n_words(ex.reduced) < 3 for ex, _ in ext]) if ext else float("nan")
        auc = adversarial_auc([ex.reduced for ex in lab], [ex.reduced for ex, _ in ext]) if ext else float("nan")
        print(f"\n[{name}]")
        print(f"  labelled links            {len(lab):>7,}")
        print(f"  scraped links             {len(scr):>7,}   new (not a labelled headline): {len(ext):,}")
        print(f"  labelled found in scrape  {len(matched) / len(lab):>7.1%}")
        print(f"  labelled months (matched) {month_summary(matched)}")
        print(f"  new scraped months        {month_summary([m for _, m in ext])}")
        print(f"  mean slug words           labelled {lab_len:.1f}  vs  new scraped {ext_len:.1f}")
        print(f"  slugs with < 3 words      labelled {lab_short:.1%}  vs  new scraped {ext_short:.1%}")
        print(f"  adversarial AUC           {auc:.3f}   (0.5 = indistinguishable, 1.0 = clearly different)")
        rows.append({"section": "distribution", "setting": name, "labelled": len(lab), "new_scraped": len(ext),
                     "coverage": round(len(matched) / len(lab), 4), "labelled_words": round(lab_len, 2),
                     "scraped_words": round(ext_len, 2), "labelled_short": round(lab_short, 4),
                     "scraped_short": round(ext_short, 4), "adversarial_auc": round(auc, 4)})
    return rows


# =========================================================
# Part 2 · controlled CV ablations
# =========================================================
def months_of_labelled(labelled: List[Example], scraped: List[Tuple[Example, str]]) -> Dict[int, set]:
    """Per class, the months its labelled links come from (dated via the scrape)."""
    month_of = {}
    for ex, m in scraped:
        month_of.setdefault(ex.reduced, m)
    return {c: {month_of[ex.reduced] for ex in labelled
                if ex.label == c and month_of.get(ex.reduced)} for c in (FOX, NBC)}


def pick_extra(pool: List[Tuple[Example, str]], setting: str, rng: random.Random,
               label_months: Dict[int, set]) -> Tuple[List[Example], float]:
    """Return (extra examples, sample weight) for one setting; always class-balanced."""
    weight = 1.0
    per_class: Optional[int] = None
    cand = pool
    if setting.startswith("n"):                      # n2000 = 2,000 extra links per class
        per_class = int(setting[1:])
    elif setting.startswith("w"):                    # w0.1 = all extra links, loss weight 0.1
        weight = float(setting[1:])
    elif setting == "time":                          # each outlet: only months its labelled links come from
        cand = [(ex, m) for ex, m in pool if m in label_months[ex.label]]
    elif setting.startswith("core"):                 # core20 = only sitemaps holding >= 20 labelled links
        k = int(setting[4:] or 20)
        cand = [(ex, m) for ex, m in pool if CORE_COUNTS.get(SITEMAP_OF.get(ex.url, ""), 0) >= k]
    elif setting == "long":                          # drop slugs with < 3 words (section / video pages)
        cand = [(ex, m) for ex, m in pool if n_words(ex.reduced) >= 3]
    elif setting != "all":
        raise SystemExit(f"unknown setting {setting!r}")
    by = {c: [ex for ex, _ in cand if ex.label == c] for c in (FOX, NBC)}
    n = min(len(v) for v in by.values())
    if per_class is not None:
        n = min(n, per_class)
    return [ex for c in (FOX, NBC) for ex in rng.sample(by[c], n)], weight


def run_cv(settings: List[str], labelled: List[Example], scraped: List[Tuple[Example, str]],
           folds: int, seed: int, C: float) -> List[Dict]:
    model_mod = load_module(REPO_ROOT / "model.py", "submission_model")
    preprocess = load_module(REPO_ROOT / "preprocess.py", "submission_preprocess")
    texts = np.array(to_model_inputs(labelled, preprocess), dtype=object)
    labels = np.array([ex.label for ex in labelled])
    groups = np.array([ex.reduced for ex in labelled])
    known = set(groups)
    pool = [(ex, m) for ex, m in scraped if ex.reduced not in known]   # never a labelled headline
    label_months = months_of_labelled(labelled, scraped)
    # labelled links per sitemap (the Fox scrape was chosen this way: pages holding the labelled links)
    labelled_reduced = set(groups)
    CORE_COUNTS.clear()
    CORE_COUNTS.update(Counter(SITEMAP_OF[ex.url] for ex, _ in scraped
                               if ex.url in SITEMAP_OF and ex.reduced in labelled_reduced))
    splits = list(StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
                  .split(texts, labels, groups))

    print(f"\n=== 2. CV ablations ({folds} folds, seed {seed}, C={C}) ===")
    for c in (FOX, NBC):
        print(f"labelled {LABELS[c]} months used by 'time': {sorted(label_months[c])}")
    results: Dict[str, List[float]] = {}
    sizes: Dict[str, int] = {}
    for setting in settings:
        accs, t0 = [], time.perf_counter()
        for k, (tr, te) in enumerate(splits, 1):
            set_seed(seed + k)
            tr_texts, tr_labels = list(texts[tr]), list(labels[tr])
            sw = None
            if setting != "none":
                extra, w = pick_extra(pool, setting, random.Random(seed + k), label_months)
                tr_texts += to_model_inputs(extra, preprocess)
                tr_labels += [ex.label for ex in extra]
                sw = [1.0] * len(tr) + [w] * len(extra)
                sizes[setting] = len(extra)
            model = model_mod.ARCHITECTURES["linear"]()
            fit_linear(model, tr_texts, np.array(tr_labels), C=C, sample_weight=sw)
            _, acc = run_epoch(model, [model.encode(str(t)) for t in texts[te]],
                               torch.tensor(labels[te]), batch_size=256, device="cpu")
            accs.append(acc)
        results[setting] = accs
        print(f"  {setting:<8} extra={sizes.get(setting, 0):>6,}  acc {np.mean(accs):.4f} ± {np.std(accs):.4f}"
              f"   [{time.perf_counter() - t0:.0f}s]", flush=True)

    rows = []
    base = results.get("none")
    print("\n  setting   mean acc   Δ vs none   folds better/worse")
    for setting, accs in results.items():
        row = {"section": "cv", "setting": setting, "extra_links": sizes.get(setting, 0),
               "mean_acc": round(float(np.mean(accs)), 5), "std_acc": round(float(np.std(accs)), 5),
               "fold_accs": " ".join(f"{a:.4f}" for a in accs)}
        line = f"  {setting:<8}  {np.mean(accs):.4f}"
        if base is not None and setting != "none":
            d = np.array(accs) - np.array(base)
            row.update(delta=round(float(d.mean()), 5), folds_better=int((d > 0).sum()),
                       folds_worse=int((d < 0).sum()))
            line += f"     {d.mean():+.4f}     {(d > 0).sum()}/{(d < 0).sum()}"
        print(line)
        rows.append(row)
    print("\n  Reading it: a drop is real only if most folds move the same way (e.g. 0/5 better)"
          "\n  and |Δ| is larger than the fold std. Otherwise it is noise.")
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--settings", nargs="*",
                   default=["none", "all", "n500", "n2000", "n8000", "w0.3", "w0.1", "time", "long"],
                   help="none | all | nN (N links per class) | wX (all, loss weight X) | time | long | coreK (sitemaps with >= K labelled links)")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--C", type=float, default=30.0)
    p.add_argument("--skip-cv", action="store_true")
    p.add_argument("--out", default=str(REPO_ROOT / "runs" / "extra_data_diagnosis.csv"))
    args = p.parse_args()

    splits = load_splits(str(REPO_ROOT / "data/splits"))
    labelled = splits["train"] + splits["val"] + splits["test"]
    scraped = load_scraped()
    rows = distribution_checks(labelled, scraped)
    if not args.skip_cv:
        rows += run_cv(args.settings, labelled, scraped, args.folds, args.seed, args.C)

    fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("section", "setting"), k))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
