"""Why is the leaderboard score higher than our held-out score?

Trains the same no-memory model as submissions/no_memory_heldout (linear, C=30,
train split + class-balanced scraped links), except that 10% of the scraped links
are set aside first. Then it scores four groups of links:

  seen scraped    scraped links the model was trained on
  unseen scraped  scraped links set aside before training (same sitemaps, never trained on)
  val / test      the fixed labelled splits (never trained on, de-duplicated against the scrape)

If "seen" is near 100% and "unseen" is near val/test, the gap is overlap: a leaderboard
link that also appears in the scraped training data is answered almost perfectly, an
unseen one at the held-out rate. The last table shows what leaderboard score each
overlap fraction would give.

    python diagnose/seen_vs_unseen.py
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from pipeline.data import load_labeled, load_splits, to_model_inputs  # noqa: E402
from pipeline.linear import fit_linear  # noqa: E402
from pipeline.train import load_module, run_epoch  # noqa: E402

SEED, HOLD_FRAC, C = 0, 0.10, 30.0
SCRAPED = [str(REPO_ROOT / "data/scraped/fox_links.csv"), str(REPO_ROOT / "data/scraped/nbc_links.csv")]


def main() -> None:
    model_mod = load_module(REPO_ROOT / "model.py", "submission_model")
    preprocess = load_module(REPO_ROOT / "preprocess.py", "submission_preprocess")
    splits = load_splits(str(REPO_ROOT / "data/splits"))
    labelled = {ex.reduced for exs in splits.values() for ex in exs}

    # Scraped pool: one link per headline, never a labelled headline (as pipeline/data.py does)
    pool, seen_red = [], set(labelled)
    for ex in load_labeled(SCRAPED):
        if ex.reduced not in seen_red:
            seen_red.add(ex.reduced)
            pool.append(ex)
    rng = random.Random(SEED)
    by = {c: [ex for ex in pool if ex.label == c] for c in (0, 1)}
    for v in by.values():
        rng.shuffle(v)
    held = {c: v[:int(len(v) * HOLD_FRAC)] for c, v in by.items()}
    rest = {c: v[int(len(v) * HOLD_FRAC):] for c, v in by.items()}
    n = min(len(v) for v in rest.values())                       # class-balanced, like --extra
    extra = [ex for c in (0, 1) for ex in rest[c][:n]]
    unseen = [ex for c in (0, 1) for ex in held[c][:min(len(held[0]), len(held[1]))]]
    seen_sample = rng.sample(extra, len(unseen))

    train = splits["train"] + extra
    print(f"training rows: {len(train):,}  (train split {len(splits['train']):,} + scraped {len(extra):,})")
    print(f"set aside before training: {len(unseen):,} scraped links (balanced)\n")
    model = model_mod.ARCHITECTURES["linear"]()
    fit_linear(model, to_model_inputs(train, preprocess), np.array([ex.label for ex in train]), C=C)

    def acc(examples):
        texts = to_model_inputs(examples, preprocess)
        _, a = run_epoch(model, [model.encode(str(t)) for t in texts],
                         torch.tensor([ex.label for ex in examples]), batch_size=256, device="cpu")
        return a

    results = {"seen scraped (trained on)": acc(seen_sample),
               "unseen scraped (set aside)": acc(unseen),
               "val (labelled, unseen)": acc(splits["val"]),
               "test (labelled, unseen)": acc(splits["test"])}
    print(f"{'group':<30} accuracy")
    for k, v in results.items():
        print(f"{k:<30} {v:.4f}")

    s, u = results["seen scraped (trained on)"], results["test (labelled, unseen)"]
    print(f"\nExpected leaderboard accuracy if a fraction f of its links is in our scraped data:")
    print("   f     accuracy  (= f * seen + (1 - f) * unseen test)")
    for f in (0.0, 0.25, 0.5, 0.6, 0.7, 0.8, 0.9):
        print(f"  {f:.2f}   {f * s + (1 - f) * u:.4f}")
    if s > u:
        print(f"\nA leaderboard score of 0.95 corresponds to f ≈ {(0.95 - u) / (s - u):.2f}.")


if __name__ == "__main__":
    main()
