# News Source Classification — tuned linear model

This branch contains the selected linear classifier and the full C/shape-weight/NB experiment records. The original model is preserved on `main` and in `original_submission/`.

**Selected configuration:** `C=100`, `shape_scale=0.25`, `nb_alpha=0` (NB disabled), exact-match memory disabled. The root `model.pt` is refitted on all 4,800 provided examples.

| Configuration | Development 5-fold OOF accuracy | Held-out test accuracy |
|---|---:|---:|
| Original classifier: C=30, shape=1, NB off | 84.02% | 83.91% (610/727) |
| **Selected: C=100, shape=0.25, NB off** | **84.36%** | **84.18% (612/727)** |
| Best NB attempt: C=100, shape=0.25, alpha=0.25 | 83.65% | 83.49% (607/727) |

All 15 candidates share the same five grouped folds over the original train+validation data (4,073 links). Selection was frozen before evaluating the reserved 727-link test set. The improvement is small (two additional correct test predictions); it is not a claim of statistically significant improvement. These memory-free results are not directly comparable with the memory-enabled leaderboard score.

## Submission files

Upload the three root files: `model.py`, `preprocess.py`, and `model.pt`. They use PyTorch and the Python standard library for inference. Training feature scaling and NB transforms are folded into the exported coefficients.

The full-data submission weights include the original test links in training. Use the separate development-only checkpoints in `runs/linear_tuning_20261204/evaluation_models/` to reproduce held-out test results.

## Reproduce

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-tuning.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m pipeline.tune_linear --out runs/linear_tuning_reproduce
```

See [EXPERIMENTS.md](EXPERIMENTS.md) for the detailed Chinese experiment report and commands. [Candidate metrics](runs/linear_tuning_20261204/candidates.csv), [selection](runs/linear_tuning_20261204/selection.json), [held-out results](runs/linear_tuning_20261204/heldout_test.json), and [verification](runs/linear_tuning_20261204/verification.json) are included. The original split files are unchanged.
