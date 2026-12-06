# Linear model tuning, round 1 (December 4, 2026)

> Historical experiment. See [round 2](linear_tuning_round2.md) for the expanded search and the [project README](../../README.md) for the current selected model. This round's three submission files are preserved in `runs/linear_tuning_20261204/submission/`. All commands and inline artifact paths below are relative to the repository root.

This round selected **C=100, shape_scale=0.25, nb_alpha=0 (NB disabled)**. At the time, the root submission was replaced with a refit on all 4,800 supplied rows. The original memory-enabled version was preserved in `original_submission/`. Later rounds superseded that root submission.

## Results

| Configuration | C | Shape scale | NB alpha | Five-fold OOF accuracy | Held-out test accuracy | Correct test predictions |
|---|---:|---:|---:|---:|---:|---:|
| Original settings | 30 | 1.0 | 0.0 | 84.02% | 83.91% | 610/727 |
| Selected tuning candidate | 100 | 0.25 | 0.0 | 84.36% | 84.18% | 612/727 |
| Best NB candidate | 100 | 0.25 | 0.25 | 83.65% | 83.49% | 607/727 |

Against the baseline refitted in this round, OOF accuracy improved by about 0.34 percentage points and test accuracy by 0.28 points, or two examples. This small gain does not establish a stable or statistically significant generalization improvement. Accuracy was the selection metric: OOF log loss increased from 0.36610 to 0.38163, and test log loss from 0.36814 to 0.39018, so probability quality did not improve.

OOF evaluation used 4,073 development rows. The repository's earlier 84.08% cross-validation result used all 4,800 rows and is a different protocol. All candidates in this round shared the same folds and were compared with the newly refitted baseline.

## Protocol

- Original train/validation/test CSVs remained at 3,357/716/727 rows; their SHA-256 hashes are recorded in `protocol.json`.
- Original train and validation were combined into 4,073 development rows. `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)` grouped reduced headlines; assignments are in `development_folds.csv`.
- IDF, the complete-word vocabulary and NB statistics were fitted only on each fold's training subset.
- Stage 1 tested C={3,10,30,100} and shape_scale={0.25,0.5,1.0}: 12 configurations.
- Stage 2 fixed the winning C=100 and shape_scale=0.25, then tested NB alpha={0.25,1,4}: three configurations. It did not jointly search NB and C; conclusions are limited to these settings.
- Selection used pooled OOF accuracy. Ties were resolved by log loss, preference for no NB, smaller C, then distance of the shape scale from 1.
- Selection was frozen in `selection.json` before testing the original settings, stage-1 winner and stage-2 winner. Test results did not change the selection.
- Test-evaluation models were trained on 4,073 development rows. The submission was subsequently refitted on all 4,800 supplied rows.
- No scraped data or exact-match memory was used, and no new leaderboard submission was made in this round. These results are not directly comparable with the memory-enabled 96.99% online score.

## Implementation

`model.py` gained training settings `shape_scale` and `nb_alpha`. `pipeline/linear.py` scales shape features and optionally applies an NB log-count ratio to word n-grams after TF-IDF normalization. NB uses binary document occurrence counts, with NBC as the positive class.

Both transformations are folded into the linear coefficients after fitting. Inference applies neither transformation again and requires no NB buffer, scikit-learn or SciPy: it still uses only PyTorch and the standard library. Defaults (1,0) preserve the earlier feature definition.

## Reproduction

Run from the repository root with the project environment:

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m pipeline.tune_linear --out runs/linear_tuning_reproduce
```

The tuning script refuses to overwrite an existing output directory. Recorded environment: Python 3.13.5, torch 2.9.1, numpy 2.1.3, scipy 1.15.3, scikit-learn 1.6.1; single-threaded CPU.

To reproduce the historical all-data fit in a separate output file:

```bash
.venv/bin/python -m pipeline.train --name linear_tuned_final --arch linear --C 100 --arch-config '{"shape_scale": 0.25, "nb_alpha": 0.0}' --final --export runs/linear_tuned_final/model.pt
```

`--final` uses all supplied data. Any original validation/test scores printed afterward are in-sample scores, not generalization estimates. Use the development-only fit for the recorded held-out comparison:

```bash
OMP_NUM_THREADS=1 .venv/bin/python eval_project_b.py --model runs/linear_tuning_20261204/evaluation_models/c100_shape0p25_nb0/model.py --preprocess runs/linear_tuning_20261204/evaluation_models/c100_shape0p25_nb0/preprocess.py --weights runs/linear_tuning_20261204/evaluation_models/c100_shape0p25_nb0/model.pt --csv data/splits/test.csv
```

Intermediate candidate weights may need regeneration; the selected submission and original backup are retained in Git.

## Recorded artifacts

Under `runs/linear_tuning_20261204/`:

- `candidates.csv`: all 15 configurations.
- `oof/`: per-example out-of-fold predictions for each candidate.
- `fold_metrics/`: accuracy, loss and class recall by fold.
- `selection.json`: selection rule and chosen settings.
- `heldout_test.json`: results after selection was frozen.
- `evaluation_models/`: development-only model outputs used for testing.
- `submission/`: all-data refit, configuration and hashes.
- `experiment_source/`: code snapshot used in the run. Later exporter changes handled updated root configurations and automated source snapshots; the mathematics and selection logic were unchanged.

`original_submission/` retains the original memory-enabled model, preprocessing and weights with verified hashes.
