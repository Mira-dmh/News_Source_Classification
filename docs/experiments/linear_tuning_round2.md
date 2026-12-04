# Linear model tuning, round 2 (December 4, 2026)

> Historical experiment. The [project README](../../README.md) identifies the current model; [data adaptation](data_adaptation.md) describes later augmentation experiments. The root files used at this stage were backed up. Commands and inline artifact paths are relative to the repository root.

This round evaluated 56 configurations on the same five folds, for 280 cross-validation fits. The predefined pooled OOF accuracy rule selected **C=300, shape_scale=0.125, nb_alpha=0**. At the time, its refit on all 4,800 supplied rows became the root submission; it has since been superseded.

Compared with round 1, the selected configuration gained only two correct development predictions, tied on test accuracy and worsened log loss. It was the best accuracy result within this search, **not an established stable generalization improvement**.

## Results on the same splits

| Configuration | Five-fold OOF accuracy | OOF log loss | Test accuracy | Test log loss |
|---|---:|---:|---:|---:|
| Original: C=30, shape scale=1, no NB | 84.02% (3422/4073) | 0.36610 | 83.91% (610/727) | 0.36814 |
| Round 1: C=100, shape scale=0.25, no NB | 84.36% (3436/4073) | 0.38163 | 84.18% (612/727) | 0.39018 |
| **Round 2: C=300, shape scale=0.125, no NB** | **84.41% (3438/4073)** | 0.42262 | **84.18% (612/727)** | 0.42258 |
| Best NB: C=30, shape scale=0.25, alpha=4 | 83.70% (3409/4073) | 0.37482 | 82.81% (602/727) | 0.37589 |

The round-2 OOF gain was 0.0491 percentage points: 51 corrections and 49 new errors. Two folds improved and three worsened. On test, seven corrections were offset by seven new errors. Selection always used development OOF results, without switching configurations based on test scores.

Joint NB/C tuning reached 83.70% OOF, below the no-NB winner's 84.41%. This conclusion is limited to the grid and NB implementation below.

## Protocol

- Original train/validation/test files stayed at 3,357/716/727 rows. Train plus validation provided 4,073 development examples.
- `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)` grouped reduced headlines; identical headlines did not cross a fold's training and validation subsets.
- The script checked round-1 data and fold hashes. All 4,073 OOF scores for the round-1 winner were reproduced exactly.
- No NB: C={30,100,300,1000} x shape_scale={0.0625,0.125,0.25,0.5,1}, or 20 configurations.
- With NB: C={0.3,1,3,10,30,100} x shape_scale={0.125,0.25} x alpha={0.25,1,4}, or 36 configurations.
- Each fold fitted its own IDF, complete-word vocabulary and NB statistics. Feature definitions matched round 1.
- Selection used OOF accuracy; ties used log loss, no NB, smaller C, then shape-scale distance from 1.
- Four candidates were evaluated on test only after `selection.json` froze selection. Test-evaluation fits used 4,073 development rows.
- **The 727 test examples had already been evaluated in round 1.** Neither test nor the repeatedly searched development set was a new independent evaluation; tiny gains may reflect selection noise.
- The selected configuration was finally refitted on all 4,800 rows. That export cannot measure generalization on the original local holdouts.
- No scraped data, exact-match memory or new Hugging Face submission was used in this round. Memory-enabled leaderboard results are a different mechanism.

## Preserved versions and verification

- Round-2 submission: `runs/linear_tuning_round2_20261204/submission/`.
- Round-1 submission: `runs/linear_tuning_20261204/submission/`, preserved intact.
- Original memory-enabled version: `original_submission/`, preserved intact.
- `runs/linear_tuning_round2_20261204/` contains candidate metrics, per-example OOF predictions, fold metrics, development-only model outputs, test predictions, logs and execution-time source snapshots. Intermediate candidate weights can be regenerated when absent from Git.
- Every fit checked scikit-learn/PyTorch score equivalence. The four existing unit checks passed. The official evaluator reproduced 612/727 for the selected development-only model; details are in the run's `verification.json`.

## Reproduction

Run from the repository root; dependencies are in `requirements-tuning.txt`:

```bash
.venv/bin/python -m pipeline.tune_linear \
  --out runs/linear_tuning_round2_reproduce \
  --reference-run runs/linear_tuning_20261204 \
  --C 30 100 300 1000 --shape-scales 0.0625 0.125 0.25 0.5 1 \
  --nb-C 0.3 1 3 10 30 100 --nb-shape-scales 0.125 0.25 \
  --nb-alphas 0.25 1 4

OMP_NUM_THREADS=1 .venv/bin/python eval_project_b.py \
  --model runs/linear_tuning_round2_20261204/evaluation_models/c300_shape0p125_nb0/model.py \
  --preprocess runs/linear_tuning_round2_20261204/evaluation_models/c300_shape0p125_nb0/preprocess.py \
  --weights runs/linear_tuning_round2_20261204/evaluation_models/c300_shape0p125_nb0/model.pt \
  --csv data/splits/test.csv
```

Output directories must not exist. Training uses a single CPU thread and introduces no inference dependencies. Generated submission directories are independent of the current root model; keep them separate when reproducing historical experiments.
