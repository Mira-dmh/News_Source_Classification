# Training with balanced extra data (December 4, 2026)

> Historical full-data augmentation experiment. Later [sampling and weighting experiments](data_adaptation.md) achieved a modest recovery. See the [project README](../../README.md) for the current selected model. Inline paths and commands are relative to the repository root.

**Adding all 84,402 balanced extra rows did not beat the original-data model.** The root submission was therefore retained at this stage. Experiment outputs were saved locally before later publication; the best fixed-split model from this round is in `runs/linear_balanced_regularized_20261204/submission/`.

## Results on the same splits

| Training configuration | C | Shape scale | Training rows | Validation accuracy (716) | Test accuracy (727) |
|---|---:|---:|---:|---:|---:|
| Previous settings, refitted on original train | 100 | 0.25 | 3,357 | 84.22% (603/716) | 83.91% (610/727) |
| **Best original-data model in this round** | **300** | **0.125** | **3,357** | **84.36% (604/716)** | **84.46% (614/727)** |
| Balanced extras with round-1 settings | 100 | 0.25 | 87,759 | 81.15% (581/716) | 82.53% (600/727) |
| Balanced extras with round-2 settings | 300 | 0.125 | 87,759 | 81.56% (584/716) | 82.26% (598/727) |
| Best augmented candidate, selected on validation | 30 | 0.125 | 87,759 | 81.70% (585/716) | 83.08% (604/727) |

Relative to the best original-data control, the best augmented model lost 19 correct validation predictions (about 2.65 percentage points) and 10 correct test predictions (about 1.38 points). Validation log loss rose from 0.41170 to 0.67829; test log loss rose from 0.40882 to 0.58979.

Every score above comes from a model fitted on original train or train plus extras. The earlier 84.18% test result used 4,073 train-plus-validation rows; earlier five-fold results also used another protocol. The old all-data root export contained the local holdouts and was not used to evaluate them here.

## Data and selection protocol

- Original train/validation/test remained 3,357/716/727 rows, with identical CSV SHA-256 hashes.
- The 84,402 extras came directly from `data/curated/extra_20261204_final/extra_balanced.csv`: 42,201 per outlet, without resampling.
- Before fitting, the pipeline rechecked hashes, labels, canonical URLs, NBC article IDs and model-input duplicate keys. Extras had zero overlap with all three supplied splits.
- Original train contained 1,654 Fox and 1,703 NBC rows. Augmented train contained 43,855 Fox and 43,904 NBC rows, totaling 87,759.
- The first model family used word n-gram TF-IDF and shape features in a linear classifier. NB and exact-match memory were disabled. IDF, vocabulary and coefficients were fitted on training data only.
- Seed 42, single-threaded CPU, and the same environment as the two tuning rounds were used.
- Four initial fits compared two prior configurations with and without extras. After validation accuracy fell and log loss rose, a stronger-regularization grid added C={0.1,0.3,1,3,10,30} x shape_scale={0.125,0.25}, or 12 fits.
- There were 16 distinct fits: two original-data controls and 14 augmented candidates. The follow-up reused the first four fits and predictions after checking hashes rather than retraining them.
- Selection used validation accuracy, then validation log loss, preference for C=100, then fewer training rows. Each round froze `selection.json` before scoring test.
- The follow-up grid was informed by validation, not test. Test had already been inspected in earlier experiments and initial comparisons, so it was a reused holdout.
- No validation/test rows were merged back into fitting. Saved fixed-split exports correspond to the reported results.

## Why class balance was insufficient

NBC Select accounted for 17.50% of original train, 17.42% of validation and 3.47% of the extras. Extra rows were about 25 times as numerous as original train, substantially changing its composition despite balanced source labels.

Select alone does not explain the decline: on 62 validation Select links, the original-data winner got 62 correct and the augmented winner got 61, only one net loss. Other errors came from other sections. `section_distribution.csv` and `validation_by_section.csv` record the distributions and subgroup results. This round did not isolate causality or alter sampling weights.

The result shows that full augmentation performed worse within this parameter range, not that every use of additional data must hurt.

## Preserved artifacts

Under `runs/linear_balanced_regularized_20261204/`:

- `submission/`: fixed-split winner, C=300, shape_scale=0.125, fitted on 3,357 original training rows; this is the 84.36%/84.46% model.
- `best_augmented_model/`: validation-selected augmented candidate, C=30 and shape_scale=0.125, trained on 87,759 rows.
- `candidates/`: outputs, configurations and validation/test prediction records for the 16 candidates. Intermediate weights may need regeneration if omitted from Git.
- `comparison.csv`, `selection.json`, `decision.json`: complete metrics, selection and retention decisions.
- `protocol.json`, `augmented_train_manifest.csv`, `experiment_source/`, `training.log`: hashes, row provenance, code and logs.
- `previous_local_submission/`: backup of the three root submission files from before this round.
- `verification.json`, `official_evaluator/`: checks and official evaluator output.

The root files remained byte-identical during this round. The first four-fit run is separately preserved in `runs/linear_balanced_20261204/`.

## Verification

All fits passed scikit-learn/PyTorch score-equivalence checks and strict state-dictionary loading. Accuracy, log loss and confusion matrices were recomputed from each candidate's validation/test predictions, with row order and labels checked.

Four official evaluator runs checked validation/test for the best original-data and augmented models; all agreed with the table. Original data, extra data and root submission hashes were unchanged. No GitHub or Hugging Face upload occurred during this experiment; publication happened later.

## Reproduction

Run from the repository root in the project environment:

```bash
OMP_NUM_THREADS=1 python -m pipeline.retrain_balanced \
  --out runs/linear_balanced_reproduce

OMP_NUM_THREADS=1 python -m pipeline.retrain_balanced \
  --out runs/linear_balanced_regularized_reproduce \
  --reference-run runs/linear_balanced_reproduce \
  --extra-C 0.1 0.3 1 3 10 30 --extra-shape-scales 0.125 0.25
```

Output directories must not exist. The script checks fixed-data hashes and creates separate model outputs without modifying root submission files or original splits.
