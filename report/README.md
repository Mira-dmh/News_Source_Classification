# Final report, updated December 4, 2026

`main.tex` is the updated English final report. `main.pdf` is the five-page compiled version, including references. Build with `latexmk -pdf main.tex`, or upload `main.tex`, `references.bib`, and the entire `figures/` folder to Overleaf and select `main.tex`.

The original November report from `origin/linear-model` is preserved byte for byte in `history/original_20261115/`. `before_update.json` records that source commit and the protected model/data hashes before this report update.

## What changed

- Filled the authors as Muhan Ding, Chenran Xu, and Muwen Liu, with all three participating in model training and tuning and equal one-third overall effort and responsibility, as supplied by the team. Filled ABC / Group 197403.
- Replaced obsolete NBC-collection placeholders with completed collection, cleaning, sampling and training results.
- Kept the final model as the format-matched linear classifier, `C=100`, shape scale `0.25`, NB disabled, exact-title lookup disabled, and lookup-miss bias absent.
- Separated the current observed online 86.5625%, the historical observed online 96.9875%, and local overlap-containing lookup diagnostics. The historical artifact's exact identity remains unproven because that upload's hashes are unavailable.
- Explained the failed all-article augmentation, the recovery from format matching, and the character candidate's one-example validation gain without claiming it was the selected final submission.
- Disclosed reuse of the local validation/test sets and distinguished earlier cross-validation populations. Removed the old claim that test was inspected only once.
- Linked the complete dataset at https://huggingface.co/datasets/Muwen54/news-source-classification-abc. The final-model splits are directly loadable; remaining raw, curated and experiment data are in the archive. The earlier Fox-only repository remains unchanged.

## Evidence and reproducibility

`build_evidence.py` reads saved results to generate the line chart and `evidence_manifest.json`. Run it from the project environment with Matplotlib installed. The report update does not retrain or overwrite any model or split.

The evidence manifest records source hashes, graph values, online receipts and protected files. The following additional files support the text:

- `data/curated/formats_20261204/summary.json`: collection, exclusions and quotas.
- `runs/linear_tuning_20261204/` and `runs/linear_tuning_round2_20261204/`: C/shape/NB tuning on 4,073 development rows.
- `runs/linear_adaptation_20261204/diagnosis.json` and `input_format_distribution.csv`: format-shift diagnosis.
- `runs/linear_formats_20261204/format_breakdown.csv`: errors by format.
- `runs/leaderboard_gap_20261204/audit_combined/`: historical artifact identity, raw-pool coverage and mechanism ablations.
- `runs/leaderboard_gap_20261204/improvement/`: character candidate protocol, validation selection and finalist test results.
- [Archived course-policy review](../docs/archive/course_lookup_policy.md): project-document and staff-discussion review; the report does not claim title lookup was explicitly banned.
- `huggingface_dataset_publication.json`: complete-dataset publication and file verification receipt.

The baseline and neural rows are historical saved results. The old-classifier audit is a fresh fixed-training refit with old hyperparameters, not the old all-4,800-row final checkpoint. Do not substitute the historical `linear` row for the audit's refit result or interpret local retrieval ablations as new online scores.

This report, EDA and presentation update is included on `main`. No new leaderboard submission or model training is part of this update.


## EDA and Section 1.5 update

Training-only EDA adds normalized headline-length distributions and outlet-specific format shares, computed directly by `python -m analysis.build_eda`. The report remains five pages including references. It states the research questions, methods, findings and limitations, and lists each member's responsibilities with equal overall contribution.

`analysis/eda_20261204/summary.json` and CSVs contain exact counts, the definition of model-input length, overlap checks and source hashes. Source balance and cleaning-exclusion figures are also available there. The 6,714-row training set has 6,626 unique model inputs; 88 repeats are inherited from original training. This distinction does not change any existing split or model.

`python report/build_evidence.py` regenerates the original experiment chart; `python -m analysis.build_eda` regenerates EDA. Copy `analysis/eda_20261204/figures/eda_overview.pdf` into `report/figures/` before compiling after an EDA rebuild.
