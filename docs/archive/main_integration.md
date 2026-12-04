# Final main integration — December 4, 2026

`main` combines the final submission, major development code and final delivery materials. The final root `model.py`, `preprocess.py` and `model.pt` remain byte-identical to the submitted no-lookup bundle. The checkpoint SHA-256 is `5fba890bb8decbcb4debe7518827f325bc39c9e791759c16dc98cb96033c3c5a`.

## Preserved branch work

- Existing main at `6a5cd24`, including its previous merges.
- Final model and follow-up experiments from `linear-format-matched-best-20261204` (`45ee274`).
- Alternative TF-IDF/NB classifier, NBC collection and extra-data diagnosis from `chenran-dev` (`b336729`, including the earlier `7bdc042`). Its historical holdout/CV settings are separate from the final fixed-split results.
- Final report source/PDF, training-only EDA, both broadsheet-styled HTML decks and the three-person script.

The old main is preserved as `main-before-final-eda-20261204`; experimental branches remain available.

## Resolved conflicts

1. `data/scraped/nbc_links.csv`: retain the exact 46,287-row file used by the final-model pipeline. The different Chenran collection is preserved byte for byte in `data/scraped/chenran_dev_20261204/nbc_links.csv`, with its source commit/hash. This prevents silently invalidating the final collection/training manifests.
2. `pipeline/linear.py`: preserve the tested shape-scaling and folded NB transforms used by the final model. Integrate the optional `sample_weight` argument needed by the merged diagnosis code. An added differential test compares it with the independently tested weighted trainer. The other branch's complete linear implementation is preserved as `experiments/extra_data/legacy_linear.py`; the final project's character experiment uses the separate `pipeline/char_linear.py` module.

`experiments/extra_data/diagnose.py` is historical exploratory code. Its supplied-pool CV/month-conditioned experiments and precomputed results must not be substituted for the later fixed-split protocol. Its transductive vocabulary fitting in the adversarial-validation helper is also a limitation; those exploratory AUC values are not used in the final report or new EDA. The default root scraped-data paths now refer to the final dataset snapshots; use the archived branch collection when studying the earlier collection separately.

## Final entry points

- Inference: root `model.py`, `preprocess.py`, `model.pt`.
- Final training: `python -m pipeline.train_formats` with a new output directory.
- Cleaning/sampling: `pipeline/curate_extra.py`, `pipeline/curate_formats.py`.
- EDA: `python -m analysis.build_eda`.
- Evaluation: `eval_project_b.py`, fixed `data/splits/`, saved prediction/selection manifests.
- Written report: `report/main.pdf`, `report/main.tex` and `report/figures/`.
- Presentation: `demo/video_demo/index.html`, `demo/video_demo/speaker_notes.txt`, `demo/fox-or-nbc-broadsheet.html`.

No model retraining or new Hugging Face leaderboard submission is part of this integration. The reported online accuracy remains 86.5625%; 96.9875% is the historical team best, and lookup-assisted local diagnostics remain separately identified.

## Late teammate update

A final remote check found `b336729` after the initial integration. Its additional scraped-data and memory experiments are merged into history and saved under `runs/linear_extra*`. Its three submission files are preserved byte-for-byte in `experiments/chenran_scraped_memory_20261204/`; conflicting root `model.py` and `model.pt` retain the selected no-lookup versions. The archived export includes all supplied rows and title memory; it is not a replacement submission or a fresh local evaluation. The imported no-memory run has 85.615% validation versus the selected model's 86.4525%. See the archive README for evaluation limits.

## Documentation organization

The root now contains only the project README as Markdown. Six experiment narratives are in `docs/experiments/`; this integration record and the course-policy review are in `docs/archive/`. The [documentation index](../README.md) provides navigation and explains the unchanged historical JSON/source receipts. All Markdown prose is in English. This editorial update does not change the selected model, evaluation results, datasets, report PDF or demo.
