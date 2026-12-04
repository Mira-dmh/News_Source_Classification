# Documentation index

Start with the [project README](../README.md) for the selected model, results, installation and deliverables. Detailed experiment reports are grouped below; historical decisions and integration details are kept separately. All Markdown documentation is in English.

## Experiments, in development order

| Stage | Report | Main result |
|---|---|---|
| 1 | [Initial C, shape-scale and NB tuning](experiments/linear_tuning_round1.md) | C=100, shape_scale=0.25, no NB; 84.36% development OOF accuracy |
| 2 | [Expanded tuning search](experiments/linear_tuning_round2.md) | C=300, shape_scale=0.125, no NB; 84.41% OOF, without a test-accuracy gain |
| 3 | [Full balanced-data augmentation](experiments/balanced_data.md) | Adding all 84,402 article extras lowered fixed-split accuracy |
| 4 | [Data-volume and weighting analysis](experiments/data_adaptation.md) | Sampling 10,070 extras recovered 85.47% validation / 85.14% test |
| 5 | [Missing formats and matched sampling](experiments/format_matched_data.md) | Selected 6,714-row fit: 86.45% validation / 87.21% test |
| 6 | [Leaderboard gap and character-feature follow-up](experiments/leaderboard_gap.md) | Separates online 86.56% / historical 96.99% from local lookup diagnostics; retains the no-lookup submission |

These stages do not all share an evaluation protocol. The first two use 4,073 development rows for grouped OOF selection; later augmentation uses the fixed 3,357-row training split plus extras. Each report explains its own populations and selection procedure. Local holdouts were reused throughout development.

## Methods and deliverables

- [EDA](../analysis/README.md): source balance, headline lengths, format proportions and cleaning exclusions.
- [Article-data curation](../data/curated/extra_20261204_final/README.md) and [media-inclusive curation](../data/curated/formats_20261204/README.md): sources, labels, deduplication, limitations and reproduction.
- [Final report](../report/README.md) and [course-requirement coverage](../report/requirements_coverage.md).
- [Interactive demo](../demo/video_demo/index.html), [three-person script](../demo/video_demo/speaker_notes.txt) and [extended deck](../demo/fox-or-nbc-broadsheet.html).
- [Follow-up run index](../runs/leaderboard_gap_20261204/README.md): diagnostic tables, predictions and the experimental character candidate.
- [Alternative TF-IDF/NB model](../experiments/tfidf_ngram_lr/README.md) and [preserved teammate memory-enabled model](../experiments/chenran_scraped_memory_20261204/README.md).

## Archive and historical records

- [Course-policy review](archive/course_lookup_policy.md): the recorded December 4 review found no explicit approval or specific prohibition of exact-title lookup. It is not a new policy check.
- [Main integration](archive/main_integration.md): branch provenance, conflict resolutions and preservation of the selected model.
- [Documentation migration manifest](archive/documentation_manifest.json): old/new paths, pre-edit commit, and old/new Markdown hashes for this English reorganization.

Frozen experiment JSON, source snapshots and publication receipts are unchanged. Their old document paths and hashes describe the original documents at the recorded commit, not these English editorial versions. Original wording remains available in Git history; the migration manifest links every prior Markdown path to its current location. Earlier statements about local-only work are identified as historical status in the English editions.

The helper `runs/followup_publication_20261204/verify_results.py` verifies the historical publication checkout, including its source and report hashes. Run that workflow from commit `45ee274` when reproducing the original publication event; it is not a verifier for the translated documents or later integrated source tree. Current model/integration evidence is in [the main integration verification](../runs/main_integration_20261204/verification.json).

This reorganization changes documentation only. Selected model files, dataset splits, saved metrics, code, report PDF and demo remain unchanged.
