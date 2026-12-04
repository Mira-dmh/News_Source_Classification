# News Source Classification — format-matched linear model

**Current local model:** `C=100`, `shape_scale=0.25`, NB and exact-match memory disabled. Trained on the original 3,357 training links plus 3,357 unique extra links sampled to match the original training distribution, for **6,714 total**. Validation/test data are excluded from fitting. **Published on the separate `linear-format-matched-best-20261204` branch. Subsequently submitted to Hugging Face as ABC on December 4: 86.5625%, below the historical best 96.9875%. Existing versions are preserved.**

**Selected version remains the model with headline lookup disabled.** The [leaderboard-gap audit and follow-up experiments](EXPERIMENTS_LEADERBOARD_GAP.md) explain the removed lookup and absence bias. Refit on the fixed training split, the old classifier scores 83.22% on unseen test headlines, versus 87.21% for the current classifier; adding the old overlapping public-crawl lookup and bias reproduces 96.42%. The four-candidate character-feature experiment did not establish a stable accuracy gain and does not replace the root model. The [course-policy review](COURSE_LOOKUP_POLICY_REVIEW.md) found no explicit approval or prohibition of exact-headline lookup.

These follow-up results, analysis, reproducible scripts, prediction records, and experimental candidate bundle are included on this branch. No new Hugging Face submission accompanies this update. See the [follow-up results index](runs/leaderboard_gap_20261204/README.md) and [publication verification](runs/followup_publication_20261204/verification.json). Reports and run JSON preserve their historical analysis-time status (including "not pushed" flags); this later synchronization is recorded separately in [publication.json](runs/followup_publication_20261204/publication.json).

| Fixed-split comparison | Training rows | Validation (716) | Test (727) |
|---|---:|---:|---:|
| Previous local best: class-balanced article-heavy extras | 13,427 | 85.47% (612/716) | 85.14% (619/727) |
| **Selected: 1× extra data matching source/content/program proportions** | **6,714** | **86.45% (619/716)** | **87.21% (634/727)** |

The selected model gains 7 validation and 15 test predictions. Validation log loss improves from 0.4807 to 0.3562; test log loss improves from 0.4859 to 0.3583. It was selected on validation accuracy before test scoring. The course evaluator reproduced both accuracy figures. These are the same reused holdouts from earlier experiments, not fresh independent tests.

## Collection, sampling and experiments

New collection covers NBC video/program links and slideshows, plus Fox live-news pages discovered through public pages and the Internet Archive public CDX index. Joint cleaning retained **14,247 newly collected NBC video links, 611 NBC gallery links, and 577 Fox live links**. These counts describe the available pool, not how many were all used for training. Historical archive HTTP 200 records are discovery evidence; 16 Fox and 14 NBC page spot checks passed current title/canonical-source checks.

Sampling exactly matches **10 source/content/program groups defined from the original train split only**, including NBC Select separately. Nightly News full episodes are grouped with other Nightly News videos because dates disappear under the official input reduction and strict deduplication leaves only 9 new full-episode inputs. No duplicate rows are manufactured to meet quotas. The model still sees reduced headline tokens only; URL source/section/program paths are used for sampling, never inference features.

| New candidate | Extra rows | C | Shape weight | Validation |
|---|---:|---:|---:|---:|
| **Selected: matched 1×** | **3,357** | **100** | **0.25** | **86.45%** |
| Matched 1× | 3,357 | 300 | 0.125 | 86.03% |
| Matched 3× | 10,071 | 100 | 0.25 | 85.34% |
| Matched 3× | 10,071 | 300 | 0.125 | 85.89% |

Only the previous best and validation-selected new candidate were evaluated on test. The larger sample did not win. Improvements are not uniform: NBC program videos improved, while NBC ordinary articles lost some accuracy; Fox live-news remains weak.

See the [Chinese experiment report](EXPERIMENTS_FORMATS.md), [curation and quotas](data/curated/formats_20261204/README.md), [complete comparison](runs/linear_formats_20261204/comparison.csv), and [format breakdown](runs/linear_formats_20261204/format_breakdown.csv).

## Current files and preserved versions

The root `model.py`, `preprocess.py`, and `model.pt` are the selected checkpoint. Inference uses PyTorch and the standard library. The identical bundle and hashes are in [submission](runs/linear_formats_20261204/submission/manifest.json). These exact weights produced the table above; no refit on validation/test was performed.

Previous root files are preserved in `runs/linear_formats_20261204/previous_submission/`; the prior best also remains in `runs/linear_adaptation_20261204/experiment/submission/`. Earlier candidates and the original memory-enabled model remain in their original directories. Memory-free local scores are not directly comparable to the old memory-enabled leaderboard score.

Exact training rows: [train_used.csv](runs/linear_formats_20261204/training_data/train_used.csv). Extra rows with provenance: [extra_used.csv](runs/linear_formats_20261204/training_data/extra_used.csv). All original split file hashes are unchanged.

## Reproduce locally

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-tuning.txt
OMP_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -v
# Uses saved cleaned samples and the immutable previous best bundle.
OMP_NUM_THREADS=1 .venv/bin/python -m pipeline.train_formats --out runs/linear_formats_reproduce
```

The driver refuses to overwrite a run and never automatically replaces root submission files or writes to a remote service. It snapshots source code, reproduces all 716 incumbent validation scores, strictly restores every new checkpoint, freezes selection, then scores two finalists on test. [Protocol](runs/linear_formats_20261204/protocol.json), [selection](runs/linear_formats_20261204/selection.json), [verification](runs/linear_formats_20261204/verification.json), [17 passing tests](runs/linear_formats_20261204/tests.txt), and [local promotion record](runs/linear_formats_20261204/promotion.json) are included.

Earlier reports: [adaptation and data-volume diagnosis](EXPERIMENTS_ADAPTATION.md), [full balanced-data training](EXPERIMENTS_BALANCED_DATA.md), [round 2 tuning](EXPERIMENTS_ROUND2.md), [round 1 tuning](EXPERIMENTS.md).

## Publication and checkpoint retention

This branch publishes the selected model, data/audit records, training code, experiment metrics and predictions, and prior selected-model backups. Intermediate candidate weights remain local and can be regenerated with the recorded scripts. Selected submission bundles and previous-submission backups are included. Original split files are unchanged.

The `publication`, `github_synced` and local-path fields inside frozen experiment records describe the state at training time. The subsequent GitHub publication is recorded separately in [publication.json](runs/linear_formats_20261204/publication.json); no training metrics or checkpoint hashes were rewritten for publication.
