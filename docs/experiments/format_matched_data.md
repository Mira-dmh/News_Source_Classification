# Format-matched collection, sampling and training (December 4, 2026)

> This experiment was initially local, then published on `linear-format-matched-best-20261204`, and later merged into `main`. See the [publication record](../../runs/linear_formats_20261204/publication.json). Frozen run JSON describes its historical execution-time state. A subsequent official submission scored 86.5625%, documented in the [leaderboard analysis](leaderboard_gap.md). Commands and inline paths are relative to the repository root.

The selected model combines **3,357 original training rows and 3,357 format-matched extras**, with `C=100`, shape_scale `0.25`, NB disabled and exact-match memory disabled. It scores **86.45% validation** and **87.21% local test accuracy**. Previous versions are preserved.

## Collection and cleaning

Earlier extras were mainly ordinary articles and lacked the original data's videos, programs, slideshows and Fox live coverage. This round collected real public links without modifying or constructing headline URLs:

| New source | Raw records | Retained after joint cleaning |
|---|---:|---:|
| NBC 2025 video sitemaps, including NOW, Nightly News, Meet the Press and Dateline | 15,471 | 14,247 |
| NBC 2017-2022 slideshow sitemaps | 844 | 611 |
| Fox live links from public pages and Internet Archive CDX | 110 + 3,026 | 577 |

Fox's liveblogs sitemap was empty. Starting from its homepage and **original-training** live links, the collector attempted 112 public pages and discovered 110 links. CDX then returned 3,026 historical HTTP-200 records captured in 2023-2025, below the requested 10,000 limit. Duplicate URLs, JSON feeds and previews were filtered. Capture time is not publication time, and historical HTTP 200 does not establish current availability. Validation/test links were not collection seeds.

Joint cleaning processed 110,197 old and new raw rows and retained 102,049 candidate links. New source files contributed 15,435 retained rows while retained old-source rows decreased by four, giving a net pool increase of 15,431. **The candidate pool is not the training set**: only 3,357 extras entered the selected fit.

Labels came from exact official Fox/NBC domains and were checked against existing source, label and label_id fields. Deduplication combined canonical URLs, NBC article/video/slideshow IDs and actual model inputs. Whole duplicate components overlapping any of the 4,800 supplied rows were excluded, as were cross-source identical-input conflicts. Fox feeds, previews and AMP records were excluded. Extra-input duplicates and supplied-data overlaps were zero. Three previously reviewed manual exclusions remained in force.

All **30/30** sampled page checks passed: 16 Fox live pages and 14 NBC video/program/slideshow/live pages had titles and matching canonical source/content identity. This was sampling, not full-corpus page verification. See the [data documentation](../../data/curated/formats_20261204/README.md) for provenance and row-level audit records.

## Matching the original training distribution

Quotas used only the fixed **3,357 original training examples**, grouped by source, format, major program and NBC Select. Seed 42 sampled without replacement; the 1x sample is a subset of the 3x sample.

| Sampling group | Original train | Selected extras (1x) | Larger experiment (3x) |
|---|---:|---:|---:|
| Fox ordinary articles | 1,573 | 1,573 | 4,719 |
| Fox live coverage | 81 | 81 | 243 |
| NBC other articles | 663 | 663 | 1,989 |
| NBC Select | 297 | 297 | 891 |
| NBC live coverage | 13 | 13 | 39 |
| NBC slideshows | 149 | 149 | 447 |
| NBC Dateline videos | 15 | 15 | 45 |
| NBC Meet the Press videos | 114 | 114 | 342 |
| NBC Nightly News videos, including full episodes | 207 | 207 | 621 |
| NBC NOW videos | 245 | 245 | 735 |
| **Total** | **3,357** | **3,357** | **10,071** |

Selected extras contain 1,654 Fox and 1,703 NBC rows, matching original train rather than enforcing a new 50:50 ratio.

Official preprocessing removes dates from Nightly News full-episode links, making many dates identical model inputs. Strict deduplication and supplied-data exclusion left only nine new full-episode inputs, too few for a separate quota. Full episodes were therefore pooled with other Nightly News videos before training; duplicates were not manufactured and leakage checks were not relaxed. A few galleries outside `/slideshow/` remain classified as other articles, consistently in original and extra data.

The model sees only the officially reduced headline text. **Domains, sections and program paths are sampling metadata, not prediction features.**

## Comparison on unchanged validation/test files

Four candidates were declared in advance. Selection ranked validation accuracy, then validation log loss, and froze `selection.json` before testing the prior winner and the selected new candidate. Test scores did not determine selection.

| Configuration | Training rows | C / shape scale | Correct validation / 716 | Validation accuracy | Validation log loss | Test accuracy |
|---|---:|---|---:|---:|---:|---:|
| Previous local best: original + 10,070 article-heavy extras | 13,427 | 100 / 0.25 | 612 | 85.47% | 0.4807 | 85.14% (619/727) |
| **Format-matched 1x** | **6,714** | **100 / 0.25** | **619** | **86.45%** | **0.3562** | **87.21% (634/727)** |
| Format-matched 1x | 6,714 | 300 / 0.125 | 616 | 86.03% | 0.4018 | Not evaluated |
| Format-matched 3x | 13,428 | 100 / 0.25 | 611 | 85.34% | 0.3457 | Not evaluated |
| Format-matched 3x | 13,428 | 300 / 0.125 | 615 | 85.89% | 0.4156 | Not evaluated |

The winner gained **0.98 validation percentage points** (seven examples) and **2.06 test points** (15 examples). Test log loss fell from 0.4859 to 0.3583. Paired changes were 38 corrections and 31 regressions on validation, and 43 corrections and 28 regressions on test.

More matched data did not necessarily help. The 3x, C=100 candidate had the lowest validation log loss but eight fewer correct predictions than the winner, so it lost under the predefined accuracy-first rule. This round changed both composition and quantity; it cannot attribute every improvement to one factor. The 3x, C=100 fit, with a training size close to the prior incumbent, did not improve validation accuracy over that incumbent.

## Improvements and remaining errors

On test, the three main NBC programs (Meet the Press, Nightly News, NOW) improved from **99/121** to **109/121** correct; ordinary Fox articles improved from **278/341** to **289/341**. NBC other articles fell from **131/135** to **119/135**, so gains were not uniform.

Fox live coverage remained difficult: validation stayed at **9/24**, while test improved from **1/17** to **4/17**. Sample sizes are small, and inputs exclude source, section and digit-containing tokens. Restoring quotas did not automatically solve this format. See [the format breakdown](../../runs/linear_formats_20261204/format_breakdown.csv).

The unchanged holdouts had already been reused across earlier rounds; they are not new blind tests. These results supported retaining this candidate but did not guarantee leaderboard performance. This round did not continue inspecting test results for further tuning.

## Artifacts and verification

- Root `model.py`, `preprocess.py`, `model.pt` contain the selected model, without refitting on validation/test.
- [Submission manifest](../../runs/linear_formats_20261204/submission/manifest.json), [actual training rows](../../runs/linear_formats_20261204/training_data/train_used.csv), and [selected extras](../../runs/linear_formats_20261204/training_data/extra_used.csv).
- The prior root files are in `runs/linear_formats_20261204/previous_submission/`; the earlier submission directory also remains. Other historical experiments were not overwritten.
- The official evaluator reproduced validation 0.864525 and test 0.872077. Strict loading, prediction row order/labels, recomputed metrics, original-file hashes, source snapshots and backups all passed; 17 tests passed at this stage.
- [Protocol](../../runs/linear_formats_20261204/protocol.json), [complete comparison](../../runs/linear_formats_20261204/comparison.csv), [verification](../../runs/linear_formats_20261204/verification.json), and [local promotion](../../runs/linear_formats_20261204/promotion.json).
- Reproduction instructions are in the [project README](../../README.md). Publication and subsequent leaderboard submission are separate events, as noted above.
