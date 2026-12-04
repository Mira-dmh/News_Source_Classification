# Exploratory data analysis

The project asks why outlet-balanced extra data can hurt source classification, and which observable headline/format differences motivate the final model. This EDA documents the saved data; it does not retrain a model or select a new candidate.

Run `python -m analysis.build_eda` from the repository root after installing `requirements-analysis.txt`. Outputs are in `analysis/eda_20261204/`. All plots are available as PNG and PDF, with exact tables and SHA-256 source hashes in `summary.json`.

| Question | Analysis and output | Finding |
|---|---|---|
| Are the two classes balanced? | `partition_summary.csv`, `figures/source_balance.*` | Original and final training are 49.27% Fox; the full cleaned candidate pool is only 41.92% Fox. |
| Do headline shapes differ? | `headline_statistics.csv`, `figures/headline_lengths.*` | Original-training median lengths are 75 characters for Fox and 51 for NBC; average word counts are 10.71 and 7.56. Distributions overlap. |
| Why can more articles hurt? | `format_mix.csv`, `strata_counts.csv`, `figures/format_mix.*` | Adding 84,402 balanced article examples reduces NBC video's within-outlet share from 34.12% to 1.32%. Final sampling restores all ten original strata exactly. |
| What did cleaning remove? | `cleaning_audit.csv`, `figures/cleaning_exclusions.*` | 8,148 exclusions from 110,197 raw rows, including 4,912 overlapping supplied-data components, 1,241 duplicate inputs and 27 conflicting-label rows. |

## Definitions and boundaries

- Length is the **unclipped** character count of final-model tokens joined with hyphens, after the official URL reduction and actual preprocessing/tokenization. It is not the full URL length, page headline length or the model's capped length-bin index.
- The length comparison uses only the 3,357 original training rows. Format comparisons use original training, the recorded 87,759-row article-heavy training set, and the exact final 6,714-row training set. Every percentage in a format bar uses that outlet's rows as denominator.
- Source and content/program categories are determined from full-URL metadata for descriptive analysis and sampling. They are not inference features.
- Validation and test enter only size/label-count documentation and set-overlap checks. No validation/test length distribution, word selection or model fitting is performed by this script.
- The original train/validation/test splits contain 88/16/26 repeated-input rows within their respective splits. Their normalized-input sets have zero pairwise overlap. The final training set inherits the 88 training repeats and therefore contains **6,626 unique inputs in 6,714 rows**. Added candidates are unique and have zero overlap with all supplied splits.
- Reused holdouts remain reused. Format shift is supported by descriptive comparisons and saved experiments, but sample size, vocabulary and fitted statistics also changed; the effect of format alone is not causally identified.
- These are dataset-specific observations, not universal rules about Fox or NBC.

The script asserts dataset counts, metadata-label agreement, the exact ten-stratum match, clean-pool uniqueness and split separation. It recomputes cleaning reasons from the row-level audit and verifies that model and split hashes are unchanged after execution.
