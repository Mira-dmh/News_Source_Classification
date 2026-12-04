# Leaderboard audit and follow-up experiment index

**The selected model remains the root `model.py`, `preprocess.py`, and `model.pt`, with title lookup and lookup-miss bias disabled.** It matches `runs/linear_formats_20261204/submission/` exactly: 86.45% local validation, 87.21% local test, and 86.5625% observed online accuracy. Neither the diagnostics nor the character candidate in this directory replaces it.

| Topic | Artifact | Purpose |
|---|---|---|
| Leaderboard gap | [Analysis](../../docs/experiments/leaderboard_gap.md) | Distinguishes the old roughly 97% lookup-assisted pipeline from the current classifier |
| Course policy | [Archived review](../../docs/archive/course_lookup_policy.md) | No explicit lookup approval or specific ban found; cross-team collection overlap permission does not itself approve lookup |
| Actual online result | [huggingface_receipt.json](huggingface_receipt.json) | ABC's 86.5625% record and hashes of the uploaded files |
| Complete mechanism ablations | [audit_combined/ablation_results.csv](audit_combined/ablation_results.csv) | Eight predefined conditions; lookup results are explicitly overlap diagnostics |
| Character-feature experiment | [improvement/validation_results.json](improvement/validation_results.json) | Four new settings and incumbent; selection on validation before finalist testing |
| Character candidate test | [improvement/test_results.json](improvement/test_results.json) | Incumbent 634/727 versus candidate 629/727; no established stable accuracy improvement |
| Experiment-time checks | [verification.json](verification.json) | Root weights, split hashes, inference parity and official evaluation |
| Subsequent publication checks | [Publication verification](../followup_publication_20261204/verification.json) | Independent reproduction from the staged export and unchanged selected weights |

`improvement/submission/` follows the experiment script's naming convention: it is **that character experiment's validation-selected candidate**, not the team's chosen final model, and it has no online score. It is retained for inspection and reproduction. Parameters, code and predictions for all four candidates are preserved; intermediate candidate weights are omitted from Git, while the selected experimental candidate and previous official-model backup are included.

`audit/` retains the first six-condition diagnostic. `audit_combined/` adds two combination conditions for the complete audit. Both are preserved. Lookup diagnostics ran in memory without exporting a new lookup-enabled submission.

Frozen reports and JSON describe their execution-time status, including whether publication had occurred. Results were subsequently published on `linear-format-matched-best-20261204`, as recorded in [publication.json](../followup_publication_20261204/publication.json), and later merged into `main`. Neither synchronization resubmitted the leaderboard or changed the choice to disable lookup. English editorial versions and relocated document paths are indexed in [the documentation archive](../../docs/README.md).
