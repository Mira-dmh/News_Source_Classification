# Explaining 86.56% versus 96.99%: version audit and ablations

This December 4, 2026 investigation ran locally without another leaderboard submission. The original validation/test files and three root model files were unchanged. Its findings were published later and merged into `main`. Commands and inline artifact paths are relative to the repository root.

## Main finding

The main mechanism difference is that **exact-title lookup and its miss bias were disabled in the new model**. The saved old pipeline benefits strongly from overlap between collected titles and evaluation inputs; its approximately 97% score should not be interpreted as a standalone classifier's accuracy on unfamiliar titles. On the same fixed training split, a refitted old classifier gets **83.22% test accuracy**, versus **87.21%** for the current classifier. Restoring the old lookup/bias mechanism gives the old classifier **96.42% locally**.

The earlier submission decision did not sufficiently distinguish the best local no-lookup classifier from the historical leaderboard winner. The new submission changed the prediction mechanism; it was not an upgrade that retained all behavior of the old pipeline. The exact identity of the historical uploaded files remains uncertain, as detailed below.

## Online records and artifact identity

| Online submission | Time (UTC) | Evaluator dataset label | Accuracy |
|---|---|---|---:|
| Historical team best, ABC | 2026-11-15 21:58:45 | url_val16k | 96.9875% |
| Current submission, ABC | 2026-12-04 19:40:28 | url_val16k | 86.5625% |

The gap is **10.425 percentage points**. Both records were checked in official Submission Status. The current uploaded files match `runs/linear_formats_20261204/submission/` by hash. There was no evidence of uploading the wrong files or changing preprocessing.

The saved old files in `original_submission/` exactly match Git commit `c56e1f6` (November 15, 2026, 21:48:19 UTC), about ten minutes before the historical online evaluation. **Hashes of the files actually uploaded on November 15 are unavailable, so this backup cannot be proven byte-identical to that upload.** The ablations and contemporary report support the lookup explanation, but aggregate scores cannot attribute the online gap example by example.

| Property | Saved old version | Current upload |
|---|---|---|
| Classifier | Word 1-3 gram TF-IDF + shape features + logistic regression | Same basic architecture |
| C / shape scale | 30 / 1 | 100 / 0.25 |
| Classifier training rows | All 4,800 supplied rows | Fixed 3,357-row train + 3,357 matched extras |
| Exact-title memory | 46,924 populated keys; capacity 262,144 | Disabled |
| Lookup-miss bias | +2.428743 to NBC log-odds | Absent |
| Preprocessing | Byte-identical to current file | Byte-identical to old file |

The old memory contains 44,609 Fox keys, 2,314 NBC keys and one conflicting key. An unambiguous match overrides the classifier. A miss uses the classifier plus bias. The bias reflects the old Fox crawl covering about 91% of supplied Fox training titles and almost no NBC titles: under that collection process, absence from the crawl favors NBC.

The old final fit used all 4,800 supplied rows, including the later local holdouts. This does not establish access to hidden online test labels, but it means **that final export cannot evaluate generalization on those local subsets**. Its memory hits all 716 validation and 727 test inputs. The comparison below therefore refits the old classifier instead of using that all-data final model's local scores.

## Controlled comparison on fixed splits

The old classifier was refitted on 3,357 original training rows with C=30, shape_scale=1 and NB=0. The current classifier uses the actual submitted weights. Inputs pass through official URL reduction and actual preprocessing; domain, section and labels are not prediction inputs.

| Model or diagnostic condition | Validation (716) | Test (727) | Interpretation |
|---|---:|---:|---|
| Old classifier, no lookup or bias | 84.50% (605) | 83.22% (605) | Feature-based classification on reused holdouts |
| Old classifier + old public-crawl lookup | 92.74% (664) | 92.16% (670) | Includes crawl overlap |
| Old classifier + lookup + miss bias | 95.67% (685) | 96.42% (701) | Includes overlap and coverage assumptions |
| Current classifier, no lookup or bias | 86.45% (619) | 87.21% (634) | Feature-based classification on reused holdouts |
| Current classifier + same public-crawl lookup | 93.30% (668) | 93.95% (683) | Includes crawl overlap |
| Current classifier + same lookup + same bias | 95.67% (685) | 96.56% (702) | Includes overlap and coverage assumptions |
| Current classifier + old bias only | 77.93% (558) | 80.88% (588) | Diagnostic of a mismatched combination |

Parentheses show correct predictions. Lookup uses the original public Fox sitemap pool plus fixed training titles; **validation/test file labels were not inserted**. However, that public pool contains 325 validation and 331 test titles whose source is already known through collection. Lookup-assisted scores are therefore overlap diagnostics, not strict unfamiliar-title evaluations. One NBC validation title matches a Fox pool title and is misclassified, illustrating cross-outlet ambiguity even with identical text.

The new combination was diagnostic only and was not exported as the final submission. It gains one test prediction over the old combination and ties on validation, which cannot guarantee an online improvement over 96.99%.

The current model's 86.45% validation and 87.21% test scores are close to its 86.56% online score. This supports the mechanism-based explanation; evidence does not identify data augmentation, wrong uploads or reversed labels as the principal cause of the roughly ten-point online gap.

## Follow-up experiment: character features

The same 6,714 training rows were used to add within-word character 3-5 gram TF-IDF, motivated by truncation, morphology and rare words. A separate character block supplements word and shape features. The protocol specified C={30,100} x character scale={0.25,0.5}, four configurations, before results were computed. NB and lookup remained disabled.

| Candidate | Validation accuracy | Validation log loss |
|---|---:|---:|
| Current model | 86.45% | 0.35617 |
| Characters, C=30, scale=0.25 | **86.59%** | **0.33467** |
| Characters, C=30, scale=0.5 | 85.61% | 0.34343 |
| Characters, C=100, scale=0.25 | 86.31% | 0.36058 |
| Characters, C=100, scale=0.5 | 85.34% | 0.39114 |

Validation accuracy, then log loss, selected the first character configuration. After freezing `selection.json`, only that candidate and the incumbent were tested:

| Comparison | Current model | Character candidate |
|---|---:|---:|
| Correct validation predictions | 619/716 | 620/716 |
| Correct test predictions | 634/727 | 629/727 |
| Test accuracy | 87.21% | 86.52% |
| Test log loss | 0.35832 | 0.32676 |

The candidate improved log loss without a stable accuracy gain. It remains the **validation-selected experimental candidate**, not a demonstrated upgrade. The protocol specified from the outset that root files would not be overwritten; the submitted model was retained rather than selecting new hyperparameters from test results. Candidate validation predictions, finalist test predictions and code snapshots are saved.

## Implications and possible next steps

1. Keep the historical online best separate from the current no-lookup result. Neither the current model nor the character candidate should be called the team's leaderboard best.
2. If course staff explicitly permit public-title retrieval, it could be studied with the new classifier, falling back on conflicts. Coverage must be rechecked; the old +2.43 bias must not be carried over automatically. The original report itself noted that lookup permission needed clarification. The [policy review](../archive/course_lookup_policy.md) found neither explicit approval nor a specific prohibition; these experiments remained offline diagnostics.
3. For generalization, prioritize concrete weaknesses. Fox live short titles have only 4/17 correct test predictions. Select short-title features or moderate weights using grouped folds within training, rather than tuning special rules on those 17 known test cases. Monitor the tradeoff between NBC articles and programs, then evaluate a fresh time period instead of repeatedly selecting against the same test set.

No evidence guarantees that more data or a restored bias will beat 96.99%. The local 96.56% diagnostic is not a new online result.

## Reproduction and evidence

- `pipeline/audit_leaderboard_gap.py`: hashes, old-memory coverage and eight declared mechanism conditions. The table above shows the seven core conditions.
- `runs/leaderboard_gap_20261204/audit_combined/`: protocol, artifact audit, coverage, complete results and code snapshots.
- `pipeline/char_linear.py`, `pipeline/improve_after_leaderboard.py`: character implementation and fixed four-candidate experiment.
- `runs/leaderboard_gap_20261204/improvement/`: frozen protocol, selection, results, candidate files, incumbent backup and source snapshots. Its `submission/` is an **experimental candidate with no online evaluation**, not the root final model.
- `runs/leaderboard_gap_20261204/huggingface_receipt.json`: current online result and uploaded-file hashes.
- `runs/leaderboard_gap_20261204/verification.json`: unchanged data/root weights, implementation parity and official evaluator checks.

Run in the project environment with new output directories:

```sh
python -m pipeline.audit_leaderboard_gap --out runs/leaderboard_gap_reproduction/audit
python -m pipeline.improve_after_leaderboard --out runs/leaderboard_gap_reproduction/improvement
```

Original split SHA-256 values:

- Train: `c42dc818e7431822b3f0f857025a92fbfd35ddc979090102dc74b1831f0e4800`
- Validation: `142f7ac4ed7aa06a8bc0a2509667899bdb78651922564aa85472744da4baaf4c`
- Test: `05c2833d519fe4e98b5b3656f33d5f6e650d197c0e4766f59d6878dcc90c2776`

Selected model SHA-256: `5fba890bb8decbcb4debe7518827f325bc39c9e791759c16dc98cb96033c3c5a`.
