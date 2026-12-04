# Why extra data hurt, and how sampling helped (December 4, 2026)

> Historical experiment. Subsequent video/program/live collection and format-matched sampling are documented in [the next experiment](format_matched_data.md). Commands and inline paths below are relative to the repository root; abbreviated `experiment/` paths are under `runs/linear_adaptation_20261204/`.

The evidence primarily points to **article-heavy augmentation changing the training distribution**. This round selected 10,070 cleaned, balanced extra rows and combined them with 3,357 original training rows. The linear model used C=100 and shape_scale=0.25, reaching **85.47% validation** and **85.14% test accuracy**.

Validation/test remained 716/727 rows with unchanged hashes. Selection was based on validation before this round's test scoring. The selected model replaced the local root files at that stage, with backups retained. Publication occurred later; this experiment itself made no GitHub or Hugging Face upload.

## 1. Losses concentrated in underrepresented formats

The preceding collection mainly read article and Select sitemaps. It covered many articles but did not match the videos, programs and Fox live coverage in the supplied data. Having 42,201 extras per outlet balanced source labels, not content formats within each outlet. This was a limitation of the collection scope.

| Feature | Original train | Balanced extras | Combined train | Fixed validation |
|---|---:|---:|---:|---:|
| NBC video share within NBC | 581/1,703 = 34.12% | 0/42,201 | 581/43,904 = 1.32% | 118/356 = 33.15% |
| Fox live-news share within Fox | 81/1,654 = 4.90% | 0/42,201 | 81/43,855 = 0.18% | 24/360 = 6.67% |

Original train represented only about 3.8% of all 87,759 rows. Equal per-row weighting therefore let articles dominate. NBC slideshows were another gap: original train had 149 and validation had 28, but the extras had none.

Validation errors reflected these gaps when comparing the original-data winner with the preceding full-augmentation winner:

| Validation subgroup | Examples | Original-data model correct | Full-augmentation model correct |
|---|---:|---:|---:|
| Fox live-news | 24 | 16 | 5 |
| NBC Nightly News | 47 | 43 | 27 |
| NBC NOW | 45 | 42 | 28 |
| NBC Meet the Press | 18 | 15 | 5 |
| Total | 134 | 116 | 65 |

These four groups lost 51 correct predictions; the other 582 validation examples gained 32, giving a net loss of 19. Added data helped some inputs while hurting important original-data formats.

This is evidence consistent with distribution mismatch, not causal proof that one factor explains the entire decline. Passing source-label checks does not establish distribution compatibility.

## 2. Feature statistics also changed

Training recomputes IDF and the vocabulary used to recognize whether the last word is complete. Full augmentation changed the last-word flag on 105 of 716 validation inputs.

A validation-only diagnostic retained the original coefficients and replaced these statistics separately:

| Diagnostic, without refitting coefficients | Validation accuracy |
|---|---:|
| Original model | 84.36% |
| Replace only the complete-word vocabulary | 84.50% |
| Replace only IDF | 83.52% |
| Replace both | 84.08% |

Replacing the vocabulary alone did not hurt accuracy, so vocabulary expansion was not established as the main cause. These diagnostic hybrids were neither selection candidates nor submissions. Stronger regularization in the preceding round also failed to make full augmentation beat the original-data control, motivating experiments on data quantity and weight.

## 3. Sampling and weighting experiments

This round fitted 16 configurations:

- One original-data control with C=300 and shape_scale=0.125; all 716 validation scores exactly reproduced the previous fit.
- Six subsampling configurations: 1,678 / 3,356 / 10,070 extra rows, balanced by outlet, each with either C=100 and shape_scale=0.25 or C=300 and shape_scale=0.125.
- Six full-data weighting configurations: total extra-data loss weight at 0.25 / 1 / 3 times the original-data weight, with the same two parameter pairs. IDF was weighted and the complete-word vocabulary was fixed to original train.
- Three controls at C=300, shape_scale=0.125 and extra/original weight ratio 1: change loss weights only; weight both loss and IDF while using the full vocabulary; or freeze both IDF and vocabulary to original train.

Weights were normalized to a total of 3,357, avoiding an unintended change in the loss-to-L2-regularization scale. For extra/original weight ratio r, each original row received `1/(1+r)` and each extra row `r*3357/(84402*(1+r))`.

Subsampling used seed 42 and separate outlet shuffles. The three sample sizes were nested. Sampling used only source and seed, not validation/test words or errors.

![Validation accuracy by extra-data quantity](../../runs/linear_adaptation_20261204/data_amount_validation.png)

Full-data endpoints come from the previous round with the same settings and splits; intermediate quantities come from this round. The horizontal axis shows categories, so visual spacing does not represent numerical distance.

| Configuration | Original + extra rows | Validation accuracy | Test accuracy |
|---|---:|---:|---:|
| Previous C=100 control | 3,357 + 0 | 84.22% (603/716) | 83.91% (610/727) |
| Best original-data C=300 control | 3,357 + 0 | 84.36% (604/716) | 84.46% (614/727) |
| Previous full-augmentation winner | 3,357 + 84,402 | 81.70% (585/716) | 83.08% (604/727) |
| **Selected: subsample + C=100** | **3,357 + 10,070** | **85.47% (612/716)** | **85.14% (619/727)** |
| Full data, weighted loss/IDF, original vocabulary, r=0.25, C=300 | 3,357 + 84,402 | 84.08% | 85.01% |
| Full data, weighted loss/IDF, full vocabulary, r=1, C=300 | 3,357 + 84,402 | 82.96% | 85.28% |

The final row had higher test accuracy but lower validation accuracy and was not promoted. Selection used validation accuracy, then validation log loss, then preference for the original-data control. Complete validation metrics are in `experiment/comparison.csv`.

Test was scored only for the overall winner, control and approach-specific winners selected beforehand on validation: six distinct models. Other candidates were not tested. Both holdouts had been used previously; no fresh independent test or statistically significant gain was established.

## 4. Selected model and remaining limitations

The selected fit used 13,427 rows: 3,357 originals and 5,035 extras per outlet. C=100 and shape_scale=0.25; NB and exact-match memory remained disabled. Architecture and inference dependencies were unchanged. Original rows rose from about 3.8% of full augmentation to about 25% of this training set.

Against the best original-data control, the selected model gained eight validation predictions (+1.12 percentage points) and five test predictions (+0.69 points). Validation log loss nevertheless rose from 0.41170 to 0.48065, and test log loss from 0.40882 to 0.48588.

The four affected validation groups recovered from 65/134 to 100/134 correct, still below the original model's 116/134. Improvements elsewhere raised overall accuracy; the format mismatch was reduced, not fully solved.

The next targeted step was to collect missing videos, programs and live coverage and sample by **original-training** source/format proportions. This round did not collect those formats or further expand the parameter search. That later work is recorded separately.

## 5. Artifacts, checks and reproduction

At this stage, the root submission and `experiment/submission/` held the selected 13,427-row fit. Validation/test were not added back for refitting.

- `runs/linear_adaptation_20261204/diagnosis.json` and `input_format_distribution.csv`: diagnostics and format distributions.
- `experiment/submission/`: selected model, configuration and hashes.
- `experiment/previous_submission/`: previous root model, preprocessing and weights.
- `experiment/training_data/train_used.csv`: 13,427 actual training URLs and sources.
- `experiment/training_data/extra_used.csv`: 10,070 selected extras and collection metadata.
- `experiment/extra_sample_manifest.csv`: sample-membership flags for all three quantities.
- `experiment/candidates/`: candidate outputs and validation predictions, plus test predictions where evaluated. Intermediate weights may require regeneration when omitted from Git.
- `experiment/protocol.json`, `selection.json`, `verification.json`, `promotion.json`: grid, selection, checks and local promotion.
- `experiment/experiment_source/` and `training.log`: execution-time code and logs.

Three new checks passed: parameter-by-parameter equivalence with default training, integer-weight equivalence to repeated rows, and rejection of invalid weights. The real original-data control reproduced every validation score. All candidates passed scikit-learn/PyTorch score equivalence and strict export loading; the official evaluator confirmed the selected model's validation/test results.

Original splits and extra-data hashes were unchanged. Final training data had no overlap with validation/test under canonical URL, NBC ID or model-input keys. Inference still required only PyTorch and the standard library.

Run from the repository root with a new output directory:

```bash
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p 'test_weighted_linear.py' -v
OMP_NUM_THREADS=1 python -m pipeline.adapt_linear --out runs/linear_adaptation_reproduce
```
