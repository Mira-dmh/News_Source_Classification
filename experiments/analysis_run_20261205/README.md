# Analysis run (December 5, 2026), preserved separately

This directory keeps the model that sat at the root of `chenran-dev` before the branch was merged into main. It is an **analysis model used for the overlap study, not the final submission**. The root `model.py`, `preprocess.py` and `model.pt` on main remain the selected submission.

## What it is

- Hashed TF-IDF logistic regression (`linear` architecture), `C=100`, chosen on validation from `C ∈ {3, 10, 30, 100}`.
- **No title lookup** (no memory block).
- Trained on 87,865 rows: the 3,357 training-split examples plus **84,508 class-balanced scraped links** (42,254 Fox, 42,254 NBC, sampled from `data/scraped/fox_links.csv` and `data/scraped/nbc_links.csv`).
- Validation and test are never used for fitting. 7,754 scraped links that overlap the validation or test split were removed before training.

## Results

| Measure | Accuracy |
|---|---|
| Validation | 86.03% |
| Local test | 88.31% |
| Official online (December 5, 2026) | 95.08% |

Training record: `runs/clean_C100/` (config, metrics and summary). The other values of `C` are in `runs/clean_C3/`, `runs/clean_C10/` and `runs/clean_C30/`.

## Why it is not the final submission

Locally it is only about one point better than the final model, and validation does not prefer it. The higher online score is consistent with overlap between the online test links and public crawls, not with better generalization. `diagnose/seen_vs_unseen.py` checks this: with 10% of the scraped links held out before training, the model gets the scraped links it trained on 100% right, but held-out scraped links only at about the validation and test rate. If roughly 61% of the online links were also in the training data, that alone would give about 95%. We never accessed the hidden test data.

## Using these files

The three files are an exact snapshot for inspection and isolated inference:

```bash
.venv/bin/python eval_project_b.py \
  --model experiments/analysis_run_20261205/model.py \
  --preprocess experiments/analysis_run_20261205/preprocess.py \
  --weights experiments/analysis_run_20261205/model.pt \
  --csv data/splits/test.csv
```

Do not copy them over the root submission files.
