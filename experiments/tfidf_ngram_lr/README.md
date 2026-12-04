# tfidf_ngram_lr

Hashed TF-IDF features → logistic regression, pure PyTorch at inference time (no sklearn needed).

- Word 1–2 grams (2^18 hash buckets) + char 1–6 grams inside words (2^18 buckets), sublinear TF × IDF, L2-normalised per block
- Slug length one-hot (Fox slugs average ~10.7 words, NBC ~7.6)
- **NB-SVM weighting** (Wang & Manning 2012, default `--nb 1`): each feature is multiplied by its Naive-Bayes log-count ratio log(P(f|NBC)/P(f|Fox)) before the classifier; stored in the `nb_r` buffer
- L2-regularised logistic regression (C=4), trained full-batch with LBFGS
- `model.pt` is a plain state_dict (IDF buffer + linear layer), trained on all of `url_train.csv`

| Model | 20% held-out acc (same split, `eval_project_b.py`) | 5-fold CV |
|---|---|---|
| tested baseline (hashed EmbeddingBag MLP) | 0.7646 | – |
| TF-IDF + LR (`--nb 0`) | 0.8292 | 0.8222 (mean of 3 fold seeds) |
| **TF-IDF + NB-SVM (`--nb 1`, default)** | **0.8365** | **0.8268** (mean of 3 fold seeds) |

NB-SVM beat plain LR on every one of 3 different CV fold splits (+0.2 / +0.6 / +0.4 points). Larger C (8, 16) and alpha 0.25 / 2 gave the same or slightly worse results.

## Usage (from repo root)

```bash
python experiments/tfidf_ngram_lr/train.py --csv url_train.csv --cv 5          # cross-validate (add --nb 0 for plain LR)
python experiments/tfidf_ngram_lr/train.py --csv url_train.csv --holdout 0.2 --val-csv-out val.csv --output holdout.pt
python experiments/tfidf_ngram_lr/train.py --csv url_train.csv                 # final model.pt
python eval_project_b.py --model experiments/tfidf_ngram_lr/model.py --preprocess experiments/tfidf_ngram_lr/preprocess.py --weights experiments/tfidf_ngram_lr/model.pt --csv val.csv
```
