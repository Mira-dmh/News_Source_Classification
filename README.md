# News Source Classification

Classify Fox News versus NBC News from the headline words remaining after the official URL reduction. The selected model combines word n-gram TF-IDF and shape features in logistic regression. **Exact-title lookup and lookup-miss bias are disabled.**

## Final model and results

The root `model.py`, `preprocess.py` and `model.pt` are the selected submission. It uses `C=100`, `shape_scale=0.25`, and no NB or character block. Training uses 3,357 original examples plus 3,357 unique extras sampled to match the original source/content/program proportions: **6,714 rows total**. Validation and test are excluded from fitting.

| Evaluation | Accuracy | Correct / total |
|---|---:|---:|
| Local validation | 86.45% | 619 / 716 |
| Local test | 87.21% | 634 / 727 |
| Official online, ABC, December 4, 2026 | **86.5625%** | See the submission receipt |

The team's historical online best is **96.9875%**. It is a separate result associated with a different prediction mechanism; the exact historical upload identity remains unproven. See the [leaderboard-gap analysis](docs/experiments/leaderboard_gap.md). Local holdouts were reused during development and are not fresh independent tests.

## Project materials

| Material | Location |
|---|---|
| Final report | [Five-page PDF](report/main.pdf), [Overleaf source](report/main.tex), [build instructions](report/README.md) |
| Video demo | [13-slide interactive deck](demo/index.html) |
| Exploratory data analysis | [Methods, findings and reproduction](analysis/README.md) |
| Complete dataset | [Hugging Face dataset](https://huggingface.co/datasets/Muwen54/news-source-classification-abc) |
| Experiments and historical decisions | [Documentation index](docs/README.md) |

Open the demo HTML in a browser. Arrow keys navigate and F toggles fullscreen in the 13-slide deck. The live demo embeds the selected model.

## Run locally

Inference requires PyTorch and the standard library. Install `requirements.txt` for inference, or `requirements-analysis.txt` for the full training/EDA environment:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-analysis.txt
OMP_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests -v
.venv/bin/python eval_project_b.py \
  --model model.py --preprocess preprocess.py --weights model.pt \
  --csv data/splits/test.csv
.venv/bin/python -m analysis.build_eda
```

To reproduce the final training experiment with the saved cleaned samples and previous-model backup, choose a new output directory:

```bash
OMP_NUM_THREADS=1 .venv/bin/python -m pipeline.train_formats --out runs/linear_formats_reproduce
```

The driver refuses to overwrite an existing run and does not automatically replace root submission files. It fits features on training data, selects on validation, then scores the selected candidate and prior incumbent on test. The [format-matched experiment](docs/experiments/format_matched_data.md) documents the protocol and limitations.

To rebuild the report with a TeX installation:

```bash
cd report
latexmk -pdf main.tex
```

## Repository guide

- Root `model.py`, `preprocess.py`, `model.pt`: selected submission.
- `pipeline/`, `scraping/`: collection, cleaning, sampling, training and evaluation helpers.
- `diagnose/`: seen versus held-out scraped-link check behind the leaderboard overlap estimate.
- `data/`: supplied splits, collected snapshots and curated data. Only headline text is a prediction input; source/section/program fields are provenance and sampling metadata.
- `analysis/`: reproducible training-data EDA, figures and summary tables.
- `report/`: written report. `demo/`: 13-slide interactive demo deck.
- `experiments/`: alternative model implementations and preserved teammate submissions.
- `runs/`: experiment outputs, predictions, manifests and model backups.
- `docs/experiments/`: six chronological experiment reports.
- `docs/archive/`: course-policy review, main-integration history and document migration records.
- Course-provided files: `url_train.csv` (supplied labelled URLs), `eval_project_b.py` (evaluation script), `Template/` (submission templates), `tested baseline/` (reference baseline). `original_submission/` keeps the first memory-enabled submission.

## Reproducibility and retained versions

The current checkout retains the curated datasets and selected training rows. The dated raw media inputs and page-check snapshots remain available in Git history at commit `ff7985c`. Use that revision to rebuild the media-inclusive pool from raw inputs.

The [selected bundle manifest](runs/linear_formats_20261204/submission/manifest.json), [actual training rows](runs/linear_formats_20261204/training_data/train_used.csv), [selected extras](runs/linear_formats_20261204/training_data/extra_used.csv) and [integration checks](runs/main_integration_20261204/verification.json) identify the final result. Integration passed 18 tests and reproduced the local accuracy figures without changing the selected weights or original splits.

Earlier root files remain in `runs/linear_formats_20261204/previous_submission/`; the original memory-enabled model remains in `original_submission/`. The [alternative TF-IDF/NB model](experiments/tfidf_ngram_lr/README.md) and [teammate memory-enabled export](experiments/chenran_scraped_memory_20261204/README.md) use distinct protocols and do not replace the selected root bundle. Intermediate candidate weights omitted from Git can be regenerated from recorded scripts.

Original branches and the `main-before-final-eda-20261204` backup remain available. Frozen JSON records retain their experiment-time paths, hashes and publication status. The [documentation index](docs/README.md) explains how those historical records relate to the reorganized English documents.
