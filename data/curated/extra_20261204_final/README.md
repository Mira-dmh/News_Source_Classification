# Cleaned additional article data (December 4, 2026)

This directory is the final cleaned output of the **article-collection stage**, before the later media/format expansion. NBC collection, Fox rechecking, deduplication, label validation and sampled page checks were completed. At this stage no training or upload had occurred; subsequent experiments and publication are documented in the [experiment index](../../../docs/README.md). The name `final` refers to this cleaning stage, not the project's final training set.

| Source | Raw collected rows | Cleaned extras | Balanced version |
|---|---:|---:|---:|
| Fox News | 44,459 | 42,201 | 42,201 |
| NBC News | 46,287 | 44,417 | 42,201 |
| Total | 90,746 | 86,618 | 84,402 |

## Collection

NBC links came from its official [sitemap index](https://www.nbcnews.com/sitemap/nbcnews/sitemap-index) and [Select sitemap](https://www.nbcnews.com/sitemap/nbcnews/sitemap-select.xml). The existing collector checked robots.txt and used a two-second delay with random jitter. It selected article sitemaps for November 2023 through February 2026 and filtered sitemap dates to November 1, 2023-February 28, 2026, close to the existing Fox collection's coverage.

The run read 30 sitemaps using 31 collection HTTP requests, with no sitemap failures. Initial index discovery and article spot checks involved additional requests. Sitemap dates were not verified page by page as publication dates. Raw NBC records are in `../../scraped/nbc_links.csv`; the original Fox file was unchanged.

## Deduplication and labels

1. Accept only the exact domains `foxnews.com`, `www.foxnews.com`, `nbcnews.com`, and `www.nbcnews.com`; reject lookalikes, URL user information and unexpected ports. Source labels are FoxNews=0 and NBC=1, determined by domain rather than article content.
2. Check declared source and label fields, when present, against the domain. Normalize HTTPS/WWW, remove query strings and fragments, and canonicalize paths.
3. Join duplicate components using canonical URLs, NBC article IDs and actual model-token sequences. Inputs pass through official URL reduction, current `prepare_data` and tokenization, excluding site/section information and digit-containing tokens.
4. Exclude an entire duplicate component if any member overlaps the supplied 4,800 rows or fixed splits. NBC IDs also catch changed titles for the same article.
5. Quarantine both outlets when the same model input has conflicting source labels. Such inputs cannot distinguish the sources; this does not necessarily mean the original URL labels are wrong.
6. Exclude non-article paths, special NBC pages without verifiable IDs, fewer than three input tokens, and links rejected by sampled page review. Every decision is recorded in `audit.csv`; raw data was not deleted or rewritten.

| Exclusion reason, mutually exclusive in check order | Rows |
|---|---:|
| Duplicate components overlapping supplied data | 3,277 |
| Duplicate model inputs | 649 |
| Fewer than three valid input tokens | 169 |
| Identical inputs with both labels, nine groups | 21 |
| Special NBC page missing article ID | 8 |
| Quarantined after page review | 3 |
| Non-article path | 1 |
| Total | 4,128 |

No raw record had a domain/source mismatch or an explicit label mismatch. All 86,618 final rows had consistent domains, labels and preprocessing labels. Canonical URL, NBC ID and model-input keys were unique and had zero intersection with the original splits. These deterministic checks do not perform semantic, paraphrase or same-event deduplication.

## Sampled page review and limitations

A fixed-seed, section-stratified sample covered 27 articles: one from each of 21 NBC sections and one from each of the six largest Fox sections.

- Twenty-four passed title, canonical-source and article-identity checks.
- One NBC component-test link resolved to the homepage and was quarantined.
- Two NBC links had CNBC canonical targets and were conservatively quarantined. These are syndication/cross-site canonical cases, not sufficient evidence by themselves of wrong source labels.
- All three records and associated duplicate groups are excluded. Evidence is in `article_page_checks.csv` and `reviewed_exclusions.csv`.

Page access was checked only for the sample, not all 86,618 links. The dataset does not claim universal current accessibility or exhaustive identification of syndicated content. The source-CSV hash in `article_page_checks.json` refers to the first candidate pool before those three exclusions.

## Files and use

- `nbc_extra.csv`: 44,417 NBC extras.
- `fox_extra.csv`: 42,201 Fox extras.
- `extra_all.csv`: all cleaned rows from both outlets.
- `extra_balanced.csv`: 42,201 rows per outlet, seed 42. Its selected set exactly matches the original loader's `balance=sample, seed=42` selection.
- `audit.csv`: keep/exclude decision for each raw row.
- `review_sample.csv`: offline source/section review sample, distinct from the actual page-visit sample.
- `summary.json`, `verification.json`: statistics, hashes, full-data validation and loader checks.
- `collection_provenance.json`, logs and `source_snapshot/`: sources, parameters, cache hashes and execution-time code.

The first CSV column remains `url`, compatible with the existing loader. Additional fields include label, label_id, source, reduced headline, model input, article ID and provenance. Use `model_text` or existing `to_model_inputs` for prediction inputs; source labels, full URLs and sections must not become model features.

This example checks loading without training. Run from the repository root:

```python
from pipeline.data import load_splits, add_extra_training_data

splits = load_splits()
stats = add_extra_training_data(
    splits,
    ["data/curated/extra_20261204_final/fox_extra.csv",
     "data/curated/extra_20261204_final/nbc_extra.csv"],
    balance="sample", seed=42,
)
```

Expected sizes are train=87,759, validation=716 and test=727. These are in-memory loader counts, not evidence of training or improved accuracy. No extra rows enter validation/test, and original CSV hashes remain unchanged. The later full-augmentation experiment is documented separately.

## Reproduction

Use the project environment from the repository root. Choose a new output directory; the scraping command targets the recorded raw-data path, so reproduce collection in a separate checkout if preserving that snapshot:

```bash
python -m pipeline.scrape --delay 2 links --source nbc \
  --include '(-article\.xml|sitemap-select\.xml)$' \
  --since 2023-11-01 --until 2026-02-28 \
  --max-sitemaps 32 --max-links 60000 --out data/scraped/nbc_links.csv

python -m unittest discover -s tests -p 'test_curate_extra.py' -v

python -m pipeline.curate_extra \
  --out data/curated/extra_reproduce \
  --reviewed-exclusions data/curated/extra_20261204_final/reviewed_exclusions.csv
```

The collector supports resumption and sitemap caching. Website contents can change; reproduce this exact cleaning run from the hash-matched raw Fox/NBC CSVs. Five data-quality tests and full-data validation passed at this stage.
