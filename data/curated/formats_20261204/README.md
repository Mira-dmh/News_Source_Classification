# Media-inclusive extra data, 2026-12-04

This directory combines previously collected Fox/NBC article links with new NBC videos, NBC galleries and Fox live-news links. It never rewrites original data or split files.

## Files

- `extra_all.csv`: 102,049 eligible unique extra inputs, Fox 42,778 and NBC 59,271. This is the pool, not the training set.
- `extra_matched_1x.csv`: 3,357 extra rows, selected for the best model.
- `extra_matched_3x.csv`: 10,071 extra rows for the larger experiment; contains the 1× sample.
- `sampling_quotas.csv`: exact original-train and sampled counts for 10 groups.
- `audit.csv`: decisions for all 110,197 raw records, including reason and retained URL.
- `summary.json`: counts, source/split/code hashes, sampling rules and CSV hashes.
- `reviewed_exclusions.csv`: three previously reviewed bad/cross-outlet NBC pages; aliases also excluded.
- The original snapshots recorded 30/30 passing sampled title and canonical URL checks (16 Fox and 14 NBC).
- Collection logs remain here. The dated raw inputs, aggregate Fox collection summaries, and page-check snapshots are available in Git history at commit `ff7985c`.

Rows record canonical URL, derived label, reduced model input, content ID, source file/row, sitemap/discovery URL and sampling group. The raw archive CSV also preserves capture timestamps/status. Archive rows leave `lastmod` empty: capture time is not publication/modification time.

## Collection and checks

NBC official video sitemaps cover 2025 (15,471 raw links); slideshow sitemaps cover 2017–2022 (844). Joint cleaning retains 14,247 video-file rows and 611 gallery-file rows. NBC live blogs come from previously collected official article sitemaps (889 eligible links).

Fox liveblogs sitemap was empty. A robots-aware crawl with a two-second delay started from the homepage and original train links, attempted 112 pages and discovered 110 links. The Internet Archive public CDX API returned 3,026 HTTP-200 records captured in 2023–2025, below its requested 10,000 limit. Feed/preview/AMP URLs, duplicates and provided-data overlaps are excluded. The final Fox live pool has 577 inputs: 12 retained from direct page discovery, 565 from the archive CSV. Historical HTTP status supports discovery, not current availability of every page.

Cleaning uses exact official domains, label/source checks, canonical URLs, NBC article/gallery/video IDs and model-token duplicate components. All provided-data overlaps and cross-label input conflicts are removed. Final extra input duplicates and provided-data overlaps are zero. Original train/val/test also have no cross-split overlaps under these keys.

## Sampling and reproduction

Run the raw-data curation command below in a checkout of commit `ff7985c`. To retrain directly from the curated data in the current checkout, follow the root README.

Seed 42; without replacement; exact integer multiples of ORIGINAL TRAIN counts. Sources retain the original Fox:NBC ratio 1,654:1,703. Groups: Fox article/live; NBC other article, Select, live, slideshow, Dateline, Meet the Press, Nightly News and NOW. Nightly News includes netcast/full episodes because strict deduplication leaves only 9 new netcast inputs. Validation/test frequency statistics never determine quotas. Paths are sampling metadata, never model inputs.

```bash
.venv/bin/python -m pipeline.curate_formats --out data/curated/formats_reproduce
OMP_NUM_THREADS=1 .venv/bin/python -m pipeline.train_formats --data-dir data/curated/formats_reproduce --out runs/formats_reproduce
```

Full analysis: [Format-matched experiment](../../../docs/experiments/format_matched_data.md). This data is included on `main` and preserved on `linear-format-matched-best-20261204`; original split files remain unchanged.
