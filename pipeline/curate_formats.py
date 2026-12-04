"""Curate media-inclusive extras and sample the ORIGINAL TRAIN format mix.

No validation/test content is used to set strata, quotas, or sample order.
All provided rows are used only for overlap exclusion. Each extra is unique.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from urllib.parse import urlsplit

from pipeline.curate_extra import ROOT, FIELDS, canonical_url, curate, read_csv, sha256, write_csv


def stratum(url):
    url, source = canonical_url(url)
    parts = urlsplit(url).path.strip('/').split('/')
    if source == 'fox':
        return 'fox:live' if parts[0] == 'live-news' else 'fox:article'
    if 'video' in parts[:-1]:
        program = parts[0] if parts[0] != 'video' else 'other'
        # Full episodes collapse to a handful of unique model inputs after the
        # official reducer removes dates. Pool them with their parent program;
        # never duplicate rows or weaken holdout exclusion to meet a quota.
        if program == 'nightly-news-netcast':
            program = 'nightly-news'
        return 'nbc:video:' + program
    if 'live-blog' in parts[:-1]:
        return 'nbc:live'
    if parts[0] == 'slideshow':
        return 'nbc:slideshow'
    return 'nbc:article:select' if parts[0] == 'select' else 'nbc:article:other'


def matched_samples(pool, original_train, ratios=(1, 3), seed=42):
    quotas = Counter(stratum(r['url']) for r in original_train)
    groups = defaultdict(list)
    for row in pool:
        groups[stratum(row['url'])].append(row)
    rng = random.Random(seed)
    for key in sorted(groups):
        groups[key].sort(key=lambda r: r['url'])
        rng.shuffle(groups[key])
    available = {k: len(groups[k]) for k in quotas}
    deficits = {k: max(ratios)*n - available[k] for k, n in quotas.items()
                if available[k] < max(ratios)*n}
    if deficits:
        raise ValueError(f'Insufficient unique extras for exact quotas: {deficits}')
    samples = {}
    for ratio in ratios:
        sample = [row for key in sorted(quotas) for row in groups[key][:ratio*quotas[key]]]
        assert Counter(stratum(r['url']) for r in sample) == {k: ratio*n for k,n in quotas.items()}
        assert len({r['url'] for r in sample}) == len(sample)
        samples[ratio] = sample
    return quotas, available, samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default='data/curated/formats_20261204')
    parser.add_argument('--ratios', nargs='+', type=int, default=[1, 3])
    parser.add_argument('--extra-exclusions', help='Additional reviewed page exclusions CSV')
    args = parser.parse_args()
    if not args.ratios or min(args.ratios) < 1:
        parser.error('Ratios must be positive integers')
    out = ROOT / args.out
    if out.exists():
        raise FileExistsError(out)
    inputs = [('fox', 'data/scraped/fox_links.csv'), ('nbc', 'data/scraped/nbc_links.csv'),
              ('fox', 'data/scraped/fox_live_20261204.csv'),
              ('fox', 'data/scraped/fox_live_archive_20261204.csv'),
              ('nbc', 'data/scraped/nbc_video_20261204.csv'),
              ('nbc', 'data/scraped/nbc_slideshow_20261204.csv')]
    provided_paths = ['url_train.csv'] + [f'data/splits/{s}.csv' for s in ['train','val','test']]
    provided_hashes = {p: sha256(ROOT/p) for p in provided_paths}
    provided = [r for p in provided_paths for r in read_csv(ROOT/p)]
    exclusions = read_csv(ROOT/'data/curated/extra_20261204_final/reviewed_exclusions.csv')
    if args.extra_exclusions:
        exclusions += read_csv(ROOT/args.extra_exclusions)
    raw_inputs = [(source, path, read_csv(ROOT/path)) for source,path in inputs]
    pool, audit, summary = curate(raw_inputs, provided, exclusions, allow_media=True)
    for row in pool:
        row['stratum'] = stratum(row['url'])
    train = read_csv(ROOT/'data/splits/train.csv')
    quotas = Counter(stratum(r['url']) for r in train)
    print('Original train strata:', dict(sorted(quotas.items())), flush=True)
    print('Available cleaned pool:', dict(sorted(Counter(r['stratum'] for r in pool).items())), flush=True)
    quotas, available, samples = matched_samples(pool, train, args.ratios)
    out.mkdir(parents=True)
    fields = FIELDS + ['stratum']
    write_csv(out/'extra_all.csv', pool, fields)
    write_csv(out/'audit.csv', audit, list(audit[0]))
    write_csv(out/'reviewed_exclusions.csv', exclusions, ['url','reason'])
    for ratio,sample in samples.items():
        write_csv(out/f'extra_matched_{ratio}x.csv', sample, fields)
    quota_rows = [{'stratum':k, 'original_train':n, 'original_fraction':n/len(train),
                   'available_unique':available[k], **{f'extra_{r}x':n*r for r in args.ratios}}
                  for k,n in sorted(quotas.items())]
    write_csv(out/'sampling_quotas.csv', quota_rows, list(quota_rows[0]))
    summary.update({'sampling': 'Exact source/content-type/major-program/Select quotas from ORIGINAL TRAIN ONLY',
                    'stratum_definition': 'URL paths for sampling only; model receives reduced slug only. Nightly News includes netcast/full episodes (only 9 unique non-overlapping extra inputs available); galleries outside /slideshow/ remain article:other consistently with original train.',
                    'seed':42, 'ratios':args.ratios, 'provided_hashes':provided_hashes,
                    'input_sha256':{p:sha256(ROOT/p) for _,p in inputs},
                    'original_train_strata':dict(quotas), 'pool_strata':dict(Counter(r['stratum'] for r in pool)),
                    'raw_rows_by_file':{p:len(rows) for _,p,rows in raw_inputs},
                    'retained_by_file':dict(Counter(r['input_file'] for r in pool)),
                    'sample_sizes':{r:len(s) for r,s in samples.items()},
                    'outputs_sha256':{p.name:sha256(p) for p in out.glob('*.csv')},
                    'code_sha256':{p:sha256(ROOT/p) for p in ['pipeline/curate_extra.py','pipeline/curate_formats.py']}})
    for p,digest in provided_hashes.items():
        assert sha256(ROOT/p)==digest
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(f'DONE {out}', flush=True)


if __name__ == '__main__':
    main()
