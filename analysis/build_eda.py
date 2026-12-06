"""Recompute descriptive EDA from the frozen project data; never fit a model.

Run from the repository root: python -m analysis.build_eda
All shape distributions and sampling comparisons use TRAINING data only.
Validation/test are used only to document split sizes and overlap checks.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from pipeline.curate_extra import input_fields
from pipeline.curate_formats import stratum
from pipeline.data import label_from_url

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'analysis/eda_20261204'
FOX, NBC = '#b3261e', '#1f5fa8'
FORMAT_COLORS = {'article': '#6f685d', 'live': FOX, 'video': NBC, 'slideshow': '#bfaa72'}
PATHS = {
    'original_train': 'data/splits/train.csv',
    'validation': 'data/splits/val.csv',
    'test': 'data/splits/test.csv',
    'article_heavy_train': 'runs/linear_balanced_20261204/augmented_train_manifest.csv',
    'final_train': 'runs/linear_formats_20261204/training_data/train_used.csv',
    'clean_candidates': 'data/curated/formats_20261204/extra_all.csv',
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path):
    with path.open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        label = label_from_url(r['url'])
        if label not in (0, 1):
            raise ValueError(f'Unknown source: {r["url"]}')
        if r.get('label_id') not in (None, ''):
            assert int(r['label_id']) == label
        r['_label'] = label
    return rows


@lru_cache(maxsize=None)
def key(url):
    return input_fields(url)[2]


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def save_figure(fig, name):
    for extension in ('png', 'pdf'):
        fig.savefig(OUT / 'figures' / f'{name}.{extension}', dpi=230,
                    metadata={'Creator': 'analysis.build_eda'})
    plt.close(fig)


def length_axes(ax, original, title=True):
    arrays = {c: [len(key(r['url']).replace(' ', '-')) for r in original
                  if r['_label'] == c] for c in (0, 1)}
    bins = np.arange(0, max(max(a) for a in arrays.values()) + 6, 5)
    for c, color, name in [(0, FOX, 'Fox'), (1, NBC, 'NBC')]:
        vals = arrays[c]
        ax.hist(vals, bins=bins, weights=np.full(len(vals), 100 / len(vals)),
                histtype='step', linewidth=1.5, color=color,
                label=f'{name} (n={len(vals):,})')
    ax.set_xlabel('Normalized headline length (characters)')
    ax.set_ylabel('Share within outlet (%)')
    if title:
        ax.set_title('Original training headlines', loc='left', fontweight='bold')
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis='y', alpha=.18)
    ax.set_axisbelow(True)


def mix_axes(ax, mix, title=True, compact=False):
    # Each bar is normalized within one outlet and training regime.
    y = np.array([0, 1, 2, 4, 5, 6])
    configs = [(c, ds) for c in ('Fox', 'NBC')
               for ds in ('original_train', 'article_heavy_train', 'final_train')]
    left = np.zeros(6)
    for category, color in FORMAT_COLORS.items():
        values = np.array([next(r['percent'] for r in mix if r['outlet'] == c
                          and r['dataset'] == ds and r['format'] == category)
                           for c, ds in configs])
        ax.barh(y, values, left=left, color=color, height=.72,
                label=category.title(), edgecolor='white', linewidth=.4)
        if category in ('live', 'video'):
            for yi, pct, start, (c, ds) in zip(y, values, left, configs):
                if (category == 'video' and c == 'NBC'):
                    if pct >= 8:
                        ax.text(start + pct / 2, yi, f'{pct:.1f}%', ha='center', va='center',
                                color='white', fontsize=8, fontweight='bold')
        left += values
    ax.set_yticks(y, ['Fox · original', 'Fox · article-heavy', 'Fox · final',
                      'NBC · original', 'NBC · article-heavy', 'NBC · final'])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.xaxis.set_major_formatter(PercentFormatter())
    ax.set_xlabel('Training format share within each outlet')
    if title:
        ax.set_title('Class balance does not preserve format mix', loc='left', fontweight='bold', pad=34)
    ax.legend(ncol=4, frameon=False, fontsize=7.5,
              loc='center' if compact else 'lower left',
              bbox_to_anchor=(.5,.5) if compact else (-.05,1.01),
              handlelength=1, columnspacing=.9)
    ax.grid(axis='x', alpha=.12)
    ax.set_axisbelow(True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'figures').mkdir(exist_ok=True)
    source_paths = list(PATHS.values()) + ['data/curated/formats_20261204/summary.json',
                                        'data/curated/formats_20261204/audit.csv']
    protected_paths = ['model.py', 'preprocess.py', 'model.pt', 'url_train.csv',
                       *[PATHS[k] for k in ('original_train', 'validation', 'test')]]
    before = {p: digest(ROOT / p) for p in protected_paths}
    data = {k: read_rows(ROOT / p) for k, p in PATHS.items()}
    expected = {'original_train': 3357, 'validation': 716, 'test': 727,
                'article_heavy_train': 87759, 'final_train': 6714, 'clean_candidates': 102049}
    assert {k: len(v) for k, v in data.items()} == expected

    partitions = []
    lengths = []
    for ds, rows in data.items():
        labels = Counter(r['_label'] for r in rows)
        keys = [key(r['url']) for r in rows]
        partitions.append(dict(dataset=ds, rows=len(rows), fox=labels[0], nbc=labels[1],
                               fox_percent=100 * labels[0] / len(rows),
                               unique_model_inputs=len(set(keys)),
                               duplicate_input_rows=len(keys)-len(set(keys))))
        if ds in ('original_train', 'article_heavy_train', 'final_train'):
            for label, name in [(0, 'Fox'), (1, 'NBC')]:
                values = [key(r['url']) for r in rows if r['_label'] == label]
                chars = np.array([len(v.replace(' ', '-')) for v in values])
                words = np.array([len(v.split()) for v in values])
                lengths.append(dict(dataset=ds, outlet=name, rows=len(values),
                                    mean_chars=float(chars.mean()), median_chars=float(np.median(chars)),
                                    p25_chars=float(np.quantile(chars, .25)),
                                    p75_chars=float(np.quantile(chars, .75)),
                                    mean_words=float(words.mean()), median_words=float(np.median(words)),
                                    percent_chars_65_to_74=float(100*np.mean((chars>=65)&(chars<=74)))))
    write_csv(OUT / 'partition_summary.csv', partitions)
    write_csv(OUT / 'headline_statistics.csv', lengths)

    groups, mix = {}, []
    for ds in ('original_train', 'article_heavy_train', 'final_train'):
        groups[ds] = Counter(stratum(r['url']) for r in data[ds])
        for source, name in [('fox', 'Fox'), ('nbc', 'NBC')]:
            counts = Counter()
            for group, n in groups[ds].items():
                outlet, category, *_ = group.split(':')
                if outlet == source:
                    counts[category] += n
            for category in FORMAT_COLORS:
                mix.append(dict(dataset=ds, outlet=name, format=category, count=counts[category],
                                outlet_rows=sum(counts.values()),
                                percent=100*counts[category]/sum(counts.values())))
    assert groups['final_train'] == Counter({k: 2*n for k, n in groups['original_train'].items()})
    write_csv(OUT / 'format_mix.csv', mix)
    write_csv(OUT / 'strata_counts.csv', [dict(dataset=ds, stratum=k, count=n)
                                        for ds, c in groups.items() for k, n in sorted(c.items())])

    sets = {ds: {key(r['url']) for r in data[ds]}
            for ds in ('original_train', 'validation', 'test', 'clean_candidates')}
    overlap = {f'{a}__{b}': len(sets[a] & sets[b])
               for a, b in [('original_train','validation'), ('original_train','test'),
                            ('validation','test'), ('clean_candidates','original_train'),
                            ('clean_candidates','validation'), ('clean_candidates','test')]}
    assert not any(overlap.values()), overlap
    assert len(sets['clean_candidates']) == len(data['clean_candidates'])
    summary = json.loads((ROOT/'data/curated/formats_20261204/summary.json').read_text())
    with (ROOT/'data/curated/formats_20261204/audit.csv').open(newline='') as f:
        audit_rows = list(csv.DictReader(f))
    reason_field = 'reason'
    actual = Counter(r[reason_field] for r in audit_rows)
    assert dict(actual) == summary['decisions'], (actual,summary['decisions'])
    cleaning = [dict(decision=k,rows=n,percent_raw=100*n/summary['raw_rows'])
                for k,n in summary['decisions'].items()]
    write_csv(OUT/'cleaning_audit.csv',cleaning)

    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig, ax = plt.subplots(figsize=(6.2,3.35),layout='constrained')
    length_axes(ax,data['original_train'])
    save_figure(fig,'headline_lengths')
    fig, ax = plt.subplots(figsize=(6.2,3.35),layout='constrained')
    mix_axes(ax,mix)
    save_figure(fig,'format_mix')

    fig, ax = plt.subplots(figsize=(6.2,3.35),layout='constrained')
    chosen=[next(x for x in partitions if x['dataset']==name)
            for name in ('original_train','validation','test','final_train')]
    fox=np.array([x['fox_percent'] for x in chosen]); y=np.arange(4)
    ax.barh(y,fox,color=FOX,label='Fox');ax.barh(y,100-fox,left=fox,color=NBC,label='NBC')
    for i,r in enumerate(chosen):
        ax.text(fox[i]/2,i,f'{r["fox"]:,} ({fox[i]:.1f}%)',ha='center',va='center',color='white')
        ax.text(fox[i]+(100-fox[i])/2,i,f'{r["nbc"]:,} ({100-fox[i]:.1f}%)',ha='center',va='center',color='white')
    ax.set_yticks(y,['Original train','Validation','Test','Final train']);ax.invert_yaxis()
    ax.set_xlim(0,100);ax.set_xlabel('Share of rows (%)')
    ax.set_title('Source balance in the fixed datasets',loc='left',fontweight='bold',pad=34)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.02),ncol=2,frameon=False)
    save_figure(fig,'source_balance')

    reasons=sorted((r for r in cleaning if r['decision']!='retained'),key=lambda r:r['rows'])
    labels={'provided_data_overlap_component':'Overlap with supplied pool',
            'duplicate_model_input':'Duplicate model input', 'duplicate_canonical_url':'Duplicate canonical URL',
            'conflicting_labels_same_input':'Conflicting labels', 'non_content_live_path':'Non-content live path',
            'insufficient_headline_tokens':'Too few headline tokens','nbc_article_id_missing':'Missing NBC article ID',
            'reviewed_page_exclusion':'Reviewed page exclusion'}
    fig,ax=plt.subplots(figsize=(6.2,3.35),layout='constrained')
    ax.barh(range(len(reasons)),[r['rows'] for r in reasons],color='#6f685d')
    ax.set_yticks(range(len(reasons)),[labels[r['decision']] for r in reasons])
    for i,r in enumerate(reasons):ax.text(r['rows']+45,i,f'{r["rows"]:,}',va='center',fontsize=8)
    ax.set_xlim(0,6000);ax.set_xlabel('Excluded raw rows (one recorded reason per row)')
    ax.set_title('8,148 exclusions from 110,197 raw rows',loc='left',fontweight='bold')
    save_figure(fig,'cleaning_exclusions')

    fig,axes=plt.subplots(1,2,figsize=(7,2.45),layout='constrained',gridspec_kw={'width_ratios':[1,1.1]})
    length_axes(axes[0],data['original_train'],False);mix_axes(axes[1],mix,False,True)
    for ax in axes:ax.tick_params(labelsize=7);ax.xaxis.label.set_size(8);ax.yaxis.label.set_size(8)
    axes[0].set_title('(a) Training headline lengths',loc='left',fontsize=9,fontweight='bold')
    axes[1].set_title('(b) Training format shift',loc='left',fontsize=9,fontweight='bold')
    save_figure(fig,'eda_overview')

    assert {p:digest(ROOT/p) for p in protected_paths} == before
    manifest={'date':'2026-12-04','purpose':'Descriptive EDA; no new fitting or model selection',
              'script_sha256':digest(Path(__file__)),
              'versions':{'numpy':np.__version__,'matplotlib':matplotlib.__version__},
              'length_definition':'Unclipped character count of final model tokens joined with hyphens; no domain, section, or digit-containing token.',
              'analysis_populations':expected,'training_only_distributions':True,
              'partitions':partitions,'headline_statistics':lengths,'format_mix':mix,
              'overlap_counts':overlap,'cleaning':cleaning,'exact_ten_strata_match':True,
              'limitations':['Holdouts were reused earlier in development. EDA does not make them fresh.',
                'URLs define source/format metadata for curation and descriptive analysis, never prediction features.',
                'Observational format-shift evidence does not isolate sample size, vocabulary and feature statistics.',
                'Headline-length distributions are dataset-specific, not universal rules for the publishers.'],
              'source_sha256':{p:digest(ROOT/p) for p in source_paths},'protected_sha256':before}
    (OUT/'summary.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'partitions':partitions,'original_train_lengths':lengths[:2],
                      'zero_overlap':overlap,'output':str(OUT)},indent=2))


if __name__=='__main__':main()
