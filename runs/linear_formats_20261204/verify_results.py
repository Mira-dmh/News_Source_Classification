"""Run from repository root after training, tests and official evaluation."""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
from pipeline.curate_extra import canonical_url, input_fields, read_csv
from pipeline.curate_formats import stratum
from pipeline.data import load_labeled, load_splits
from pipeline.retrain_balanced import record_keys
from pipeline.tune_linear import dump_json, metrics, sha256, write_csv

out=Path(__file__).resolve().parent
protocol=json.loads((out/'protocol.json').read_text())
selection=json.loads((out/'selection.json').read_text())
validation=json.loads((out/'validation_results.json').read_text())
test=json.loads((out/'test_results.json').read_text())
splits=load_splits(str(ROOT/'data/splits'))
for p,h in protocol['provided_hashes'].items():
    assert sha256(ROOT/p)==h
for p,h in protocol['source_sha256'].items():
    assert sha256(out/'experiment_source'/p)==h
for p,h in protocol['previous_submission_sha256'].items():
    assert sha256(out/'previous_submission'/p)==h
manifest=json.loads((out/'submission/manifest.json').read_text())
for p,h in manifest['sha256'].items():
    assert sha256(out/'submission'/p)==h
predictions={}
for split,results in [('val',validation),('test',test)]:
    for result in results:
        path=out/'candidates'/result['name']/f'{split}_predictions.csv'
        rows=read_csv(path)
        assert [(r['url'],int(r['label'])) for r in rows]==[(e.url,e.label) for e in splits[split]]
        scores=np.array([float(r['score_nbc']) for r in rows]);labels=np.array([e.label for e in splits[split]])
        assert [int(r['prediction']) for r in rows]==(scores>0).astype(int).tolist()
        recomputed=metrics(labels,scores)
        for k,v in recomputed.items():
            saved=result[('val_' if split=='val' else '')+k]
            np.testing.assert_allclose(v,saved,rtol=0,atol=1e-14)
        predictions[split,result['name']]=rows
assert selection['selected']==min(validation,key=lambda r:(-r['val_accuracy'],r['val_log_loss'],r['mode']!='incumbent'))
inc=selection['incumbent']['name'];winner=selection['selected']['name']
paired={};by_stratum=[]
for split in ['val','test']:
    a=predictions[split,inc];b=predictions[split,winner]
    fixed=sum(x['prediction']!=x['label'] and y['prediction']==y['label'] for x,y in zip(a,b))
    regressed=sum(x['prediction']==x['label'] and y['prediction']!=y['label'] for x,y in zip(a,b))
    paired[split]={'fixed':fixed,'regressed':regressed,'net':fixed-regressed}
    for key in sorted({stratum(r['url']) for r in a}):
        group=[(x,y) for x,y in zip(a,b) if stratum(x['url'])==key]
        by_stratum.append({'split':split,'stratum':key,'n':len(group),
            'incumbent_correct':sum(x['prediction']==x['label'] for x,y in group),
            'selected_correct':sum(y['prediction']==y['label'] for x,y in group)})
write_csv(out/'format_breakdown.csv',by_stratum)
write_csv(out/'comparison.csv',[{'ratio':'',**r,'test_accuracy':next((t['accuracy'] for t in test if t['name']==r['name']),''),
    'test_log_loss':next((t['log_loss'] for t in test if t['name']==r['name']),'')} for r in validation])
train=load_labeled([str(out/'training_data/train_used.csv')]);extras=load_labeled([str(out/'training_data/extra_used.csv')])
assert len(train)==6714 and len(extras)==3357
assert not record_keys(train)&record_keys(splits['val']+splits['test'])
assert len({input_fields(e.url)[2] for e in extras})==len(extras)
assert Counter(stratum(e.url) for e in extras)==Counter(stratum(e.url) for e in splits['train'])
official={}
for split in ['val','test']:
    official[split]={}
    for line in (out/f'official_eval_{split}.txt').read_text().splitlines():
        if ': ' in line:
            key,value=line.split(': ',1)
            official[split][key]=value
    assert int(official[split]['num_examples'])==len(splits[split])
    rows=predictions[split,winner]
    acc=sum(r['prediction']==r['label'] for r in rows)/len(rows)
    assert abs(float(official[split]['accuracy'])-acc)<1e-6
tests=(out/'tests.txt').read_text()
assert tests.rstrip().endswith('OK')
verification={'provided_files_unchanged':True,'all_source_snapshots_verified':True,'previous_submission_backup_verified':True,
    'selected_checkpoint_verified':True,'all_saved_prediction_labels_rows_and_metrics_verified':True,
    'selected_train_rows':len(train),'selected_extra_rows':len(extras),
    'extra_source_counts':dict(Counter(canonical_url(e.url)[1] for e in extras)),
    'extra_strata_match_original_train_exactly':True,'selected_train_overlap_with_val_test':0,
    'extra_duplicate_model_inputs':0,'paired_changes':paired,'official_evaluator':official,
    'test_used_for_selection':False,'selected_sha256':manifest['sha256'],
    'github_synced':False,'huggingface_synced':False}
dump_json(out/'verification.json',verification)
print(json.dumps(verification,indent=2))
