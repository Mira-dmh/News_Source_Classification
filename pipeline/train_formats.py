"""Compare fixed-train-format augmentation against the exact local incumbent.

Declare a four-candidate grid, select using validation, freeze selection on
disk, then score only the incumbent and best new candidate on test. Export the
selected checkpoint as-is: no refit on validation/test and no remote writes.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import shutil
import time
from collections import Counter

import numpy as np
import sklearn
import torch
from threadpoolctl import threadpool_limits

import preprocess
from pipeline.adapt_linear import restore
from pipeline.curate_extra import read_csv
from pipeline.curate_formats import stratum
from pipeline.data import load_labeled, load_splits, to_model_inputs
from pipeline.retrain_balanced import record_keys, save_predictions
from pipeline.tune_linear import ROOT, checkpoint_bundle, dump_json, fit, metrics, score_model, sha256, write_csv


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',default='data/curated/formats_20261204')
    parser.add_argument('--out',default='runs/linear_formats_20261204')
    args=parser.parse_args()
    out=ROOT/args.out; data=ROOT/args.data_dir
    if out.exists():
        raise FileExistsError(out)
    summary=json.loads((data/'summary.json').read_text())
    for p,digest in summary['provided_hashes'].items():
        assert sha256(ROOT/p)==digest,p
    splits=load_splits(str(ROOT/'data/splits'))
    assert {k:len(v) for k,v in splits.items()}=={'train':3357,'val':716,'test':727}
    original_keys=record_keys([e for xs in splits.values() for e in xs])
    original_quotas=Counter(stratum(e.url) for e in splits['train'])
    samples={}
    for ratio in summary['ratios']:
        path=data/f'extra_matched_{ratio}x.csv'
        assert sha256(path)==summary['outputs_sha256'][path.name]
        samples[ratio]=load_labeled([str(path)])
        assert len(samples[ratio])==len(splits['train'])*ratio
        assert Counter(stratum(e.url) for e in samples[ratio])=={k:n*ratio for k,n in original_quotas.items()}
        assert not record_keys(samples[ratio]) & original_keys
    incumbent_dir=ROOT/'runs/linear_adaptation_20261204/experiment/submission'
    names=['model.py','preprocess.py','model.pt']
    incumbent_manifest=json.loads((incumbent_dir/'manifest.json').read_text())
    for name in names:
        assert sha256(incumbent_dir/name)==incumbent_manifest['sha256'][name],f'Incumbent changed: {name}'
    out.mkdir(parents=True)
    backup=out/'previous_submission';backup.mkdir()
    for name in names:
        shutil.copy2(ROOT/name,backup/name)
    incumbent_config={'name':'incumbent_sample3_c100','C':100.,'shape_scale':.25,'nb_alpha':0.,'mode':'incumbent'}
    configs=[{'name':f'matched_{ratio}x_c{C:g}','ratio':ratio,'C':C,'shape_scale':scale,'nb_alpha':0.,'mode':'matched'}
             for ratio in summary['ratios'] for C,scale in [(100.,.25),(300.,.125)]]
    sources=['model.py','preprocess.py','pipeline/linear.py','pipeline/tune_linear.py','pipeline/curate_extra.py',
             'pipeline/curate_formats.py','pipeline/train_formats.py','pipeline/data.py','pipeline/retrain_balanced.py',
             'pipeline/adapt_linear.py','pipeline/weighted_linear.py','pipeline/scrape.py','pipeline/scrape_fox_live.py',
             'pipeline/collect_fox_archive.py','pipeline/audit_format_pages.py']
    protocol={'configs':configs,'incumbent':incumbent_config,'seed':42,'cpu_threads':1,
        'sampling':summary['sampling'],'stratum_definition':summary['stratum_definition'],
        'provided_hashes':summary['provided_hashes'],'data_dir':args.data_dir,'data_summary_sha256':sha256(data/'summary.json'),
        'selection':'Highest validation accuracy, then lowest validation log loss, then prefer incumbent',
        'test_finalists':'Exact incumbent and highest-validation new candidate only, after selection.json is saved',
        'test_used_for_selection':False,'fit_original_val_or_test':False,'memory_enabled':False,'nb_enabled':False,
        'holdout_caveat':'These fixed validation/test sets have been inspected in earlier rounds; they are not fresh independent holdouts.',
        'previous_submission_sha256':{n:sha256(backup/n) for n in names},
        'incumbent_bundle':str(incumbent_dir.relative_to(ROOT)),
        'incumbent_sha256':{n:sha256(incumbent_dir/n) for n in names},
        'source_sha256':{n:sha256(ROOT/n) for n in sources},
        'versions':{'python':platform.python_version(),'torch':torch.__version__,'sklearn':sklearn.__version__},
        'publication':'Local only; no GitHub/Hugging Face synchronization'}
    dump_json(out/'protocol.json',protocol)
    for n in sources:
        target=out/'experiment_source'/n;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/n,target)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    val_texts=to_model_inputs(splits['val'],preprocess)
    val_labels=np.array([e.label for e in splits['val']])
    results=[]
    with threadpool_limits(limits=1):
        model=restore(incumbent_dir)
        scores=score_model(model,val_texts)
        prior_path=incumbent_dir.parent/'candidates/sample_3_c100/val_predictions.csv'
        prior_scores=np.array([float(r['score_nbc']) for r in read_csv(prior_path)])
        np.testing.assert_array_equal(scores,prior_scores)
        m=metrics(val_labels,scores)
        assert int(np.sum((scores>0)==val_labels))==612
        results.append({**incumbent_config,'n_train_rows':13427,'fit_seconds':0.,**{'val_'+k:v for k,v in m.items()}})
        inc_candidate=out/'candidates'/incumbent_config['name']
        inc_candidate.mkdir(parents=True)
        for filename in names+['config.json']:
            shutil.copy2(incumbent_dir/filename,inc_candidate/filename)
        save_predictions(inc_candidate/'val_predictions.csv',splits['val'],scores)
        del model
        for config in configs:
            examples=splits['train']+samples[config['ratio']]
            texts=to_model_inputs(examples,preprocess);labels=np.array([e.label for e in examples])
            print(f'FIT {config["name"]} n={len(examples)}',flush=True)
            start=time.perf_counter();model=fit(config,texts,labels);elapsed=time.perf_counter()-start
            directory=out/'candidates'/config['name']
            checkpoint_bundle(model,config,directory)
            restored=restore(directory);scores=score_model(restored,val_texts)
            np.testing.assert_array_equal(scores,score_model(model,val_texts))
            m=metrics(val_labels,scores)
            results.append({**config,'n_train_rows':len(examples),'fit_seconds':elapsed,**{'val_'+k:v for k,v in m.items()}})
            save_predictions(directory/'val_predictions.csv',splits['val'],scores)
            dump_json(out/'validation_results.json',results)
            print(f'VAL {config["name"]} acc={m["accuracy"]:.6f} loss={m["log_loss"]:.6f} fit={elapsed:.1f}s',flush=True)
            del model,restored
        key=lambda r:(-r['val_accuracy'],r['val_log_loss'],r['mode']!='incumbent')
        winner=min(results,key=key);new_best=min(results[1:],key=key)
        dump_json(out/'selection.json',{'selected':winner,'best_new_candidate':new_best,'incumbent':results[0],
                                       'test_used_for_selection':False,'criterion':protocol['selection']})
        print(f'SELECTION LOCKED: {winner["name"]}',flush=True)
        # First access to test features/scores is below the frozen selection.
        test_texts=to_model_inputs(splits['test'],preprocess);test_labels=np.array([e.label for e in splits['test']])
        test_results=[]
        for row in [results[0],new_best]:
            directory=out/'candidates'/row['name'];model=restore(directory)
            scores=score_model(model,test_texts);m=metrics(test_labels,scores)
            test_results.append({'name':row['name'],**m})
            save_predictions(directory/'test_predictions.csv',splits['test'],scores)
            if row['mode']=='incumbent':
                assert int(np.sum((scores>0)==test_labels))==619
            print(f'TEST {row["name"]} acc={m["accuracy"]:.6f}',flush=True)
        dump_json(out/'test_results.json',test_results)
    submission=out/'submission';shutil.copytree(out/'candidates'/winner['name'],submission)
    for filename in ['val_predictions.csv','test_predictions.csv']:
        (submission/filename).unlink(missing_ok=True)
    training=out/'training_data';training.mkdir()
    if winner['mode']=='matched':
        selected_extras=samples[winner['ratio']]
        shutil.copy2(data/f'extra_matched_{winner["ratio"]}x.csv',training/'extra_used.csv')
        write_csv(training/'train_used.csv',[{'url':e.url,'label_id':e.label,'origin':'original_train' if i<len(splits['train']) else 'format_matched_extra'}
                  for i,e in enumerate(splits['train']+selected_extras)])
    else:
        for filename in ['extra_used.csv','train_used.csv']:
            shutil.copy2(incumbent_dir.parent/'training_data'/filename,training/filename)
    dump_json(submission/'manifest.json',{'selected':winner,'selected_by':protocol['selection'],
        'includes_original_val_or_test':False,'sha256':{n:sha256(submission/n) for n in names},
        'training_manifest_sha256':sha256(training/'train_used.csv')})
    for p,digest in protocol['provided_hashes'].items():
        assert sha256(ROOT/p)==digest
    print(f'DONE {submission}',flush=True)


if __name__=='__main__':
    main()
