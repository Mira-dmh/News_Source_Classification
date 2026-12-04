"""Validation-selected adaptation with fixed original validation and test files.

Compare a small nested extra-data sample, normalized domain loss weights, and
independent controls for IDF / last-word vocabulary statistics. No test scoring
occurs until selection.json has been written. No original split is rewritten.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import random
import shutil
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

import preprocess
from pipeline.data import load_labeled, load_splits, to_model_inputs
from pipeline.retrain_balanced import record_keys, save_predictions
from pipeline.tune_linear import ROOT, checkpoint_bundle, dump_json, make_model, metrics, score_model, sha256, write_csv
from pipeline.weighted_linear import fit_weighted


def restore(directory):
    spec = importlib.util.spec_from_file_location("adaptation_submission", directory / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.Model()
    model.load_state_dict(torch.load(directory / "model.pt", map_location="cpu", weights_only=True), strict=True)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="runs/linear_adaptation_20261204/experiment")
    args = parser.parse_args()
    out = ROOT / args.out
    if out.exists():
        raise FileExistsError(out)
    reference = ROOT / "runs/linear_balanced_regularized_20261204"
    prior = json.loads((reference / "protocol.json").read_text())
    extra_csv = ROOT / prior["extra_csv"]
    assert sha256(extra_csv) == prior["extra_csv_sha256"]
    for split, digest in prior["split_sha256"].items():
        assert sha256(ROOT / "data/splits" / f"{split}.csv") == digest
    splits = load_splits(str(ROOT / "data/splits"))
    extra = load_labeled([str(extra_csv)])
    assert len(extra) == 84402 and len(splits["train"]) == 3357
    assert not record_keys(extra) & record_keys([e for xs in splits.values() for e in xs])
    out.mkdir(parents=True)
    backup = out / "previous_submission"
    backup.mkdir()
    for name in ["model.py", "preprocess.py", "model.pt"]:
        shutil.copy2(ROOT / name, backup / name)
    rng = random.Random(42)
    shuffled = []
    for label in [0, 1]:
        ids = [i for i, ex in enumerate(extra) if ex.label == label]
        rng.shuffle(ids)
        shuffled.append(ids)
    sample_indices = {}
    for ratio in [.5, 1., 3.]:
        n = int(len(splits["train"])*ratio/2)
        sample_indices[ratio] = sorted(shuffled[0][:n] + shuffled[1][:n])
    sample_sets = {ratio: set(ids) for ratio, ids in sample_indices.items()}
    write_csv(out / "extra_sample_manifest.csv", [
        {"url": ex.url, "label": ex.label, "extra_index": i,
         "sample_half": int(i in sample_sets[.5]),
         "sample_one": int(i in sample_sets[1.]),
         "sample_three": int(i in sample_sets[3.])} for i, ex in enumerate(extra)])
    configs = [{"name": "baseline_reproduced", "mode": "baseline", "C": 300., "shape_scale": .125, "nb_alpha": 0.}]
    for ratio in [.5, 1., 3.]:
        for C, scale in [(100., .25), (300., .125)]:
            configs.append({"name": f"sample_{ratio:g}_c{C:g}".replace('.', 'p'), "mode": "sample",
                            "ratio": ratio, "C": C, "shape_scale": scale, "nb_alpha": 0.})
    for mass in [.25, 1., 3.]:
        for C, scale in [(100., .25), (300., .125)]:
            configs.append({"name": f"weighted_{mass:g}_c{C:g}".replace('.', 'p'), "mode": "weighted_anchor",
                            "mass_ratio": mass, "C": C, "shape_scale": scale, "nb_alpha": 0.})
    for mode in ["loss_only", "weighted_all_vocab", "frozen_statistics"]:
        configs.append({"name": f"ablation_{mode}", "mode": mode, "mass_ratio": 1.,
                        "C": 300., "shape_scale": .125, "nb_alpha": 0.})
    sources = ["model.py", "preprocess.py", "pipeline/linear.py", "pipeline/weighted_linear.py",
               "pipeline/data.py", "pipeline/curate_extra.py", "pipeline/tune_linear.py",
               "pipeline/retrain_balanced.py", "pipeline/adapt_linear.py"]
    protocol = {"configs": configs, "seed": 42, "split_sha256": prior["split_sha256"],
                "extra_csv": prior["extra_csv"], "extra_csv_sha256": prior["extra_csv_sha256"],
                "baseline": "C=300, shape=0.125; original train only",
                "selection": "highest val accuracy, then lowest val log loss, then prefer baseline",
                "sample_design": "Nested per-class shuffled samples: 1678, 3356, 10070 extra rows",
                "loss_weight_formula": "original=1/(1+mass_ratio); extra=mass_ratio*n_original/(n_extra*(1+mass_ratio)); total loss mass fixed to n_original",
                "weighted_anchor": "weighted IDF with loss weights; complete-word vocabulary uses original train only",
                "frozen_statistics": "IDF and complete-word vocabulary use original train only; loss is weighted across all rows",
                "loss_only": "weighted loss, unweighted pooled IDF and complete-word vocabulary",
                "weighted_all_vocab": "weighted loss/IDF; complete-word vocabulary uses all training rows",
                "val_n": len(splits["val"]), "test_n": len(splits["test"]),
                "previous_full_data_weights": "Backed up; not used for validation/test scoring",
                "holdout_caveat": prior["holdout_caveat"], "memory_enabled": False, "nb_enabled": False,
                "test_used_for_selection": False, "publication": "Local only",
                "source_sha256": {n: sha256(ROOT / n) for n in sources},
                "previous_submission_sha256": {n: sha256(backup/n) for n in ["model.py", "preprocess.py", "model.pt"]}}
    dump_json(out / "protocol.json", protocol)
    for name in sources:
        target = out / "experiment_source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/name, target)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    core_texts = to_model_inputs(splits["train"], preprocess)
    extra_texts = to_model_inputs(extra, preprocess)
    all_texts = core_texts+extra_texts
    core_labels = np.asarray([e.label for e in splits["train"]])
    extra_labels = np.asarray([e.label for e in extra])
    all_labels = np.concatenate([core_labels, extra_labels])
    val_texts = to_model_inputs(splits["val"], preprocess)
    val_labels = np.asarray([e.label for e in splits["val"]])
    results = []
    with threadpool_limits(limits=1):
        for config in configs:
            mode = config["mode"]
            options = {}
            if mode == "baseline":
                texts, labels = core_texts, core_labels
            elif mode == "sample":
                ids = sample_indices[config["ratio"]]
                texts = core_texts + [extra_texts[i] for i in ids]
                labels = np.concatenate([core_labels, extra_labels[ids]])
            else:
                texts, labels = all_texts, all_labels
                ratio = config["mass_ratio"]
                weights = np.concatenate([np.full(len(core_texts), 1/(1+ratio)),
                    np.full(len(extra_texts), ratio*len(core_texts)/(len(extra_texts)*(1+ratio)))])
                np.testing.assert_allclose(weights.sum(), len(core_texts))
                options["sample_weight"] = weights
                if mode in ["weighted_anchor", "weighted_all_vocab"]:
                    options["statistics_weight"] = weights
                if mode in ["weighted_anchor", "frozen_statistics"]:
                    options["vocabulary_texts"] = core_texts
                if mode == "frozen_statistics":
                    options["statistics_texts"] = core_texts
            print(f"FIT {config['name']} rows={len(texts)}", flush=True)
            start = time.perf_counter()
            fitted = make_model(config)
            with warnings.catch_warnings():
                warnings.simplefilter('error', ConvergenceWarning)
                details = fit_weighted(fitted, texts, labels, C=config["C"], **options)
            fit_seconds = time.perf_counter()-start
            directory = out / "candidates" / config["name"]
            checkpoint_bundle(fitted, config, directory)
            restored = restore(directory)
            scores = score_model(restored, val_texts)
            np.testing.assert_array_equal(scores, score_model(fitted, val_texts))
            if mode == "baseline":
                with (reference / "candidates/round2_c300_original/val_predictions.csv").open() as stream:
                    previous_scores = np.array([float(r['score_nbc']) for r in csv.DictReader(stream)])
                np.testing.assert_array_equal(scores, previous_scores)
            m = metrics(val_labels, scores)
            row = {**config, "n_train_rows": len(texts), "fit_seconds": fit_seconds, **details,
                   **{"val_"+key: value for key,value in m.items()}}
            results.append(row)
            dump_json(out / "validation_results.json", results)
            save_predictions(directory / "val_predictions.csv", splits["val"], scores)
            print(f"VAL {config['name']} acc={m['accuracy']:.6f} loss={m['log_loss']:.6f} fit={fit_seconds:.1f}s", flush=True)
            del fitted, restored
        winner = min(results,key=lambda r:(-r['val_accuracy'],r['val_log_loss'],r['mode']!='baseline'))
        baseline = results[0]
        families = {mode: min([r for r in results if r['mode']==mode],key=lambda r:(-r['val_accuracy'],r['val_log_loss'])) for mode in {r['mode'] for r in results}}
        dump_json(out / "selection.json", {"selected": winner, "baseline": baseline,
                  "best_by_family": families, "test_used_for_selection": False})
        print(f"SELECTION LOCKED: {winner['name']}", flush=True)
        # Only baseline, winner, and family finalists are scored on test.
        finalists = {r['name']:r for r in [baseline,winner,*families.values()]}
        test_texts = to_model_inputs(splits['test'],preprocess)
        test_labels = np.array([e.label for e in splits['test']])
        test_results=[]
        for row in finalists.values():
            directory = out/'candidates'/row['name']
            fitted = restore(directory)
            scores = score_model(fitted,test_texts)
            m=metrics(test_labels,scores)
            test_results.append({'name':row['name'],**m})
            save_predictions(directory/'test_predictions.csv',splits['test'],scores)
            print(f"TEST {row['name']} acc={m['accuracy']:.6f}",flush=True)
        dump_json(out/'test_results.json',test_results)
        submission=out/'submission';submission.mkdir()
        for name in ['model.py','preprocess.py','model.pt','config.json']:
            shutil.copy2(out/'candidates'/winner['name']/name,submission/name)
        dump_json(submission/'manifest.json',{'config':winner,'includes_original_val_or_test':False,
          'selected_by':protocol['selection'],'sha256':{n:sha256(submission/n) for n in ['model.py','preprocess.py','model.pt']}})
    for split,digest in protocol['split_sha256'].items():
        assert sha256(ROOT/'data/splits'/f'{split}.csv')==digest
    print(f'DONE {submission}',flush=True)


if __name__=='__main__':
    main()
