"""Compare previous linear configurations with/without cleaned balanced extras.

Only the original train split and (for augmented candidates) balanced extra data
are fitted. Original val/test stay untouched. Select on validation accuracy, then
validation log loss, then the previous C=100 configuration and fewer train rows.
Freeze selection before scoring test. Export the selected evaluated checkpoint
without fitting on validation or test data.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import platform
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np
import scipy
import sklearn
import torch
from threadpoolctl import threadpool_limits

import preprocess
from pipeline.curate_extra import canonical_url, article_id, input_fields, duplicate_keys
from pipeline.data import LABELS, load_labeled, load_splits, to_model_inputs
from pipeline.tune_linear import ROOT, checkpoint_bundle, dump_json, fit, metrics, score_model, sha256, write_csv


def record_keys(examples):
    keys = set()
    for ex in examples:
        url = canonical_url(ex.url)[0]
        keys.update(duplicate_keys({"url": url, "article_id": article_id(url),
                                    "input_key": input_fields(url)[2]}))
    return keys


def save_predictions(path, examples, scores):
    write_csv(path, [{"url": ex.url, "label": ex.label, "prediction": int(score > 0),
                     "score_nbc": float(score)} for ex, score in zip(examples, scores)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="runs/linear_balanced_20261204")
    parser.add_argument("--data-dir", default="data/curated/extra_20261204_final")
    parser.add_argument("--extra-C", nargs="+", type=float, default=[])
    parser.add_argument("--extra-shape-scales", nargs="+", type=float, default=[])
    parser.add_argument("--reference-run", help="Reuse verified prior candidate fits rather than repeating them")
    args = parser.parse_args()
    if bool(args.extra_C) != bool(args.extra_shape_scales):
        parser.error("Supply both --extra-C and --extra-shape-scales")
    if any(not np.isfinite(x) or x <= 0 for x in args.extra_C + args.extra_shape_scales):
        parser.error("Grid values must be finite and positive")
    out = ROOT / args.out
    if out.exists():
        raise FileExistsError(out)
    data_dir = ROOT / args.data_dir
    data_summary = json.loads((data_dir / "summary.json").read_text())
    extra_csv = data_dir / "extra_balanced.csv"
    assert sha256(extra_csv) == data_summary["outputs_sha256"]["extra_balanced.csv"]
    for name, digest in data_summary["provided_hashes"].items():
        assert sha256(ROOT / name) == digest, name
    splits = load_splits(str(ROOT / "data/splits"))
    assert {k: len(v) for k, v in splits.items()} == {"train": 3357, "val": 716, "test": 727}
    extra = load_labeled([str(extra_csv)])
    assert len(extra) == 84402
    assert Counter(ex.label for ex in extra) == {0: 42201, 1: 42201}
    with extra_csv.open() as stream:
        declared = list(csv.DictReader(stream))
    assert [(r["url"], int(r["label_id"]), r["label"]) for r in declared] == [
        (ex.url, ex.label, LABELS[ex.label]) for ex in extra]
    del declared
    original = [ex for examples in splits.values() for ex in examples]
    assert not record_keys(extra) & record_keys(original)
    assert len({input_fields(ex.url)[2] for ex in extra}) == len(extra)

    candidates = [
        {"name": "previous_c100_original", "C": 100.0, "shape_scale": 0.25, "nb_alpha": 0.0, "extra": False},
        {"name": "round2_c300_original", "C": 300.0, "shape_scale": 0.125, "nb_alpha": 0.0, "extra": False},
        {"name": "previous_c100_balanced", "C": 100.0, "shape_scale": 0.25, "nb_alpha": 0.0, "extra": True},
        {"name": "round2_c300_balanced", "C": 300.0, "shape_scale": 0.125, "nb_alpha": 0.0, "extra": True},
    ]
    for C in args.extra_C:
        for scale in args.extra_shape_scales:
            if any(c["C"] == C and c["shape_scale"] == scale and c["extra"] for c in candidates):
                continue
            name = f"balanced_c{C:g}_shape{scale:g}".replace(".", "p")
            candidates.append({"name": name, "C": C, "shape_scale": scale, "nb_alpha": 0.0, "extra": True})
    out.mkdir(parents=True)
    backup = out / "previous_local_submission"
    backup.mkdir()
    for name in ["model.py", "preprocess.py", "model.pt"]:
        shutil.copy2(ROOT / name, backup / name)
    source_names = ["model.py", "preprocess.py", "pipeline/data.py", "pipeline/linear.py",
                    "pipeline/curate_extra.py", "pipeline/tune_linear.py", "pipeline/retrain_balanced.py"]
    protocol = {
        "candidates": candidates,
        "selection": "Validation accuracy, then validation log loss, then C=100, then fewer training examples",
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "split_sha256": {k: sha256(ROOT / "data/splits" / f"{k}.csv") for k in splits},
        "extra_csv": str(extra_csv.relative_to(ROOT)), "extra_csv_sha256": sha256(extra_csv),
        "n_extra": len(extra), "extra_by_label": dict(Counter(LABELS[ex.label] for ex in extra)),
        "extra_overlap_with_provided": 0, "extra_duplicate_model_inputs": 0,
        "memory_enabled": False, "nb_enabled": False, "seed": 42, "cpu_threads": 1,
        "baseline_comparison": "Refit both previous configurations on original train only; previous full-data weights are not evaluated",
        "holdout_caveat": "Validation and test were inspected in earlier experiments; they are reused fixed holdouts, not fresh independent data",
        "submission_training": "Export selected evaluation checkpoint as-is; never fit original validation/test",
        "source_sha256": {name: sha256(ROOT / name) for name in source_names},
        "previous_local_submission_sha256": {name: sha256(backup / name) for name in ["model.py", "preprocess.py", "model.pt"]},
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
                     "scipy": scipy.__version__, "sklearn": sklearn.__version__},
        "publication": "Local only; no GitHub synchronization",
    }
    reference_results = {}
    if args.reference_run:
        reference = ROOT / args.reference_run
        prior_protocol = json.loads((reference / "protocol.json").read_text())
        for name in ["split_sha256", "extra_csv_sha256", "seed", "cpu_threads"]:
            assert protocol[name] == prior_protocol[name], name
        for name in ["model.py", "preprocess.py", "pipeline/linear.py", "pipeline/data.py", "pipeline/tune_linear.py"]:
            assert protocol["source_sha256"][name] == prior_protocol["source_sha256"][name], name
        reference_results = {r["name"]: r for r in json.loads((reference / "validation_results.json").read_text())}
        protocol["reference_run"] = args.reference_run
        protocol["reference_protocol_sha256"] = sha256(reference / "protocol.json")
        protocol["followup_reason"] = "Lower validation accuracy and higher validation log loss with old C values after augmentation; test scores do not set the new grid"
        protocol["extra_C_grid"] = args.extra_C
        protocol["extra_shape_grid"] = args.extra_shape_scales
    dump_json(out / "protocol.json", protocol)
    for name in source_names:
        target = out / "experiment_source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, target)
    augmented = splits["train"] + extra
    write_csv(out / "augmented_train_manifest.csv", [
        {"url": ex.url, "label": LABELS[ex.label], "label_id": ex.label,
         "origin": "original_train" if i < len(splits["train"]) else "balanced_extra"}
        for i, ex in enumerate(augmented)])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    val_texts = to_model_inputs(splits["val"], preprocess)
    val_labels = np.asarray([ex.label for ex in splits["val"]])
    original_texts = to_model_inputs(splits["train"], preprocess)
    augmented_texts = original_texts + to_model_inputs(extra, preprocess)
    labels = {False: np.asarray([ex.label for ex in splits["train"]]),
              True: np.asarray([ex.label for ex in augmented])}
    texts = {False: original_texts, True: augmented_texts}
    results = []
    print("Data verified: original train=3357; augmented train=87759; val=716; test=727", flush=True)
    with threadpool_limits(limits=1):
        for config in candidates:
            start = time.perf_counter()
            if config["name"] in reference_results:
                previous = reference_results[config["name"]]
                assert all(previous[key] == value for key, value in config.items())
                prior_directory = reference / "candidates" / config["name"]
                directory = out / "candidates" / config["name"]
                directory.mkdir(parents=True)
                for name in ["model.py", "preprocess.py", "model.pt", "config.json", "validation.json", "val_predictions.csv"]:
                    shutil.copy2(prior_directory / name, directory / name)
                    assert sha256(prior_directory / name) == sha256(directory / name)
                with (directory / "val_predictions.csv").open() as stream:
                    predictions = list(csv.DictReader(stream))
                assert [(r["url"], int(r["label"])) for r in predictions] == [(ex.url, ex.label) for ex in splits["val"]]
                m = metrics(val_labels, np.asarray([float(r["score_nbc"]) for r in predictions]))
                assert m["accuracy"] == previous["val_accuracy"] and m["log_loss"] == previous["val_log_loss"]
                results.append(previous)
                dump_json(out / "validation_results.json", results)
                print(f"REUSE {config['name']}: val_accuracy={m['accuracy']:.6f}", flush=True)
                continue
            print(f"FIT {config['name']} n_train={len(texts[config['extra']])}", flush=True)
            fitted = fit(config, texts[config["extra"]], labels[config["extra"]])
            fit_seconds = time.perf_counter() - start
            directory = out / "candidates" / config["name"]
            restored = checkpoint_bundle(fitted, config, directory)
            scores = score_model(restored, val_texts)
            np.testing.assert_allclose(scores, score_model(fitted, val_texts), rtol=0, atol=0)
            m = metrics(val_labels, scores)
            result = {**config, "n_train": len(texts[config["extra"]]), "n_val": len(val_texts),
                      "fit_seconds": fit_seconds, **{"val_"+key: value for key, value in m.items()}}
            results.append(result)
            save_predictions(directory / "val_predictions.csv", splits["val"], scores)
            dump_json(directory / "validation.json", result)
            dump_json(out / "validation_results.json", results)
            print(f"VAL {config['name']}: accuracy={m['accuracy']:.6f} loss={m['log_loss']:.6f} fit={fit_seconds:.1f}s", flush=True)
            del fitted, restored
        winner = min(results, key=lambda r: (-r["val_accuracy"], r["val_log_loss"], r["C"] != 100, r["n_train"]))
        selection = {"selected": winner, "test_used_for_selection": False,
                     "selection_rule": protocol["selection"], "all_candidates": results}
        dump_json(out / "selection.json", selection)
        print(f"SELECTION LOCKED: {winner['name']}", flush=True)
        test_texts = to_model_inputs(splits["test"], preprocess)
        test_labels = np.asarray([ex.label for ex in splits["test"]])
        test_results = []
        for config in candidates:
            directory = out / "candidates" / config["name"]
            spec = importlib.util.spec_from_file_location("evaluated_submission", directory / "model.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            restored = module.Model()
            restored.load_state_dict(torch.load(directory / "model.pt", map_location="cpu", weights_only=True), strict=True)
            scores = score_model(restored, test_texts)
            m = metrics(test_labels, scores)
            result = {"name": config["name"], "n_train": len(texts[config["extra"]]),
                      "n_test": len(test_texts), **m}
            test_results.append(result)
            save_predictions(directory / "test_predictions.csv", splits["test"], scores)
            print(f"TEST {config['name']}: accuracy={m['accuracy']:.6f} loss={m['log_loss']:.6f}", flush=True)
            del restored
        dump_json(out / "test_results.json", test_results)
        submission = out / "submission"
        submission.mkdir()
        for name in ["model.py", "preprocess.py", "model.pt", "config.json"]:
            shutil.copy2(out / "candidates" / winner["name"] / name, submission / name)
        dump_json(submission / "manifest.json", {
            "config": winner, "selected_by": protocol["selection"],
            "n_training_examples": winner["n_train"], "includes_original_val_or_test": False,
            "checkpoint_mib": (submission / "model.pt").stat().st_size / 2**20,
            "sha256": {name: sha256(submission / name) for name in ["model.py", "preprocess.py", "model.pt"]},
            "warning": "No full-data refit; these exact weights generated the reported validation and test results",
        })
    for name, digest in protocol["split_sha256"].items():
        assert sha256(ROOT / "data/splits" / f"{name}.csv") == digest
    print(f"DONE: selected checkpoint in {submission}", flush=True)


if __name__ == "__main__":
    main()
