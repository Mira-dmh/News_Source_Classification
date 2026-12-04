"""Tune the root linear classifier with fixed grouped folds and a held-out test.

Stage 1: C x shape_scale, NB disabled.
Stage 2: NB smoothing at the stage-1 winner's C and shape_scale, or a joint
grid with --nb-C and --nb-shape-scales.
Selection uses out-of-fold accuracy on original train+val ONLY. Original test
is evaluated only after the selection is written to disk. All IDF, known-word
and NB statistics are learned separately inside each training fold.

Run: python -m pipeline.tune_linear --out runs/linear_tuning_20261204
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import re
import shutil
import time
import warnings
from pathlib import Path

import numpy as np
import scipy
import sklearn
import torch
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

import model as submission_model
import preprocess
from pipeline.data import LABELS, load_splits, to_model_inputs
from pipeline.linear import fit_linear

ROOT = Path(__file__).resolve().parent.parent


def dump_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, rows):
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def config_name(C, scale, alpha):
    return f"c{C:g}_shape{scale:g}_nb{alpha:g}".replace(".", "p")


def make_model(config):
    return submission_model.HashedLinearClassifier(
        shape_scale=config["shape_scale"], nb_alpha=config["nb_alpha"], memory_size=0)


def score_model(model, texts, batch_size=256):
    scores = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            encoded = [model.encode(str(t)) for t in texts[start:start + batch_size]]
            logits = model(*model.collate(encoded)).cpu().numpy()
            scores.extend((logits[:, 1] - logits[:, 0]).tolist())
    return np.asarray(scores)


def metrics(labels, scores):
    pred = (scores > 0).astype(int)  # torch argmax chooses class 0 on an exact tie
    cm = confusion_matrix(labels, pred, labels=[0, 1])
    return {"accuracy": float(accuracy_score(labels, pred)),
            "log_loss": float(log_loss(labels, expit(scores), labels=[0, 1])),
            "fox_recall": float(cm[0, 0] / max(1, cm[0].sum())),
            "nbc_recall": float(cm[1, 1] / max(1, cm[1].sum())),
            "confusion_matrix": cm.tolist()}


def fit(config, texts, labels):
    torch.manual_seed(42)
    model = make_model(config)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        fit_linear(model, texts, labels, C=config["C"])
    return model


def ranking(result):
    # Accuracy is primary; loss breaks ties, followed by simpler configurations.
    return (-result["cv_accuracy"], result["cv_log_loss"],
            result["nb_alpha"] != 0, result["C"], abs(result["shape_scale"] - 1))


def run_candidate(config, texts, labels, folds, fold_ids, out, results):
    start = time.perf_counter()
    oof = np.full(len(texts), np.nan)
    fold_rows = []
    for k, (tr, va) in enumerate(folds):
        model = fit(config, texts[tr].tolist(), labels[tr])
        scores = score_model(model, texts[va].tolist())
        oof[va] = scores
        m = metrics(labels[va], scores)
        fold_rows.append({"candidate": config["name"], "fold": k,
                          "n_train": len(tr), "n_val": len(va),
                          **{a: b for a, b in m.items() if a != "confusion_matrix"}})
        print(f"{config['name']} fold {k + 1}/{len(folds)} "
              f"acc={m['accuracy']:.5f}", flush=True)
    if not np.isfinite(oof).all():
        raise RuntimeError("Some development examples lack an OOF prediction")
    m = metrics(labels, oof)
    result = {**config, "cv_accuracy": m["accuracy"], "cv_log_loss": m["log_loss"],
              "fold_mean_accuracy": float(np.mean([r["accuracy"] for r in fold_rows])),
              "fold_std_accuracy": float(np.std([r["accuracy"] for r in fold_rows])),
              "fox_recall": m["fox_recall"], "nbc_recall": m["nbc_recall"],
              "seconds": round(time.perf_counter() - start, 3)}
    results.append(result)
    write_csv(out / "candidates.csv", results)
    write_csv(out / "oof" / f"{config['name']}.csv",
              [{"dev_index": i, "fold": int(fold_ids[i]), "label": int(labels[i]),
                "score_nbc": float(s), "prediction": int(s > 0)} for i, s in enumerate(oof)])
    write_csv(out / "fold_metrics" / f"{config['name']}.csv", fold_rows)
    print(f"COMPLETE {config['name']}: OOF acc={m['accuracy']:.5f}, "
          f"loss={m['log_loss']:.5f}, {result['seconds']:.1f}s", flush=True)
    return result


def checkpoint_bundle(model, config, directory):
    directory.mkdir(parents=True, exist_ok=True)
    source = (ROOT / "model.py").read_text()
    new_config = {"shape_scale": config["shape_scale"], "nb_alpha": config["nb_alpha"]}
    new = "SUBMISSION_CONFIG: Dict[str, Any] = " + repr(new_config)
    source, replacements = re.subn(r"^SUBMISSION_CONFIG: Dict\[str, Any\] = .*$",
                                   lambda _: new, source, count=1, flags=re.MULTILINE)
    if replacements != 1:
        raise RuntimeError("Submission config marker changed; refuse an ambiguous export")
    (directory / "model.py").write_text(source)
    shutil.copy2(ROOT / "preprocess.py", directory / "preprocess.py")
    torch.save(model.state_dict(), directory / "model.pt")
    dump_json(directory / "config.json", config)
    # Strict round trip, unlike the official evaluator's permissive key filtering.
    restored = make_model(config)
    restored.load_state_dict(torch.load(directory / "model.pt", map_location="cpu", weights_only=True),
                             strict=True)
    return restored


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="runs/linear_tuning_20261204")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--C", nargs="+", type=float, default=[3, 10, 30, 100])
    p.add_argument("--shape-scales", nargs="+", type=float, default=[0.25, 0.5, 1.0])
    p.add_argument("--nb-alphas", nargs="+", type=float, default=[0.25, 1.0, 4.0])
    p.add_argument("--nb-C", nargs="+", type=float,
                   help="NB-specific C grid; defaults to the stage-1 winner")
    p.add_argument("--nb-shape-scales", nargs="+", type=float,
                   help="NB-specific scale grid; defaults to the stage-1 winner")
    p.add_argument("--reference-run", type=Path,
                   help="Prior run whose input hashes and exact fold assignments must match")
    args = p.parse_args()
    if 30 not in args.C or 1.0 not in args.shape_scales:
        p.error("Include C=30 and shape_scale=1 to reproduce the original baseline")
    for values in [args.C, args.shape_scales, args.nb_alphas,
                   args.nb_C or [], args.nb_shape_scales or []]:
        if any(not np.isfinite(x) or x <= 0 for x in values):
            p.error("All grid values must be finite and positive")
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=False)
    (out / "oof").mkdir()
    (out / "fold_metrics").mkdir()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    splits = load_splits(str(ROOT / "data/splits"))
    split_groups = {n: {ex.reduced for ex in examples} for n, examples in splits.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if split_groups[a] & split_groups[b]:
            raise RuntimeError(f"Reduced-headline overlap between {a} and {b}")
    dev = splits["train"] + splits["val"]
    texts = np.asarray(to_model_inputs(dev, preprocess), dtype=object)
    labels = np.asarray([ex.label for ex in dev])
    groups = np.asarray([ex.reduced for ex in dev])
    splitter = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    folds = list(splitter.split(texts, labels, groups))
    fold_ids = np.full(len(dev), -1, dtype=int)
    for k, (tr, va) in enumerate(folds):
        assert not set(groups[tr]) & set(groups[va])
        fold_ids[va] = k
    assert (fold_ids >= 0).all()
    write_csv(out / "development_folds.csv",
              [{"dev_index": i, "original_split": "train" if i < len(splits["train"]) else "val",
                "fold": int(fold_ids[i]), "label": ex.label, "url": ex.url,
                "reduced_headline": ex.reduced} for i, ex in enumerate(dev)])
    protocol = {"selection": "Highest pooled OOF accuracy; ties: OOF log loss, no NB, lower C, scale nearer 1",
                "development": "Original train+val; test excluded from all candidate selection",
                "n_development": len(dev), "n_test": len(splits["test"]),
                "folds": args.folds, "seed": args.seed, "memory_size": 0,
                "extra_training_data": [], "C": args.C, "shape_scales": args.shape_scales,
                "nb_alphas_stage2": args.nb_alphas,
                "nb_C_stage2": args.nb_C, "nb_shape_scales_stage2": args.nb_shape_scales,
                "split_sha256": {n: sha256(ROOT / "data/splits" / f"{n}.csv") for n in splits},
                "fold_manifest_sha256": sha256(out / "development_folds.csv"),
                "source_sha256": {n: sha256(ROOT / n) for n in
                                  ["model.py", "preprocess.py", "pipeline/linear.py", "pipeline/tune_linear.py"]},
                "versions": {"python": platform.python_version(), "torch": torch.__version__,
                             "numpy": np.__version__, "scipy": scipy.__version__,
                             "sklearn": sklearn.__version__}}
    previous = None
    if args.reference_run is not None:
        reference = ROOT / args.reference_run
        previous_protocol = json.loads((reference / "protocol.json").read_text())
        for key in ["split_sha256", "fold_manifest_sha256"]:
            if protocol[key] != previous_protocol[key]:
                raise RuntimeError(f"Reference run mismatch: {key}")
        previous = json.loads((reference / "selection.json").read_text())["selected"]
        if previous["nb_alpha"] != 0 or previous["C"] not in args.C or previous["shape_scale"] not in args.shape_scales:
            p.error("Include the prior non-NB winner in the stage-1 grid")
        protocol["reference_run"] = str(args.reference_run)
        protocol["reference_selection_sha256"] = sha256(reference / "selection.json")
        protocol["test_caveat"] = "This same test set was evaluated in the prior run; it is not a fresh independent test."
    dump_json(out / "protocol.json", protocol)
    for relative_path in protocol["source_sha256"]:
        target = out / "experiment_source" / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative_path, target)
    print(f"Protocol: {len(dev)} development links, {args.folds} fixed grouped folds; "
          f"{len(splits['test'])} test links excluded from candidate selection.", flush=True)
    results = []
    with threadpool_limits(limits=1):
        for C in args.C:
            for scale in args.shape_scales:
                config = {"name": config_name(C, scale, 0), "stage": "C_shape",
                          "C": C, "shape_scale": scale, "nb_alpha": 0.0}
                run_candidate(config, texts, labels, folds, fold_ids, out, results)
        stage1 = min(results, key=ranking)
        print(f"STAGE 1 WINNER: {stage1['name']}", flush=True)
        for C in args.nb_C or [stage1["C"]]:
            for scale in args.nb_shape_scales or [stage1["shape_scale"]]:
                for alpha in args.nb_alphas:
                    config = {"name": config_name(C, scale, alpha),
                              "stage": "NB", "C": C,
                              "shape_scale": scale, "nb_alpha": alpha}
                    run_candidate(config, texts, labels, folds, fold_ids, out, results)
        winner = min(results, key=ranking)
        nb_best = min([r for r in results if r["stage"] == "NB"], key=ranking)
        baseline = next(r for r in results if r["C"] == 30 and
                        r["shape_scale"] == 1 and r["nb_alpha"] == 0)
        # Freeze selection before reading test inputs or labels for evaluation.
        selection = {"baseline": baseline, "stage1_winner": stage1,
                     "nb_winner": nb_best, "selected": winner,
                     "test_used_for_selection": False}
        incumbent = None
        if previous is not None:
            incumbent = next(r for r in results if r["name"] == previous["name"])
            if incumbent["cv_accuracy"] != previous["cv_accuracy"]:
                raise RuntimeError("The previous winner's OOF accuracy did not reproduce")
            with (reference / "oof" / f"{incumbent['name']}.csv").open() as f:
                old_scores = np.asarray([float(row["score_nbc"]) for row in csv.DictReader(f)])
            with (out / "oof" / f"{incumbent['name']}.csv").open() as f:
                new_scores = np.asarray([float(row["score_nbc"]) for row in csv.DictReader(f)])
            np.testing.assert_allclose(new_scores, old_scores, rtol=0, atol=0)
            selection["previous_winner_reproduced"] = incumbent
            selection["previous_oof_scores_identical"] = True
            selection["test_caveat"] = protocol["test_caveat"]
        dump_json(out / "selection.json", selection)
        print(f"SELECTION LOCKED: {winner['name']}; evaluating test now.", flush=True)

        test_texts = to_model_inputs(splits["test"], preprocess)
        test_labels = np.asarray([ex.label for ex in splits["test"]])
        test_results = []
        finalists = {r["name"]: r for r in [baseline, stage1, nb_best, winner]}
        if incumbent is not None:
            finalists[incumbent["name"]] = incumbent
        for config in finalists.values():
            model = fit(config, texts.tolist(), labels)
            directory = out / "evaluation_models" / config["name"]
            restored = checkpoint_bundle(model, config, directory)
            scores = score_model(restored, test_texts)
            np.testing.assert_allclose(scores, score_model(model, test_texts), rtol=0, atol=0)
            m = metrics(test_labels, scores)
            test_results.append({"name": config["name"], "n_train": len(dev),
                                 "n_test": len(test_texts), **m})
            write_csv(directory / "test_predictions.csv",
                      [{"url": ex.url, "label": ex.label, "prediction": int(s > 0),
                        "score_nbc": float(s)} for ex, s in zip(splits["test"], scores)])
            print(f"TEST {config['name']}: {m['accuracy']:.5f}", flush=True)
        dump_json(out / "heldout_test.json", test_results)

        # Refit the preselected configuration on all provided data for submission.
        all_examples = dev + splits["test"]
        all_texts = to_model_inputs(all_examples, preprocess)
        all_labels = np.asarray([ex.label for ex in all_examples])
        final_model = fit(winner, all_texts, all_labels)
        final_dir = out / "submission"
        checkpoint_bundle(final_model, winner, final_dir)
        probe = test_texts[:256]
        started = time.perf_counter()
        for i in range(0, len(probe), 32):
            final_model.predict(probe[i:i + 32])
        elapsed = time.perf_counter() - started
        dump_json(final_dir / "manifest.json", {
            "selected_by": "development OOF accuracy, before test evaluation",
            "config": winner, "n_training_examples": len(all_examples),
            "warning": "Full-data weights include original test links; use evaluation_models for held-out metrics.",
            "memory_enabled": False, "checkpoint_mib": (final_dir / "model.pt").stat().st_size / 2**20,
            "timing_examples": len(probe), "cpu_ms_per_example": elapsed / len(probe) * 1000,
            "sha256": {n: sha256(final_dir / n) for n in ["model.py", "preprocess.py", "model.pt"]}})
    print(f"DONE: best submission in {final_dir}", flush=True)


if __name__ == "__main__":
    main()
