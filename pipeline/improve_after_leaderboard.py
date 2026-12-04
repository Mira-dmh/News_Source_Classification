"""A fixed four-candidate character-feature experiment on unchanged holdouts.

Select with validation only; freeze the choice before scoring the best new
candidate on test. Preserve the uploaded checkpoint. No remote writes.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
import warnings

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import preprocess
from pipeline.adapt_linear import restore
from pipeline.char_linear import CharLinearClassifier
from pipeline.data import load_labeled, load_splits, to_model_inputs
from pipeline.linear import design_matrix, fit_linear
from pipeline.retrain_balanced import record_keys, save_predictions
from pipeline.tune_linear import ROOT, dump_json, metrics, score_model, sha256


def fit_character(model, texts, labels, C):
    # Reuse the exact existing word/shape statistics and transform. The first
    # fit initializes train-only IDF/vocabulary; the joint fit replaces weights.
    encoded = fit_linear(model, texts, labels, C=C)
    X_word = design_matrix(model, encoded)
    df = np.bincount(np.fromiter((i for e in encoded for i in e[4]), dtype=np.int64),
                     minlength=model.char_buckets)
    idf = np.log((1 + len(encoded)) / (1 + df)) + 1.
    idf[df == 0] = 0.
    model.char_idf.copy_(torch.from_numpy(idf).float())
    idf = model.char_idf.double().numpy()
    rows, cols, values = [], [], []
    for r, e in enumerate(encoded):
        ids, tf = e[4:]
        w = np.asarray(tf) * idf[ids]
        w /= max(float(np.linalg.norm(w)), 1e-12)
        rows.extend([r] * len(ids)); cols.extend(ids)
        values.extend(w * model.char_scale)
    X_char = sp.csr_matrix((values, (rows, cols)), shape=(len(encoded), model.char_buckets))
    X = sp.hstack([X_word, X_char], format="csr")
    used = np.unique(X.indices)
    clf = LogisticRegression(C=C, max_iter=10000).fit(X[:, used], labels)
    weights = np.zeros(X.shape[1])
    weights[used] = clf.coef_[0]
    n = model.num_buckets
    cut = n + model.num_shape_features
    with torch.no_grad():
        model.ngram_weight.weight[:, 0] = torch.from_numpy(weights[:n]).float()
        model.shape_weight.weight[:, 0] = torch.from_numpy(weights[n:cut] * model.shape_scale).float()
        model.char_weight.weight[:, 0] = torch.from_numpy(weights[cut:] * model.char_scale).float()
        model.bias.fill_(float(clf.intercept_[0]))
    # Differential check on ALL training scores, including normalization,
    # hashing collisions, and the folded shape/character scales.
    np.testing.assert_allclose(score_model(model, texts), clf.decision_function(X[:, used]),
                               rtol=3e-5, atol=3e-5)
    return {"word_columns": int(np.unique(X_word.indices).size),
            "char_columns": int(np.unique(X_char.indices).size), "iterations": int(clf.n_iter_[0])}


def export_character(model, config, directory):
    directory.mkdir(parents=True, exist_ok=False)
    base_source = (ROOT / "model.py").read_text().split("\nARCHITECTURES =", 1)[0]
    char_source = (ROOT / "pipeline/char_linear.py").read_text().split("# STANDALONE_CLASS\n", 1)[1]
    settings = {k: config[k] for k in ["shape_scale", "nb_alpha", "char_scale"]}
    source = base_source + "\n\n" + char_source + "\nSUBMISSION_CONFIG = " + repr(settings)
    source += "\n\nclass Model(CharLinearClassifier):\n    def __init__(self):\n        super().__init__(**SUBMISSION_CONFIG)\n"
    (directory / "model.py").write_text(source)
    shutil.copy2(ROOT / "preprocess.py", directory / "preprocess.py")
    torch.save(model.state_dict(), directory / "model.pt")
    dump_json(directory / "config.json", config)
    return restore(directory)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="runs/leaderboard_gap_20261204/improvement")
    args = p.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    splits = load_splits(str(ROOT / "data/splits"))
    incumbent_dir = ROOT / "runs/linear_formats_20261204/submission"
    prior = json.loads((incumbent_dir / "manifest.json").read_text())
    for f, digest in prior["sha256"].items():
        assert sha256(incumbent_dir / f) == digest
    extra_path = ROOT / "data/curated/formats_20261204/extra_matched_1x.csv"
    extra = load_labeled([str(extra_path)])
    assert len(extra) == len(splits["train"]) == 3357
    assert not record_keys(extra) & record_keys([e for xs in splits.values() for e in xs])
    train = splits["train"] + extra
    texts = to_model_inputs(train, preprocess)
    labels = np.array([e.label for e in train])
    val_texts = to_model_inputs(splits["val"], preprocess)
    val_labels = np.array([e.label for e in splits["val"]])
    configs = [{"name": f"char_c{C:g}_scale{scale:g}".replace(".", "p"),
                "C": C, "shape_scale": .25, "nb_alpha": 0., "char_scale": scale}
               for C in [30., 100.] for scale in [.25, .5]]
    fixed = {f: sha256(ROOT / f) for f in ["url_train.csv", "data/splits/train.csv",
              "data/splits/val.csv", "data/splits/test.csv"]}
    names = ["model.py", "preprocess.py", "model.pt"]
    root_before = {f: sha256(ROOT / f) for f in names}
    sources = ["model.py", "preprocess.py", "pipeline/char_linear.py",
               "pipeline/improve_after_leaderboard.py", "pipeline/linear.py"]
    protocol = {"grid": configs, "selection": "Validation accuracy, then log loss; prefer incumbent on exact ties",
        "test_used_for_selection": False, "training_rows": len(train), "provided_hashes": fixed,
        "extra_sha256": sha256(extra_path), "incumbent_sha256": prior["sha256"],
        "source_sha256": {f: sha256(ROOT / f) for f in sources},
        "note": "All candidates are memory-free. Test is only evaluated after writing selection.json."}
    dump_json(out / "protocol.json", protocol)
    for f in sources:
        dest = out / "experiment_source" / f
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, dest)
    shutil.copytree(incumbent_dir, out / "previous_submission")
    results = []
    base = restore(incumbent_dir)
    scores = score_model(base, val_texts)
    assert int(((scores > 0) == val_labels).sum()) == 619
    results.append({"name": "incumbent", **metrics(val_labels, scores)})
    with threadpool_limits(limits=1):
        for config in configs:
            print("FIT " + config["name"], flush=True)
            torch.manual_seed(42)
            model = CharLinearClassifier(shape_scale=config["shape_scale"], char_scale=config["char_scale"])
            start = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                details = fit_character(model, texts, labels, config["C"])
            directory = out / "candidates" / config["name"]
            restored = export_character(model, config, directory)
            scores = score_model(restored, val_texts)
            np.testing.assert_array_equal(scores, score_model(model, val_texts))
            # Empty/OOV/repeated-token serving, batching and output cardinality.
            probe = ["", "x", "entirelynovelwordzzq", "the the the", "senate bill"]
            assert restored.predict(probe) == [restored.predict([t])[0] for t in probe]
            assert len(restored.predict(probe)) == len(probe)
            result = {**config, **metrics(val_labels, scores), **details,
                      "fit_seconds": time.perf_counter() - start}
            results.append(result)
            save_predictions(directory / "val_predictions.csv", splits["val"], scores)
            dump_json(out / "validation_results.json", results)
            print(f"VAL {config['name']}: {result['accuracy']:.6f}, loss={result['log_loss']:.6f}", flush=True)
    key = lambda r: (-r["accuracy"], r["log_loss"], r["name"] != "incumbent")
    selected = min(results, key=key)
    best_new = min(results[1:], key=key)
    dump_json(out / "selection.json", {"selected": selected, "best_new": best_new,
        "test_used_for_selection": False, "criterion": protocol["selection"]})
    print("SELECTION LOCKED: " + selected["name"], flush=True)
    # First test feature/scoring access in this experiment.
    test_texts = to_model_inputs(splits["test"], preprocess)
    test_labels = np.array([e.label for e in splits["test"]])
    test_results = []
    for name, directory in [("incumbent", incumbent_dir), (best_new["name"], out / "candidates" / best_new["name"])]:
        model = restore(directory)
        start = time.perf_counter()
        scores = score_model(model, test_texts)
        m = metrics(test_labels, scores)
        test_results.append({"name": name, **m, "inference_seconds": time.perf_counter() - start})
        save_predictions(out / (name + "_test_predictions.csv"), splits["test"], scores)
        print(f"TEST {name}: {m['accuracy']:.6f}", flush=True)
    dump_json(out / "test_results.json", test_results)
    directory = incumbent_dir if selected["name"] == "incumbent" else out / "candidates" / selected["name"]
    shutil.copytree(directory, out / "submission")
    (out / "submission/val_predictions.csv").unlink(missing_ok=True)
    dump_json(out / "submission/manifest.json", {"selected": selected,
        "sha256": {f: sha256(out / "submission" / f) for f in names},
        "includes_original_val_or_test": False, "test_used_for_selection": False,
        "online_score": None})
    assert fixed == {f: sha256(ROOT / f) for f in fixed}
    assert root_before == {f: sha256(ROOT / f) for f in names}
    print("DONE: root checkpoint preserved; candidate bundle is local only.", flush=True)


if __name__ == "__main__":
    main()
