"""Explain the historical lookup model versus the current unseen-headline model.

The historical final checkpoint has seen ALL provided splits; its local scores
are diagnostic only. Refit the old classifier on train alone for an ablation.
The raw sitemap lookup ablation deliberately measures public-crawl overlap and
must never be described as an unseen-headline accuracy or used for selection.
No hidden leaderboard data, remote requests, or submission writes are used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from collections import Counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import model as current
import preprocess
from pipeline.adapt_linear import restore
from pipeline.data import load_labeled, load_splits, to_model_inputs
from pipeline.linear import fit_linear
from pipeline.memory import build_memory
from pipeline.tune_linear import ROOT, dump_json, metrics, score_model, sha256, write_csv


def memory_coverage(model, texts, labels):
    keys = torch.tensor([model.memory_key(t) for t in texts])
    pos = torch.searchsorted(model.memory_keys, keys).clamp_max(model.memory_size - 1)
    hit = (keys != current._EMPTY_KEY) & (model.memory_keys[pos] == keys)
    recalled = torch.where(hit, model.memory_labels[pos], -1).numpy()
    y = np.asarray(labels)
    return {"rows": len(y), "hits": int(hit.sum()),
            "unambiguous_hits": int((recalled >= 0).sum()),
            "correct_lookup": int(((recalled == y) & (recalled >= 0)).sum()),
            "wrong_lookup": int(((recalled != y) & (recalled >= 0)).sum()),
            "by_class": {name: {"rows": int((y == c).sum()),
                "hits": int((hit.numpy() & (y == c)).sum())}
                for c, name in enumerate(["FoxNews", "NBC"])}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="runs/leaderboard_gap_20261204/audit_combined")
    args = p.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=False)
    paths = ["url_train.csv", *[f"data/splits/{s}.csv" for s in ("train", "val", "test")]]
    before = {f: sha256(ROOT / f) for f in paths}
    torch.set_num_threads(1)
    splits = load_splits(str(ROOT / "data/splits"))
    texts = {k: to_model_inputs(v, preprocess) for k, v in splits.items()}
    labels = {k: np.array([e.label for e in v]) for k, v in splits.items()}
    old_dir = ROOT / "original_submission"
    new_dir = ROOT / "runs/linear_formats_20261204/submission"
    old, new = restore(old_dir), restore(new_dir)
    files = ["model.py", "preprocess.py", "model.pt"]
    old_hashes = {f: sha256(old_dir / f) for f in files}
    commit_hashes = {f: hashlib.sha256(subprocess.check_output(
        ["git", "show", "c56e1f6:" + f], cwd=ROOT)).hexdigest() for f in files}
    populated = old.memory_keys != current._EMPTY_KEY
    facts = {"old_sha256": old_hashes, "new_sha256": {f: sha256(new_dir / f) for f in files},
        "old_matches_git_commit_c56e1f6": old_hashes == commit_hashes,
        "old_commit_time": subprocess.check_output(["git", "show", "-s", "--format=%cI", "c56e1f6"], cwd=ROOT, text=True).strip(),
        "old_hf_upload_files_available": False,
        "historical_artifact_caveat": "Saved files exactly match the Nov 15 repository commit; no receipt/hash of the Nov 15 HF upload is available, so identity with that upload is not independently proven.",
        "old_memory_capacity": old.memory_size, "old_memory_entries": int(populated.sum()),
        "old_memory_label_counts": dict(Counter(old.memory_labels[populated].tolist())),
        "old_absent_bias": float(old.absent_bias.item()), "new_memory_size": new.memory_size,
        "old_final_training_rows": 4800, "new_training_rows": 6714,
        "old_final_checkpoint_coverage": {k: memory_coverage(old, texts[k], labels[k]) for k in splits},
        "provided_hashes": before}
    dump_json(out / "artifact_audit.json", facts)
    print(json.dumps(facts, ensure_ascii=False, indent=2), flush=True)

    # Freeze the diagnostic, non-selection ablations before computing scores.
    protocol = {"training": "Original fixed train only (3357 rows), C=30, shape_scale=1, NB=0",
        "variants": ["refit_old_linear", "refit_old_lookup_only_raw_pool",
                     "refit_old_lookup_and_bias_raw_pool", "refit_old_bias_without_lookup",
                     "current_memory_free", "current_with_legacy_bias_without_lookup",
                     "current_lookup_only_raw_pool", "current_lookup_and_bias_raw_pool"],
        "raw_lookup_warning": "Raw Fox sitemap includes held-out headlines. This is a public-crawl-overlap diagnostic, NOT unseen-headline evaluation.",
        "selection": "No model selection from this audit; all variants predefined.",
        "provided_hashes": before, "raw_pool_sha256": sha256(ROOT / "data/scraped/fox_links.csv")}
    dump_json(out / "protocol.json", protocol)
    raw = load_labeled([str(ROOT / "data/scraped/fox_links.csv")])
    torch.manual_seed(42)
    refit = current.HashedLinearClassifier(memory_size=1 << 18)
    with threadpool_limits(limits=1):
        fit_linear(refit, texts["train"], labels["train"], C=30.)
    mem_info = build_memory(refit, splits["train"], raw, preprocess, absent_bias="auto")
    dump_json(out / "raw_pool_memory.json", {**mem_info,
        "coverage_on_fixed_splits": {k: memory_coverage(refit, texts[k], labels[k]) for k in splits}})
    beta = float(refit.absent_bias.item())
    current_lookup = current.HashedLinearClassifier(memory_size=1 << 18,
                                                   shape_scale=.25)
    missing = current_lookup.load_state_dict(new.state_dict(), strict=False)
    assert set(missing.missing_keys) == {"memory_keys", "memory_labels", "absent_bias"}
    assert not missing.unexpected_keys
    current_info = build_memory(current_lookup, splits["train"], raw, preprocess, absent_bias="auto")
    assert current_info == mem_info
    results = []
    for split in ("val", "test"):
        full = score_model(refit, texts[split])
        refit.absent_bias.zero_()
        lookup = score_model(refit, texts[split])
        refit.memory_size = 0
        linear = score_model(refit, texts[split])
        refit.memory_size = 1 << 18
        refit.absent_bias.fill_(beta)
        latest = score_model(new, texts[split])
        current_full = score_model(current_lookup, texts[split])
        current_lookup.absent_bias.zero_()
        current_positive = score_model(current_lookup, texts[split])
        current_lookup.absent_bias.fill_(beta)
        variants = {"refit_old_linear": linear, "refit_old_lookup_only_raw_pool": lookup,
            "refit_old_lookup_and_bias_raw_pool": full,
            "refit_old_bias_without_lookup": linear + beta,
            "current_memory_free": latest,
            "current_with_legacy_bias_without_lookup": latest + beta,
            "current_lookup_only_raw_pool": current_positive,
            "current_lookup_and_bias_raw_pool": current_full}
        for name, scores in variants.items():
            m = metrics(labels[split], scores)
            row = {"variant": name, "split": split, "n": len(scores),
                   "correct": int(((scores > 0) == labels[split]).sum()), **m}
            results.append(row)
            print(f"{split} {name}: {row['correct']}/{len(scores)} = {m['accuracy']:.6f}", flush=True)
    dump_json(out / "ablation_results.json", results)
    write_csv(out / "ablation_results.csv", results)
    shutil.copy2(__file__, out / "audit_source.py")
    assert before == {f: sha256(ROOT / f) for f in paths}


if __name__ == "__main__":
    main()
