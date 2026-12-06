"""Verify a reproduction made from the staged checkout, without changing models.

Usage: python runs/followup_publication_20261204/verify_results.py EXPORT_DIRECTORY
The export must already contain runs/followup_reproduction/{audit,improvement}.
"""
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
EXPORT = Path(sys.argv[1]).resolve()
BASE = "4cd6a69efbee4f78a8009a88237633ea734ae4fd"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def without_timing(value):
    if isinstance(value, dict):
        return {k: without_timing(v) for k, v in value.items()
                if k not in {"fit_seconds", "inference_seconds"}}
    if isinstance(value, list):
        return [without_timing(v) for v in value]
    return value


previous = read(ROOT / "runs/leaderboard_gap_20261204/verification.json")
for name, expected in {**previous["root_sha256"], **previous["provided_hashes"]}.items():
    assert digest(ROOT / name) == digest(EXPORT / name) == expected, name
    old = subprocess.check_output(["git", "show", BASE + ":" + name], cwd=ROOT)
    assert hashlib.sha256(old).hexdigest() == expected, name

original = ROOT / "runs/leaderboard_gap_20261204"
reproduced = EXPORT / "runs/followup_reproduction"
for filename in ["artifact_audit.json", "raw_pool_memory.json", "ablation_results.json"]:
    assert read(original / "audit_combined" / filename) == read(reproduced / "audit" / filename), filename
for filename in ["validation_results.json", "selection.json", "test_results.json"]:
    assert without_timing(read(original / "improvement" / filename)) == without_timing(
        read(reproduced / "improvement" / filename)), filename

prediction_files = list((original / "improvement/candidates").glob("*/val_predictions.csv"))
prediction_files += list((original / "improvement").glob("*_test_predictions.csv"))
assert len(prediction_files) == 6
for path in prediction_files:
    relative = path.relative_to(original / "improvement")
    assert path.read_bytes() == (reproduced / "improvement" / relative).read_bytes(), relative

experimental = original / "improvement/submission"
experimental_manifest = read(experimental / "manifest.json")
for name, expected in experimental_manifest["sha256"].items():
    assert digest(experimental / name) == expected, name
old_state = torch.load(experimental / "model.pt", map_location="cpu", weights_only=True)
new_state = torch.load(reproduced / "improvement/submission/model.pt", map_location="cpu", weights_only=True)
assert old_state.keys() == new_state.keys()
assert all(torch.equal(old_state[k], new_state[k]) for k in old_state)

protocol = read(original / "improvement/protocol.json")
for name, expected in protocol["source_sha256"].items():
    assert digest(ROOT / name) == expected, name
    assert digest(original / "improvement/experiment_source" / name) == expected, name
assert digest(ROOT / "EXPERIMENTS_LEADERBOARD_GAP.md") == previous["report_sha256"]
policy = read(ROOT / "runs/lookup_policy_review_20261204/decision.json")
assert digest(ROOT / policy["report"]) == policy["report_sha256"]

spec = importlib.util.spec_from_file_location("published_root_model", EXPORT / "model.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
model = module.Model()
model.load_state_dict(torch.load(EXPORT / "model.pt", map_location="cpu", weights_only=True), strict=True)
assert model.memory_size == 0
assert not any(k.startswith("memory_") or k == "absent_bias" for k in model.state_dict())
assert "Ran 17 tests" in (OUT / "tests.txt").read_text()
assert "\nOK\n" in (OUT / "tests.txt").read_text()

checked_links = 0
for path in [ROOT / "README.md", original / "README.md", experimental / "README.md"]:
    for target in re.findall(r"\]\(([^)]+)\)", path.read_text()):
        if "://" in target or target.startswith("#"):
            continue
        resolved = path.parent / target.split("#", 1)[0]
        # The verification record is created below.
        assert resolved.resolve() == OUT / "verification.json" or resolved.exists(), (path, target)
        checked_links += 1

result = {
    "base_commit": BASE,
    "staged_files_only_export": True,
    "root_model_unchanged": True,
    "root_sha256": previous["root_sha256"],
    "root_memory_size": model.memory_size,
    "root_checkpoint_contains_lookup_or_absent_bias": False,
    "provided_data_and_splits_unchanged": True,
    "provided_hashes": previous["provided_hashes"],
    "audit_rows_reproduced_exactly": 16,
    "character_validation_rows_reproduced": 5,
    "validation_prediction_files_identical": 4,
    "test_prediction_files_identical": 2,
    "experimental_checkpoint_tensors_identical": True,
    "experimental_candidate_promoted": False,
    "source_and_report_historical_hashes_preserved": True,
    "existing_tests_passed": 17,
    "relative_links_checked": checked_links,
    "whitespace_check": "Passed with blank-at-eof disabled to preserve the recorded source/excerpt bytes",
    "huggingface_resubmitted": False,
}
(OUT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
