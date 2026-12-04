"""Audit and deduplicate scraped links without changing the original splits.

Run: python -m pipeline.curate_extra --out data/curated/extra_20261204
Labels come only from exact outlet hostnames, never headline contents. Duplicate
components join canonical URLs, NBC article IDs, and actual model input tokens.
Any component overlapping the provided data is excluded in its entirety.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit, urlunsplit

import model
import preprocess
from pipeline.data import LABELS, reduce_url

ROOT = Path(__file__).resolve().parent.parent
HOSTS = {"foxnews.com": "fox", "www.foxnews.com": "fox",
         "nbcnews.com": "nbc", "www.nbcnews.com": "nbc"}
SOURCE_IDS = {"fox": 0, "nbc": 1}
FIELDS = ["url", "label", "label_id", "source", "reduced_headline", "model_text",
          "input_key", "article_id", "lastmod", "sitemap", "input_file", "input_row",
          "usage", "discovery_url"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if "url" not in (reader.fieldnames or []):
            raise ValueError(f"Missing url column: {path}")
        return list(reader)


def write_csv(path, rows, fields):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def canonical_url(raw):
    """Canonicalize approved outlet URLs; reject deceptive hosts and credentials."""
    try:
        p = urlsplit(raw.strip())
        if p.scheme.lower() not in {"http", "https"} or p.hostname not in HOSTS:
            raise ValueError("invalid_outlet_url")
        if p.username is not None or p.password is not None or p.port not in {None, 80, 443}:
            raise ValueError("invalid_outlet_url")
        path = unquote(p.path)
        if any(c.isspace() or ord(c) < 32 for c in path):
            raise ValueError("invalid_outlet_url")
        source = HOSTS[p.hostname]
        host = "www.foxnews.com" if source == "fox" else "www.nbcnews.com"
        path = re.sub(r"/+", "/", path).rstrip("/") or "/"
        path = quote(path, safe="/-._~!$&'()*+,;=:@")
        return urlunsplit(("https", host, path, "", "")), source
    except (ValueError, AttributeError) as error:
        raise ValueError("invalid_outlet_url") from error


def article_id(url):
    if urlsplit(url).hostname != "www.nbcnews.com":
        return ""
    tail = urlsplit(url).path.rsplit("/", 1)[-1]
    # Program aliases can change their slug while preserving the video ID.
    if "/video/" in urlsplit(url).path:
        video = re.search(r"-(\d{6,})$", tail)
        if video:
            return f"nbc:video:{video[1]}"
    match = re.search(r"-(rcna|ncna|ncsl|n)(\d+)$", tail, re.I)
    if not match:
        return ""
    namespace = "rcna" if match[1].lower() == "rcna" else "legacy"
    return f"nbc:{namespace}:{match[2]}"


def input_fields(url):
    reduced = reduce_url(url)
    text = preprocess._slug_to_text(reduced)
    key = " ".join(model._tokenize(text))
    return reduced, text, key


def duplicate_keys(row):
    return [(field, row[field]) for field in ("url", "article_id", "input_key") if row[field]]


def curate(raw_inputs, provided_rows, reviewed_exclusions=(), *, allow_media=False):
    """Return retained rows, one audit decision per raw row, and summary counts."""
    provided_keys = set()
    for row in provided_rows:
        url, _ = canonical_url(row["url"])
        _, _, key = input_fields(url)
        provided_keys.update(duplicate_keys({"url": url, "article_id": article_id(url), "input_key": key}))
    excluded_keys = set()
    for row in reviewed_exclusions:
        url, _ = canonical_url(row["url"])
        _, _, key = input_fields(url)
        excluded_keys.update(duplicate_keys({"url": url, "article_id": article_id(url), "input_key": key}))

    valid, audit = [], []
    for source, filename, rows in raw_inputs:
        for number, raw in enumerate(rows, start=2):
            decision = {"input_file": filename, "input_row": number, "raw_url": raw.get("url", ""),
                        "expected_source": source, "declared_source": raw.get("source", ""),
                        "declared_label": raw.get("label", ""), "status": "excluded",
                        "reason": "", "retained_url": ""}
            audit.append(decision)
            try:
                url, derived_source = canonical_url(raw.get("url", ""))
                if derived_source != source:
                    raise ValueError("source_host_mismatch")
                if raw.get("source", "").strip().lower() not in {"", source}:
                    raise ValueError("source_metadata_mismatch")
                label_id = SOURCE_IDS[source]
                if raw.get("label", "").strip().casefold() not in {"", LABELS[label_id].casefold()}:
                    raise ValueError("label_mismatch")
                if str(raw.get("label_id", "")).strip() not in {"", str(label_id)}:
                    raise ValueError("label_mismatch")
                segments = [s for s in urlsplit(url).path.split("/") if s]
                excluded_segments = {"author", "authors", "tag", "tags", "search"}
                if not allow_media:
                    excluded_segments |= {"video", "slideshow"}
                if len(segments) < 2 or any(s in excluded_segments for s in segments[:-1]):
                    raise ValueError("non_article_path")
                if source == "fox" and segments[0] == "live-news" and (
                        len(segments) != 2 or not re.fullmatch(r"[a-z0-9][a-z0-9-]+", segments[-1])):
                    raise ValueError("non_content_live_path")
                identity = article_id(url)
                if source == "nbc" and not identity:
                    raise ValueError("nbc_article_id_missing")
                reduced, text, key = input_fields(url)
                if len(key.split()) < 3:
                    raise ValueError("insufficient_headline_tokens")
                if raw.get("sitemap"):
                    _, sitemap_source = canonical_url(raw["sitemap"])
                    if sitemap_source != source:
                        raise ValueError("sitemap_source_mismatch")
                valid.append({"url": url, "label": LABELS[label_id], "label_id": label_id,
                              "source": source, "reduced_headline": reduced, "model_text": text,
                              "input_key": key, "article_id": identity,
                              "lastmod": raw.get("lastmod", ""), "sitemap": raw.get("sitemap", ""),
                              "input_file": filename, "input_row": number, "usage": "extra_train_only",
                              "discovery_url": raw.get("discovery_url", ""),
                              "audit_index": len(audit) - 1})
            except ValueError as error:
                decision["reason"] = str(error)

    parent = list(range(len(valid)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for i, row in enumerate(valid):
        for key in duplicate_keys(row):
            if key in seen:
                parent[find(i)] = find(seen[key])
            else:
                seen[key] = i
    groups = defaultdict(list)
    for i, row in enumerate(valid):
        groups[find(i)].append(row)
    retained = []
    conflicts = 0
    for group in groups.values():
        labels = {row["label_id"] for row in group}
        reason = ""
        if len(labels) > 1:
            reason = "conflicting_labels_same_input"
            conflicts += 1
        elif any(key in provided_keys for row in group for key in duplicate_keys(row)):
            reason = "provided_data_overlap_component"
        elif any(key in excluded_keys for row in group for key in duplicate_keys(row)):
            reason = "reviewed_page_exclusion"
        if reason:
            for row in group:
                audit[row["audit_index"]]["reason"] = reason
            continue
        # Prefer the latest sitemap timestamp, then a deterministic URL/row order.
        group.sort(key=lambda r: (r["url"], r["input_file"], r["input_row"]))
        group.sort(key=lambda r: r["lastmod"], reverse=True)
        winner = group[0]
        retained.append(winner)
        for row in group:
            decision = audit[row["audit_index"]]
            decision["retained_url"] = winner["url"]
            if row is winner:
                decision.update(status="retained", reason="retained")
            elif row["url"] == winner["url"]:
                decision["reason"] = "duplicate_canonical_url"
            elif row["article_id"] and row["article_id"] == winner["article_id"]:
                decision["reason"] = "duplicate_article_id"
            elif row["input_key"] == winner["input_key"]:
                decision["reason"] = "duplicate_model_input"
            else:
                decision["reason"] = "duplicate_connected_component"
    retained.sort(key=lambda r: (r["label_id"], r["url"]))
    assert all(row["reason"] for row in audit)
    assert len(retained) == sum(row["status"] == "retained" for row in audit)
    for field in ("url", "article_id", "input_key"):
        values = [r[field] for r in retained if r[field]]
        assert len(values) == len(set(values)), field
    assert not {key for row in retained for key in duplicate_keys(row)} & provided_keys
    assert not {key for row in retained for key in duplicate_keys(row)} & excluded_keys
    summary = {"raw_rows": len(audit), "retained": len(retained), "excluded": len(audit)-len(retained),
               "retained_by_source": dict(Counter(r["source"] for r in retained)),
               "decisions": dict(Counter(r["reason"] for r in audit)),
               "decisions_by_source": {s: dict(Counter(r["reason"] for r in audit if r["expected_source"] == s)) for s in SOURCE_IDS},
               "conflicting_label_components": conflicts,
               "final_duplicate_urls": 0, "final_duplicate_article_ids": 0,
               "final_duplicate_model_inputs": 0, "final_provided_data_overlap": 0,
               "sections": {s: dict(Counter(urlsplit(r["url"]).path.split('/')[1] for r in retained if r['source']==s)) for s in SOURCE_IDS}}
    return retained, audit, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fox", type=Path, default=Path("data/scraped/fox_links.csv"))
    parser.add_argument("--nbc", type=Path, default=Path("data/scraped/nbc_links.csv"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reviewed-exclusions", type=Path,
                        help="Reviewed URL/reason CSV; also removes matching article IDs and inputs")
    args = parser.parse_args()
    paths = {"fox": args.fox, "nbc": args.nbc}
    provided_paths = [Path("url_train.csv")] + [Path(f"data/splits/{n}.csv") for n in ["train", "val", "test"]]
    provided = [row for path in provided_paths for row in read_csv(ROOT / path)]
    raw_inputs = [(s, str(p), read_csv(ROOT / p)) for s, p in paths.items()]
    exclusions = read_csv(ROOT / args.reviewed_exclusions) if args.reviewed_exclusions else []
    retained, audit, summary = curate(raw_inputs, provided, exclusions)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "extra_all.csv", retained, FIELDS)
    by_source = {s: [r for r in retained if r["source"] == s] for s in SOURCE_IDS}
    for source, rows in by_source.items():
        write_csv(out / f"{source}_extra.csv", rows, FIELDS)
    n = min(len(rows) for rows in by_source.values())
    if n == 0:
        raise RuntimeError("Both outlets need usable extra data")
    rng = random.Random(args.seed)
    balanced = sorted([r for rows in by_source.values() for r in rng.sample(rows, n)], key=lambda r: (r["label_id"], r["url"]))
    write_csv(out / "extra_balanced.csv", balanced, FIELDS)
    write_csv(out / "audit.csv", audit, list(audit[0]))
    # A small reproducible review sample from every outlet and section.
    samples = []
    for source, rows in by_source.items():
        sections = sorted({urlsplit(r["url"]).path.split('/')[1] for r in rows})
        for section in sections:
            candidates = [r for r in rows if urlsplit(r["url"]).path.split('/')[1] == section]
            samples.extend(rng.sample(candidates, min(2, len(candidates))))
    write_csv(out / "review_sample.csv", samples, FIELDS)
    summary.update({"created_utc": datetime.now(timezone.utc).isoformat(), "balanced_per_source": n,
                    "balanced_rows": len(balanced), "sampling_seed": args.seed,
                    "provided_hashes": {str(p): sha256(ROOT / p) for p in provided_paths},
                    "raw_input_hashes": {str(p): sha256(ROOT / p) for p in paths.values()},
                    "reviewed_exclusions": {"path": str(args.reviewed_exclusions), "count": len(exclusions),
                                             "sha256": sha256(ROOT / args.reviewed_exclusions) if args.reviewed_exclusions else None},
                    "code_hashes": {p: sha256(ROOT / p) for p in ["pipeline/curate_extra.py", "pipeline/data.py", "model.py", "preprocess.py"]},
                    "outputs_sha256": {p.name: sha256(p) for p in sorted(out.glob('*.csv'))},
                    "training_status": "Prepared only; no model retraining and no split changes",
                    "publication_status": "Local only; no GitHub or Hugging Face upload",
                    "limitations": ["Exact canonical URL/article ID/token-sequence deduplication, not semantic paraphrase detection",
                                    "Full-corpus source labels checked against exact official hostnames; article HTTP checks are sampled",
                                    "Sitemap dates are lastmod values, not verified publication dates"]})
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in {"outputs_sha256","code_hashes","sections"}},indent=2))


if __name__ == "__main__":
    main()
