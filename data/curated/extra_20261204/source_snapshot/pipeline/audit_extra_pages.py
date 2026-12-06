"""Check live article metadata for a deterministic section-stratified sample.

One NBC article per section and one Fox article from each of its six largest
sections. This is a spot check, not a claim to have fetched the entire corpus.
"""
from __future__ import annotations

import argparse
import json
import random
import urllib.error
from collections import Counter
from datetime import datetime, timezone
from html.parser import HTMLParser
from urllib.parse import urlsplit

from pipeline.curate_extra import ROOT, article_id, canonical_url, input_fields, read_csv, sha256, write_csv
from pipeline.scrape import DEFAULT_USER_AGENT, Disallowed, PoliteFetcher, extract_headline


class CanonicalParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.canonical = ""

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "link" and "canonical" in attrs.get("rel", "").lower().split():
            self.canonical = attrs.get("href", "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    directory = ROOT / args.data_dir
    output = directory / "article_page_checks.csv"
    if output.exists():
        raise FileExistsError(output)
    rows = read_csv(directory / "extra_all.csv")
    sample = []
    rng = random.Random(args.seed)
    for source in ["nbc", "fox"]:
        group = [r for r in rows if r["source"] == source]
        sections = Counter(urlsplit(r["url"]).path.split('/')[1] for r in group)
        chosen = sorted(sections) if source == "nbc" else [s for s, _ in sections.most_common(6)]
        for section in chosen:
            candidates = [r for r in group if urlsplit(r["url"]).path.split('/')[1] == section]
            sample.append(rng.choice(candidates))
    fetcher = PoliteFetcher(DEFAULT_USER_AGENT, delay=2.0, timeout=20.0, retries=1)
    checks = []
    for row in sample:
        check = {"url": row["url"], "source": row["source"], "label": row["label"],
                 "section": urlsplit(row["url"]).path.split('/')[1], "status": "",
                 "headline": "", "canonical_url": "", "canonical_source_matches": False,
                 "canonical_identity_matches": False, "checked_utc": ""}
        try:
            html = fetcher.get(row["url"]).decode("utf-8", "replace")
            check["headline"] = extract_headline(html)
            parser = CanonicalParser()
            parser.feed(html)
            check["canonical_url"] = parser.canonical
            if parser.canonical:
                canonical, source = canonical_url(parser.canonical)
                check["canonical_source_matches"] = source == row["source"]
                identity = article_id(canonical)
                check["canonical_identity_matches"] = canonical == row["url"] or (
                    bool(identity) and identity == row["article_id"]) or input_fields(canonical)[2] == row["input_key"]
            check["status"] = "ok" if check["headline"] and check["canonical_source_matches"] and check["canonical_identity_matches"] else "needs_review"
        except Disallowed:
            check["status"] = "robots_disallowed"
        except urllib.error.HTTPError as error:
            check["status"] = f"http_{error.code}"
        except (urllib.error.URLError, TimeoutError, ValueError) as error:
            check["status"] = f"error_{type(error).__name__}"
        check["checked_utc"] = datetime.now(timezone.utc).isoformat()
        checks.append(check)
        write_csv(output, checks, list(check))
        print(f"{len(checks)}/{len(sample)} {row['source']} {check['section']}: {check['status']}", flush=True)
    summary = {"selection": "one random article per NBC section plus one per six largest Fox sections",
               "seed": args.seed, "n_checked": len(checks), "by_source": dict(Counter(r["source"] for r in checks)),
               "status_counts": dict(Counter(r["status"] for r in checks)),
               "http_requests": fetcher.requests_made, "source_csv_sha256": sha256(directory / "extra_all.csv"),
               "checks_csv_sha256": sha256(output), "checker_sha256": sha256(ROOT / "pipeline/audit_extra_pages.py"),
               "scope": "Sampled page access/headline/canonical metadata; full corpus labels checked separately"}
    (directory / "article_page_checks.json").write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
