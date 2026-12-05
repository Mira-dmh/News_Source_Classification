"""Collect NBC News links from the site's sitemaps.

Why this version: most labelled NBC links are NOT ordinary articles. In url_train.csv
about two thirds are videos (/now/video, /nightly-news/video, /meet-the-press/video),
shopping pages (/select) and slideshows, which live in their own sitemaps. Collecting
only the article sitemaps (the first version) gave a pool that covered 34% of the
labelled NBC links and whose slugs looked different from them (adversarial AUC 0.81,
see experiments/extra_data/diagnose.py). This version collects every page type and
records where each link came from, so we can keep only the sitemaps that hold the
labelled links (the same approach as the Fox scrape).

Politeness: checks robots.txt for every request, sends a descriptive User-Agent,
waits between requests, backs off on 429/5xx, caches sitemap responses and can resume.

Run from the repo root:
    python scraping/scrape_nbc_links.py                 # all types, START_MONTH..END_MONTH
    python scraping/scrape_nbc_links.py --types video slideshow select
    python scraping/scrape_nbc_links.py --report-only   # coverage report from cached sitemaps

Output: data/scraped/nbc_links.csv with columns url, month, source, type, sitemap.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import pandas as pd
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline.data import reduce_url  # noqa: E402  (same slug reduction as the leaderboard)


# =========================
# Configuration
# =========================

SITEMAP_INDEX = "https://www.nbcnews.com/sitemap/nbcnews/sitemap-index"
ROBOTS_URL = "https://www.nbcnews.com/robots.txt"

OUTPUT_PATH = ROOT / "data/scraped/nbc_links.csv"
CACHE_DIR = ROOT / "data/scraped/cache/nbc"          # gitignored (data/scraped/cache/)
LABELLED_PATH = ROOT / "url_train.csv"

START_MONTH = "2023-12"
END_MONTH = "2026-11"
ALL_TYPES = ("article", "video", "slideshow", "select")

REQUEST_DELAY = 2      # seconds, plus robots.txt crawl-delay if larger
TIMEOUT = 30
MAX_RETRIES = 4
USER_AGENT = "StudentResearchBot/1.0"

session = requests.Session()
session.headers.update({"User-Agent": USER_AGENT})


# =========================
# Polite fetching
# =========================

def load_robots() -> RobotFileParser:
    response = session.get(ROBOTS_URL, timeout=TIMEOUT)
    response.raise_for_status()
    robots = RobotFileParser()
    robots.parse(response.text.splitlines())
    return robots


def fetch_xml(url: str, robots: RobotFileParser, delay: float, offline: bool = False):
    """Sitemap XML from the cache, or fetched politely (robots.txt, retries, backoff)."""
    cache = CACHE_DIR / (hashlib.md5(url.encode()).hexdigest() + ".xml")
    if cache.exists():
        return BeautifulSoup(cache.read_bytes(), "xml")
    if offline:
        return None
    if not robots.can_fetch(USER_AGENT, url):
        print(f"  skipped (robots.txt): {url}")
        return None
    for attempt in range(MAX_RETRIES):
        time.sleep(delay * (2 ** attempt))           # wait before every request; longer on retries
        try:
            response = session.get(url, timeout=TIMEOUT)
        except requests.RequestException as e:
            print(f"  network error ({e}); retrying")
            continue
        if response.status_code in (429, 500, 502, 503, 504):
            print(f"  HTTP {response.status_code}; backing off")
            continue
        if response.status_code == 403:
            raise SystemExit("HTTP 403: access refused. Stopping.")
        response.raise_for_status()
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(response.content)
        return BeautifulSoup(response.content, "xml")
    print(f"  gave up after {MAX_RETRIES} tries: {url}")
    return None


# =========================
# Sitemap selection
# =========================

def classify_sitemap(url: str):
    """(type, month or None) for a child sitemap URL, or None if we don't want it."""
    m = re.search(r"sitemap-(\d{4}-\d{2})-(article|video|slideshow)\.xml$", url)
    if m:
        return m.group(2), m.group(1)
    if url.endswith("sitemap-select.xml"):
        return "select", None                         # one sitemap for all months
    return None


def list_sitemaps(index, types):
    picked = []
    for tag in index.find_all("loc"):
        url = tag.get_text(strip=True)
        kind = classify_sitemap(url)
        if not kind or kind[0] not in types:
            continue
        typ, month = kind
        if month is not None and not (START_MONTH <= month <= END_MONTH):
            continue
        picked.append((typ, month, url))
    return sorted(set(picked), key=lambda x: (x[1] or "", x[0]))


# =========================
# Link extraction
# =========================

def keep_link(url: str) -> bool:
    """Any NBC page whose slug survives the leaderboard reduction (not just -rcna articles)."""
    parsed = urlparse(url)
    if parsed.hostname not in {"www.nbcnews.com", "nbcnews.com"}:
        return False
    if len([seg for seg in parsed.path.split("/") if seg]) < 2:
        return False                                  # section fronts such as /politics
    return reduce_url(url) != "/"                     # id-only URLs have no slug words


def links_from_sitemap(soup, typ, month, sitemap_url):
    records = []
    for entry in soup.find_all("url"):
        loc = entry.find("loc", recursive=False)
        if loc is None:
            continue
        url = loc.get_text(strip=True)
        if not keep_link(url):
            continue
        lastmod = entry.find("lastmod", recursive=False)
        # select has one sitemap for all years; keep every entry (labelled select links
        # include old -ncna pages) and record its lastmod month for later filtering
        m = month or (lastmod.get_text(strip=True)[:7] if lastmod else "")
        records.append({"url": url, "month": m, "source": "NBC", "type": typ, "sitemap": sitemap_url})
    return records


# =========================
# Coverage report: which sitemaps hold the labelled links?
# =========================

def coverage_report(df: pd.DataFrame) -> None:
    if not LABELLED_PATH.exists():
        return
    labelled = pd.read_csv(LABELLED_PATH)["url"]
    labelled = {reduce_url(u) for u in labelled if "nbcnews" in urlparse(u).netloc}
    df = df.assign(reduced=df["url"].map(reduce_url))
    hit = df[df["reduced"].isin(labelled)]
    print(f"\nLabelled NBC links found in this scrape: {hit['reduced'].nunique()} / {len(labelled)}"
          f" ({hit['reduced'].nunique() / len(labelled):.1%})")
    print("\nBy page type (labelled found / links collected):")
    by_type = df.groupby("type")["url"].count()
    hit_type = hit.groupby("type")["reduced"].nunique()
    for t in by_type.index:
        print(f"  {t:<10} {hit_type.get(t, 0):>5} / {by_type[t]:>7,}")
    print("\nTop sitemaps by labelled links (candidates to keep, as with Fox):")
    top = hit.groupby("sitemap")["reduced"].nunique().sort_values(ascending=False).head(15)
    sizes = df.groupby("sitemap")["url"].count()
    for s, n in top.items():
        print(f"  {n:>4} labelled / {sizes[s]:>6,} links  {s.rsplit('/', 1)[-1]}")


# =========================
# Main pipeline
# =========================

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--types", nargs="+", choices=ALL_TYPES, default=list(ALL_TYPES))
    p.add_argument("--report-only", action="store_true",
                   help="no network: rebuild the CSV and report from cached sitemaps only")
    args = p.parse_args()

    offline = args.report_only
    robots = None if offline else load_robots()
    delay = REQUEST_DELAY if offline else max(REQUEST_DELAY, robots.crawl_delay(USER_AGENT) or 0)

    index = fetch_xml(SITEMAP_INDEX, robots, delay, offline)
    if index is None:
        raise SystemExit("Sitemap index not available (run once without --report-only).")
    sitemaps = list_sitemaps(index, args.types)
    print(f"Selected sitemaps: {len(sitemaps)}  ({', '.join(args.types)}; {START_MONTH}..{END_MONTH})")

    records, failed = [], []
    for typ, month, url in sitemaps:
        soup = fetch_xml(url, robots, delay, offline)
        if soup is None:
            failed.append(url)
            continue
        found = links_from_sitemap(soup, typ, month, url)
        records.extend(found)
        print(f"{month or 'all':<7} {typ:<9} {len(found):>6} links")

    if not records:
        print("No links collected.")
        return
    df = pd.DataFrame(records)
    before = len(df)
    df = df.drop_duplicates(subset=["url"]).reset_index(drop=True)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print("\n===== Collection Summary =====")
    print(f"Raw records: {before}   duplicates removed: {before - len(df)}   unique: {len(df)}")
    print(f"Failed / skipped sitemaps: {len(failed)}")
    print(f"Saved to: {OUTPUT_PATH}")
    print("\nLinks per type:")
    print(df["type"].value_counts().to_string())
    coverage_report(df)


if __name__ == "__main__":
    main()
