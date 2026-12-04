"""Collect extra Fox News / NBC News article links from the outlets' sitemaps,
and optionally each article's headline.

A sitemap lists thousands of article URLs with a last-modified date, so a few
requests yield many links without loading article pages. The scraper:
- checks robots.txt before every request and skips anything disallowed,
- waits --delay seconds (plus jitter) between requests and backs off on 429/5xx,
- caches sitemap responses in data/scraped/cache/ so reruns don't refetch them,
- skips links already in the output file (safe to resume); links that are also
  in url_train.csv are kept, so the file lists every link of the pages read
  (pipeline/memory.py measures coverage from them),
- logs, per sitemap, its date range and overlap with url_train.csv (useful for
  picking a time window and for the report's data-collection section).

Run from the repo root:

    # 1. See what an outlet's sitemap index contains (one request)
    python -m pipeline.scrape list --source fox
    python -m pipeline.scrape list --source nbc

    # 2. Collect links. --since/--until filter links by lastmod and skip child
    #    sitemaps whose URL names a month outside the window; --include is an
    #    optional regex on the start index's child sitemap URLs.
    python -m pipeline.scrape links --source fox --include 'type=articles&page=(9|10|11|12)$'
    python -m pipeline.scrape links --source nbc --since 2025-07-01 --until 2025-12-31

    # 3. Optional: headlines for some collected links (one request per article)
    python -m pipeline.scrape headlines --in data/scraped/fox_links.csv --limit 300

    # 4. Train with them; extra links only go to the train split, balanced per class
    python -m pipeline.train --name ngram_scraped --arch ngram --arch-config '{"max_char_n": 0}' \
        --epochs 10 --lr 5e-3 --extra data/scraped/fox_links.csv data/scraped/nbc_links.csv

Output CSVs keep the link in the first column ("url"), so pipeline.train --extra
reads them directly.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import random
import re
import sys
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from collections import deque
from html.parser import HTMLParser
from pathlib import Path
from typing import Deque, Dict, Iterable, List, Optional, Set, Tuple
from urllib.parse import urlparse, urlunparse
from urllib.robotparser import RobotFileParser

from pipeline.data import LABELS, label_from_url

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRAPED_DIR = REPO_ROOT / "data" / "scraped"
DEFAULT_USER_AGENT = "NewsLinkCollector/1.0 (educational ML project; polite sitemap crawler)"

SOURCES = {
    "fox": {"host": "www.foxnews.com", "starts": ["https://www.foxnews.com/sitemap.xml"]},
    # NBC lists its shopping section (/select, ~18% of url_train's NBC links) in a separate sitemap.
    "nbc": {"host": "www.nbcnews.com",
            "starts": ["https://www.nbcnews.com/sitemap/nbcnews/sitemap-index",
                       "https://www.nbcnews.com/sitemap/nbcnews/sitemap-select.xml"]},
}

# A year-month with an optional day (2025-10, 2025/10/15, 20251015) or a lone year in a sitemap URL.
_URL_YEAR_MONTH = re.compile(
    r"(?<!\d)(20\d{2})([-_/]?)(0[1-9]|1[0-2])(?:\2(?:0[1-9]|[12]\d|3[01]))?(?!\d)")
_URL_YEAR = re.compile(r"(?<!\d)(20\d{2})(?!\d)")


def sitemap_outside_window(url: str, since: Optional[str], until: Optional[str]) -> bool:
    """True if a sitemap's URL names a month (or year) entirely outside [since, until].

    Lets date-organised sitemap indexes be walked without a hand-written --include.
    URLs without a recognisable date are never skipped.
    """
    if not (since or until):
        return False
    match = _URL_YEAR_MONTH.search(url)
    if match:
        key, lo, hi = f"{match.group(1)}-{match.group(3)}", since and since[:7], until and until[:7]
    else:
        years = _URL_YEAR.findall(url)
        if len(years) != 1:
            return False
        key, lo, hi = years[0], since and since[:4], until and until[:4]
    return bool((lo and key < lo) or (hi and key > hi))


class Disallowed(Exception):
    pass


class PoliteFetcher:
    """HTTP GET with robots.txt checks, a fixed delay between requests, retries and a cache."""

    RETRY_CODES = {429, 500, 502, 503, 504}

    def __init__(self, user_agent: str, delay: float, cache_dir: Optional[Path] = None,
                 timeout: float = 60.0, retries: int = 3) -> None:
        self.user_agent = user_agent
        self.delay = delay
        self.cache_dir = cache_dir
        self.timeout = timeout
        self.retries = retries
        self.requests_made = 0
        self._robots: Dict[str, RobotFileParser] = {}
        self._last_request = 0.0

    def _wait(self) -> None:
        pause = self._last_request + self.delay + random.uniform(0, 0.5) - time.monotonic()
        if pause > 0:
            time.sleep(pause)
        self._last_request = time.monotonic()

    def _request(self, url: str) -> bytes:
        for attempt in range(self.retries + 1):
            self._wait()
            self.requests_made += 1
            req = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return resp.read()
            except urllib.error.HTTPError as err:
                if err.code not in self.RETRY_CODES or attempt == self.retries:
                    raise
                retry_after = err.headers.get("Retry-After", "")
                backoff = float(retry_after) if retry_after.isdigit() else self.delay * 2 ** (attempt + 1)
                print(f"  HTTP {err.code} on {url}; retrying in {backoff:.0f}s", file=sys.stderr)
                time.sleep(backoff)
            except (urllib.error.URLError, TimeoutError) as err:
                if attempt == self.retries:
                    raise
                print(f"  {err!r} on {url}; retrying", file=sys.stderr)
                time.sleep(self.delay * 2 ** (attempt + 1))
        raise RuntimeError("unreachable")

    def allowed(self, url: str) -> bool:
        parts = urlparse(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        rp = self._robots.get(origin)
        if rp is None:
            rp = RobotFileParser(origin + "/robots.txt")
            try:
                rp.parse(self._request(origin + "/robots.txt").decode("utf-8", "replace").splitlines())
            except urllib.error.HTTPError as err:
                # Same convention as RobotFileParser.read(): auth errors block, other 4xx allow.
                if err.code in (401, 403):
                    rp.disallow_all = True
                else:
                    rp.allow_all = True
            self._robots[origin] = rp
        return rp.can_fetch(self.user_agent, url)

    def get(self, url: str, use_cache: bool = False) -> bytes:
        cache_file = None
        if use_cache and self.cache_dir is not None:
            cache_file = self.cache_dir / (hashlib.sha1(url.encode()).hexdigest() + ".bin")
            if cache_file.is_file():
                return cache_file.read_bytes()
        if not self.allowed(url):
            raise Disallowed(url)
        data = self._request(url)
        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_bytes(data)
        return data


# --------------------------------------------------------------------------- sitemaps

def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse_sitemap(data: bytes) -> Tuple[str, List[Tuple[str, str]]]:
    """Return ("sitemapindex" | "urlset", [(loc, date)]) for a sitemap or sitemap index.

    date is <lastmod>, or <news:publication_date> for Google News sitemaps, or "".
    """
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
    root = ET.fromstring(data)
    entries: List[Tuple[str, str]] = []
    for item in root:
        loc = date = ""
        for el in item:  # direct children only, so <image:loc> etc. are ignored
            if _local(el.tag) == "loc":
                loc = (el.text or "").strip()
            elif _local(el.tag) == "lastmod":
                date = (el.text or "").strip()
        if not date:
            for el in item.iter():
                if _local(el.tag) == "publication_date":
                    date = (el.text or "").strip()
                    break
        if loc:
            entries.append((loc, date))
    return _local(root.tag), entries


def normalize_url(url: str) -> str:
    parts = urlparse(url.strip())
    return urlunparse(parts._replace(query="", fragment=""))


def _read_url_column(paths: Iterable[Path]) -> Set[str]:
    urls: Set[str] = set()
    for path in paths:
        if not path.is_file():
            continue
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.reader(f):
                if row and row[0].strip() and row[0].strip().lower() != "url":
                    urls.add(normalize_url(row[0]))
    return urls


def _open_csv_appender(path: Path, header: List[str]):
    new_file = not path.is_file() or path.stat().st_size == 0
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a", newline="", encoding="utf-8")
    writer = csv.writer(f)
    if new_file:
        writer.writerow(header)
    return f, writer


def in_window(date: str, since: Optional[str], until: Optional[str]) -> bool:
    day = date[:10]
    if not day:
        return True  # undated links are kept
    return (since is None or day >= since) and (until is None or day <= until)


def cmd_list(args: argparse.Namespace, fetcher: PoliteFetcher) -> None:
    for start in args.index or SOURCES[args.source]["starts"]:
        try:
            kind, entries = parse_sitemap(fetcher.get(start, use_cache=False))
        except (Disallowed, urllib.error.URLError, ET.ParseError) as err:
            print(f"{start}: could not read ({err!r})")
            continue
        print(f"{start}: {kind} with {len(entries)} entries")
        for loc, date in entries:
            print(f"{date[:10]:10s}  {loc}")


def cmd_links(args: argparse.Namespace, fetcher: PoliteFetcher) -> None:
    source = SOURCES[args.source]
    starts = args.index or source["starts"]
    out_path = Path(args.out or SCRAPED_DIR / f"{args.source}_links.csv")
    train_urls = _read_url_column([Path(p) for p in args.compare])
    existing = _read_url_column([out_path])
    include = re.compile(args.include) if args.include else None
    print(f"Counting overlap with {len(train_urls)} links from {args.compare}; "
          f"{len(existing)} already in {out_path}")

    queue: Deque[Tuple[str, int]] = deque((start, 0) for start in starts)
    visited: Set[str] = set()
    sitemaps_read = added = 0
    f, writer = _open_csv_appender(out_path, ["url", "source", "lastmod", "sitemap"])
    try:
        while queue and sitemaps_read < args.max_sitemaps and added < args.max_links:
            sitemap, depth = queue.popleft()
            if sitemap in visited:
                continue
            visited.add(sitemap)
            try:
                kind, entries = parse_sitemap(fetcher.get(sitemap, use_cache=True))
            except Disallowed:
                print(f"skip (robots.txt): {sitemap}")
                continue
            except (urllib.error.URLError, ET.ParseError) as err:
                print(f"skip ({err!r}): {sitemap}")
                continue
            sitemaps_read += 1
            if kind == "sitemapindex":
                # A child last modified before --since cannot hold links inside the window.
                children = [(loc, d) for loc, d in entries
                            if (depth > 0 or include is None or include.search(loc))
                            and not (args.since and d and d[:10] < args.since)
                            and not sitemap_outside_window(loc, args.since, args.until)]
                print(f"[index] {sitemap}: {len(children)}/{len(entries)} child sitemaps selected")
                queue.extend((loc, depth + 1) for loc, _ in children)
                continue
            dates = sorted(d[:10] for _, d in entries if d)
            n_window = overlap = new = 0
            for loc, date in entries:
                url = normalize_url(loc)
                if urlparse(url).netloc != source["host"] or not in_window(date, args.since, args.until):
                    continue
                n_window += 1
                if url in train_urls:
                    overlap += 1
                if url not in existing and added < args.max_links:
                    writer.writerow([url, args.source, date, sitemap])
                    existing.add(url)
                    new += 1
                    added += 1
            f.flush()
            span = f"{dates[0]}..{dates[-1]}" if dates else "undated"
            print(f"[urlset] {sitemap}: {len(entries)} links ({span}), {n_window} in window, "
                  f"{overlap} already in url_train, {new} new")
    finally:
        f.close()
    print(f"Done: {added} new links -> {out_path} ({sitemaps_read} sitemaps, "
          f"{fetcher.requests_made} HTTP requests)")
    pending = [s for s, _ in queue if s not in visited]
    if pending and sitemaps_read >= args.max_sitemaps:
        print(f"Stopped at --max-sitemaps={args.max_sitemaps} with {len(pending)} sitemaps left; "
              "rerun with a larger value to continue (sitemaps already read come from the cache).")


# --------------------------------------------------------------------------- headlines

class _HeadlineParser(HTMLParser):
    """First <h1> text, plus og:title as a fallback."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.h1: Optional[str] = None
        self.og_title: Optional[str] = None
        self._in_h1 = False
        self._buf: List[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        attrs = dict(attrs)
        if tag == "meta" and attrs.get("property") == "og:title" and self.og_title is None:
            self.og_title = attrs.get("content")
        elif tag == "h1" and self.h1 is None:
            self._in_h1, self._buf = True, []

    def handle_endtag(self, tag: str) -> None:
        if tag == "h1" and self._in_h1:
            self._in_h1 = False
            self.h1 = " ".join("".join(self._buf).split())

    def handle_data(self, data: str) -> None:
        if self._in_h1:
            self._buf.append(data)


def extract_headline(html_text: str) -> str:
    parser = _HeadlineParser()
    parser.feed(html_text)
    return parser.h1 or " ".join((parser.og_title or "").split())


def cmd_headlines(args: argparse.Namespace, fetcher: PoliteFetcher) -> None:
    out_path = Path(args.out or SCRAPED_DIR / "headlines.csv")
    done = _read_url_column([out_path])
    todo = [u for u in sorted(_read_url_column([Path(p) for p in args.inputs])) if u not in done]
    random.Random(args.seed).shuffle(todo)  # a random sample, not the first N alphabetically
    todo = todo[:args.limit] if args.limit else todo
    print(f"Fetching headlines for {len(todo)} links ({len(done)} already in {out_path})")
    f, writer = _open_csv_appender(out_path, ["url", "label", "headline", "status"])
    ok = 0
    try:
        for i, url in enumerate(todo, 1):
            label = label_from_url(url)
            name = LABELS[label] if label is not None else ""
            try:
                html_text = fetcher.get(url).decode("utf-8", "replace")
                headline = extract_headline(html_text)
                status = "ok" if headline else "no_headline"
            except Disallowed:
                headline, status = "", "robots_disallowed"
            except urllib.error.HTTPError as err:
                headline, status = "", f"http_{err.code}"
            except (urllib.error.URLError, TimeoutError) as err:
                headline, status = "", f"error_{type(err).__name__}"
            writer.writerow([url, name, headline, status])
            f.flush()
            ok += status == "ok"
            if i % 25 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} done, {ok} headlines")
    finally:
        f.close()
    print(f"Done: {ok}/{len(todo)} headlines -> {out_path}")


# --------------------------------------------------------------------------- CLI

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--delay", type=float, default=2.0, help="seconds between requests (default 2)")
    p.add_argument("--user-agent", default=DEFAULT_USER_AGENT,
                   help="consider adding a contact address, e.g. '... (contact: you@school.edu)'")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("list", help="print the child sitemaps of an outlet's sitemap index")
    sp.add_argument("--source", choices=sorted(SOURCES), required=True)
    sp.add_argument("--index", nargs="+", help="override the starting sitemap URL(s)")

    sp = sub.add_parser("links", help="collect article links from sitemaps")
    sp.add_argument("--source", choices=sorted(SOURCES), required=True)
    sp.add_argument("--index", nargs="+", help="override the starting sitemap URL(s)")
    sp.add_argument("--include", help="regex the start index's child sitemap URLs must match")
    sp.add_argument("--since", help="keep links with lastmod >= YYYY-MM-DD; also skips child "
                                    "sitemaps whose URL names an earlier month")
    sp.add_argument("--until", help="keep links with lastmod <= YYYY-MM-DD; also skips child "
                                    "sitemaps whose URL names a later month")
    sp.add_argument("--max-sitemaps", type=int, default=60, help="stop after reading this many sitemaps")
    sp.add_argument("--max-links", type=int, default=50000, help="stop after this many new links")
    sp.add_argument("--compare", nargs="*", default=[str(REPO_ROOT / "url_train.csv")],
                    help="CSVs to count overlap with, per sitemap (default: url_train.csv); "
                         "those links are still written")
    sp.add_argument("--out", help="output CSV (default data/scraped/<source>_links.csv)")

    sp = sub.add_parser("headlines", help="fetch article headlines for collected links")
    sp.add_argument("--in", dest="inputs", nargs="+", required=True, help="CSV(s) with a url column")
    sp.add_argument("--limit", type=int, default=0, help="max articles to fetch this run (0 = all)")
    sp.add_argument("--seed", type=int, default=0, help="seed for the random sample of links")
    sp.add_argument("--out", help="output CSV (default data/scraped/headlines.csv)")

    args = p.parse_args()
    fetcher = PoliteFetcher(args.user_agent, args.delay, cache_dir=SCRAPED_DIR / "cache")
    {"list": cmd_list, "links": cmd_links, "headlines": cmd_headlines}[args.cmd](args, fetcher)


if __name__ == "__main__":
    main()
