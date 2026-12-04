
import re
import time
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup


# =========================
# Configuration
# =========================

ROOT = Path(__file__).resolve().parents[1]

SITEMAP_INDEX = (
    "https://www.nbcnews.com/sitemap/nbcnews/sitemap-index"
)

OUTPUT_PATH = ROOT / "data/scraped/nbc_links.csv"

START_MONTH = "2023-12"
END_MONTH = "2026-11"

REQUEST_DELAY = 2
TIMEOUT = 30


# =========================
# Helper functions
# =========================

def fetch_xml(url):
    response = requests.get(url, timeout=TIMEOUT)
    response.raise_for_status()
    return BeautifulSoup(response.content, "xml")


def is_nbc_article(url):
    parsed = urlparse(url)

    return (
        parsed.hostname in {"www.nbcnews.com", "nbcnews.com"}
        and bool(re.search(r"-rcna\d+/?$", parsed.path))
    )


def get_article_sitemaps():
    soup = fetch_xml(SITEMAP_INDEX)

    sitemaps = []

    for tag in soup.find_all("loc"):
        url = tag.get_text(strip=True)

        match = re.search(
            r"sitemap-(\d{4}-\d{2})-article\.xml$",
            url
        )

        if match:
            month = match.group(1)

            if START_MONTH <= month <= END_MONTH:
                sitemaps.append((month, url))

    return sorted(set(sitemaps))


def scrape_month(month, sitemap_url):
    soup = fetch_xml(sitemap_url)

    records = []

    for entry in soup.find_all("url"):

        loc = entry.find("loc", recursive=False)

        if loc is None:
            continue

        url = loc.get_text(strip=True)

        if not is_nbc_article(url):
            continue

        records.append({
            "url": url,
            "month": month,
            "source": "NBC"
        })

    return records


# =========================
# Main pipeline
# =========================

def main():

    sitemaps = get_article_sitemaps()

    print(f"Selected sitemaps: {len(sitemaps)}")

    if not sitemaps:
        print("No matching sitemaps found.")
        return

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    all_records = []
    failed_months = []

    for month, sitemap_url in sitemaps:

        try:
            records = scrape_month(month, sitemap_url)
            all_records.extend(records)

            print(f"{month}: {len(records)} article URLs")

        except requests.RequestException as e:
            print(f"{month}: FAILED - {e}")
            failed_months.append(month)

            if (
                e.response is not None
                and e.response.status_code in (403, 429)
            ):
                print("Access restricted. Stopping.")
                break

        time.sleep(REQUEST_DELAY)

    if not all_records:
        print("No articles collected.")
        return

    df = pd.DataFrame(all_records)

    before = len(df)

    df = df.drop_duplicates(
        subset=["url"]
    ).reset_index(drop=True)

    df.to_csv(OUTPUT_PATH, index=False)

    print("\n===== Collection Summary =====")
    print(f"Raw records: {before}")
    print(f"Duplicates removed: {before - len(df)}")
    print(f"Unique URLs: {len(df)}")
    print(f"Failed months: {failed_months}")
    print(f"Saved to: {OUTPUT_PATH}")

    print("\nArticles per month:")
    print(df["month"].value_counts().sort_index())

    print("\nSample data:")
    print(df.head())


if __name__ == "__main__":
    main()
