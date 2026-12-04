
import time
from pathlib import Path
from urllib.robotparser import RobotFileParser

import pandas as pd
import requests
from bs4 import BeautifulSoup


# =========================
# Configuration
# =========================

ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = ROOT / "data/scraped/nbc_links.csv"
OUTPUT_PATH = ROOT / "data/scraped/nbc_headlines.csv"

SAMPLE_SIZE = 1000
RANDOM_SEED = 42
REQUEST_DELAY = 3
TIMEOUT = 20

USER_AGENT = "StudentResearchBot/1.0"

session = requests.Session()
session.headers.update({"User-Agent": USER_AGENT})


# =========================
# Headline extraction
# =========================

def scrape_headline(url):

    response = session.get(url, timeout=TIMEOUT)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    # Method 1: visible headline
    h1 = soup.find("h1")

    if h1:
        headline = h1.get_text(" ", strip=True)

        if headline:
            return headline, "h1"

    # Method 2: Open Graph metadata
    og_title = soup.find("meta", property="og:title")

    if og_title and og_title.get("content"):
        return og_title["content"].strip(), "og:title"

    return None, None


# =========================
# Main pipeline
# =========================

def main():

    df = pd.read_csv(INPUT_PATH)
    df = df.drop_duplicates(subset=["url"])

    # Check robots.txt before requesting articles
    robots_url = "https://www.nbcnews.com/robots.txt"

    response = session.get(robots_url, timeout=TIMEOUT)
    response.raise_for_status()

    robots = RobotFileParser()
    robots.parse(response.text.splitlines())

    delay = max(
        REQUEST_DELAY,
        robots.crawl_delay(USER_AGENT) or 0
    )

    time.sleep(delay)

    # Random sampling for reproducibility
    sample = df.sample(
        n=min(SAMPLE_SIZE, len(df)),
        random_state=RANDOM_SEED
    )

    # Load previous results for resuming
    if OUTPUT_PATH.exists():

        existing = pd.read_csv(OUTPUT_PATH)
        completed = set(existing["url"])

    else:

        completed = set()

    sample = sample[
        ~sample["url"].isin(completed)
    ]

    print("Total available URLs:", len(df))
    print("Previously completed:", len(completed))
    print("New URLs to process:", len(sample))

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    success = 0
    failed = 0

    for i, (_, row) in enumerate(
        sample.iterrows(), start=1
    ):

        url = row["url"]

        if not robots.can_fetch(USER_AGENT, url):
            print(f"[{i}] Disallowed by robots.txt")
            continue

        try:

            headline, method = scrape_headline(url)

            if not headline:
                failed += 1
                print(f"[{i}] Headline not found")
                continue

            record = {
                "url": url,
                "headline": headline,
                "month": row["month"],
                "source": "NBC",
                "extraction_method": method
            }

            # Save immediately after every success
            pd.DataFrame([record]).to_csv(
                OUTPUT_PATH,
                mode="a",
                header=not OUTPUT_PATH.exists(),
                index=False
            )

            success += 1

            print(
                f"[{i}/{len(sample)}] "
                f"SUCCESS: {headline}"
            )

        except requests.RequestException as e:

            failed += 1
            print(f"[{i}] FAILED: {e}")

            if (
                e.response is not None
                and e.response.status_code in (403, 429)
            ):
                print("Access restricted. Stopping.")
                break

        finally:

            time.sleep(delay)

    print("\n===== Collection Summary =====")
    print("New headlines:", success)
    print("Failed requests:", failed)
    print("Saved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
