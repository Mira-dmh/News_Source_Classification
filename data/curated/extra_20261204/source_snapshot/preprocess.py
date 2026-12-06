"""Leaderboard preprocessing for the News Source Classification project."""
from __future__ import annotations

import csv
import html
import os
import re
from typing import List, Tuple
from urllib.parse import unquote, urlparse


def _slug_to_text(path: str) -> str:
    segments = [segment for segment in path.split("/") if segment]
    if not segments:
        return ""
    tail = segments[-1].split("?", 1)[0].split("#", 1)[0]
    # Strip only page extensions (as the leaderboard does); a bare rsplit(".")
    # would cut "u.s.-strikes-iran" down to "u.s".
    tail = re.sub(r"\.(html?|shtml|php)$", "", tail, flags=re.IGNORECASE)
    text = unquote(html.unescape(tail.replace("-", " ").replace("_", " ")))
    return " ".join(word for word in text.split() if not any(char.isdigit() for char in word))


def _label_from_host(host: str) -> str:
    host = host.lower()
    if "foxnews" in host:
        return "FoxNews"
    if "nbcnews" in host or "nbc.com" in host:
        return "NBC"
    return ""


def prepare_data(csv_path: str) -> Tuple[List[str], List[str]]:
    """Return one cleaned headline input and one aligned label per CSV row.

    Leaderboard test rows do not contain a host, so their returned labels are
    intentionally empty and predictions depend only on the article slug.
    """
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    texts: List[str] = []
    labels: List[str] = []
    with open(csv_path, newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if "url" not in (reader.fieldnames or []):
            stream.seek(0)
            rows = ([row[0]] for row in csv.reader(stream) if row)
        else:
            rows = ([row.get("url", "") or ""] for row in reader)
        for (url,) in rows:
            parsed = urlparse(url)
            texts.append(_slug_to_text(parsed.path) or parsed.netloc)
            labels.append(_label_from_host(parsed.netloc))
    return texts, labels
