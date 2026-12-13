#!/usr/bin/env python3
"""Resolve public Most Wiedzy DOI landing pages and report likely archive links.

This is an inspection step only: it does not download the datasets.
"""
from __future__ import annotations

import json
import re
import sys
from html.parser import HTMLParser
from urllib.parse import urljoin
from urllib.request import Request, urlopen


class PageLinks(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []
        self.meta: list[dict[str, str]] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        values = dict(attrs)
        if tag in {"a", "link"} and values.get("href"):
            self.links.append(values["href"])
        if tag == "meta":
            self.meta.append(values)


def inspect(doi: str) -> dict:
    url = f"https://doi.org/{doi}"
    request = Request(url, headers={"User-Agent": "LEGO-AI-Builder-Dataset-Research/1.0"})
    with urlopen(request, timeout=40) as response:
        final_url = response.geturl()
        content_type = response.headers.get("Content-Type", "")
        body = response.read(8 * 1024 * 1024)
    if "html" not in content_type.lower():
        return {
            "doi": doi,
            "final_url": final_url,
            "content_type": content_type,
            "note": "The DOI did not resolve to an HTML landing page.",
        }
    text = body.decode("utf-8", errors="replace")
    parser = PageLinks()
    parser.feed(text)
    candidates = []
    for href in parser.links:
        absolute = urljoin(final_url, href)
        if re.search(r"\.zip(?:$|[?#])|download|attachment|file|dataset", absolute, re.I):
            candidates.append(absolute)
    unique = list(dict.fromkeys(candidates))
    metadata = []
    for item in parser.meta:
        key = (item.get("name") or item.get("property") or "").lower()
        if key in {"citation_title", "citation_doi", "citation_pdf_url", "og:title", "og:url"}:
            metadata.append(item)
    return {
        "doi": doi,
        "final_url": final_url,
        "content_type": content_type,
        "archive_link_candidates": unique[:80],
        "metadata": metadata[:40],
        "html_bytes_inspected": len(body),
    }


def main() -> None:
    dois = sys.argv[1:] or ["10.34808/rcza-jy08", "10.34808/anq4-rn44"]
    results = []
    for doi in dois:
        try:
            results.append(inspect(doi))
        except Exception as error:
            results.append({"doi": doi, "error": f"{type(error).__name__}: {error}"})
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
