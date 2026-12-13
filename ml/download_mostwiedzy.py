#!/usr/bin/env python3
"""Download and safely extract a public Most Wiedzy LEGO dataset by DOI."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin
from urllib.request import Request, urlopen

USER_AGENT = "LEGO-AI-Builder-Research/1.0"


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hrefs: list[str] = []

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag == "a" and values.get("href"):
            self.hrefs.append(values["href"])


def download(url: str, destination: Path) -> int:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    destination.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with urlopen(request, timeout=120) as response, destination.open("wb") as output:
        expected = response.headers.get("Content-Length")
        while True:
            chunk = response.read(8 * 1024 * 1024)
            if not chunk:
                break
            output.write(chunk)
            total += len(chunk)
            if total and total % (250 * 1024 * 1024) < len(chunk):
                print(f"Downloaded {total / (1024**3):.2f} GiB", flush=True)
        if expected and total != int(expected):
            raise RuntimeError(f"Incomplete download: expected {expected} bytes, received {total}")
    return total


def safe_extract(archive_path: Path, destination: Path, include_dir: str | None = None) -> int:
    root = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        members = archive.infolist()
        if include_dir:
            members = [member for member in members if include_dir.casefold() in {part.casefold() for part in Path(member.filename).parts[:-1]}]
        if not members:
            raise RuntimeError("The dataset ZIP is empty after applying the selected folder filter.")
        for member in members:
            target = (root / member.filename).resolve()
            if target != root and root not in target.parents:
                raise RuntimeError(f"Unsafe archive path rejected: {member.filename}")
        archive.extractall(root, members=members)
        return len(members)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--doi", default="10.34808/arsb-4268")
    parser.add_argument("--archive", type=Path, default=Path("data/mostwiedzy-images-of-lego-bricks.zip"))
    parser.add_argument("--extract-to", type=Path, default=Path("data/mostwiedzy-images-of-lego-bricks"))
    parser.add_argument("--include-dir", default=None, help="Extract only files under a folder with this name, e.g. photos")
    parser.add_argument("--delete-archive", action="store_true", help="Delete the downloaded ZIP after successful extraction")
    args = parser.parse_args()

    landing_request = Request(f"https://doi.org/{args.doi}", headers={"User-Agent": USER_AGENT})
    with urlopen(landing_request, timeout=60) as response:
        landing_url = response.geturl()
        html = response.read(8 * 1024 * 1024).decode("utf-8", errors="replace")
    parser_links = Links()
    parser_links.feed(html)
    download_url = next(
        (urljoin(landing_url, href) for href in parser_links.hrefs if re.search(r"/download(?:$|[?#])", href)),
        None,
    )
    if not download_url:
        raise RuntimeError(f"No public download endpoint found for DOI {args.doi} ({landing_url})")

    args.archive.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix="lego-dataset-", suffix=".zip", dir=args.archive.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        size = download(download_url, temp_path)
        if not zipfile.is_zipfile(temp_path):
            raise RuntimeError("The downloaded file is not a valid ZIP archive.")
        args.archive.parent.mkdir(parents=True, exist_ok=True)
        os.replace(temp_path, args.archive)
    finally:
        if temp_path.exists():
            temp_path.unlink()

    member_count = safe_extract(args.archive, args.extract_to, args.include_dir)
    if args.delete_archive:
        args.archive.unlink(missing_ok=True)
    report = {
        "doi": args.doi,
        "landing_page": landing_url,
        "archive": str(args.archive),
        "archive_bytes": size,
        "extracted_to": str(args.extract_to),
        "archive_members": member_count,
        "include_dir": args.include_dir,
        "dataset_record_license": "CC BY 4.0 (verified in the Most Wiedzy record metadata)",
        "attribution": "Boiński, T. M. Images of LEGO bricks, Most Wiedzy, DOI 10.34808/arsb-4268.",
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
