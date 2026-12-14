#!/usr/bin/env python3
"""Build a compact, provenance-aware Rebrickable lookup for model classes."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from datetime import datetime, timezone
from pathlib import Path


def read_csv_gz(path: Path) -> list[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="lego-classifier.json")
    parser.add_argument("--parts", type=Path, required=True, help="Rebrickable parts.csv.gz")
    parser.add_argument("--categories", type=Path, required=True, help="Rebrickable part_categories.csv.gz")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    model = json.loads(args.model.read_text(encoding="utf-8"))
    classes = model.get("classes")
    if not isinstance(classes, list) or not classes or not all(isinstance(item, str) for item in classes):
        raise SystemExit("Model metadata does not contain a valid classes list.")

    categories = {
        row["id"]: row["name"]
        for row in read_csv_gz(args.categories)
        if row.get("id") and row.get("name")
    }
    parts_by_num: dict[str, dict[str, str]] = {}
    for row in read_csv_gz(args.parts):
        part_num = row.get("part_num", "").strip()
        name = row.get("name", "").strip()
        if part_num and name:
            parts_by_num[part_num] = {
                "partNum": part_num,
                "name": name,
                "category": categories.get(row.get("part_cat_id", ""), "Categoria non disponibile"),
            }

    records: dict[str, dict] = {}
    matched = alias_groups = missing = 0
    for class_id in classes:
        exact = parts_by_num.get(class_id)
        if exact:
            records[class_id] = {
                "status": "matched",
                "candidates": [exact],
            }
            matched += 1
            continue

        # Some dataset folders intentionally combine visually related IDs.
        # Keep all candidates visible; never collapse them into one asserted identity.
        candidate_ids = [item for item in class_id.split("_") if item]
        candidates = [parts_by_num[item] for item in candidate_ids if item in parts_by_num]
        if len(candidates) >= 2:
            records[class_id] = {
                "status": "alias_group",
                "candidates": candidates,
            }
            alias_groups += 1
        else:
            records[class_id] = {
                "status": "not_found",
                "candidates": candidates,
            }
            missing += 1

    output = {
        "version": 1,
        "source": "Rebrickable public parts.csv and part_categories.csv",
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "classCount": len(classes),
        "counts": {
            "matched": matched,
            "aliasGroups": alias_groups,
            "notFound": missing,
        },
        "parts": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, separators=(",", ":")) + "\\n", encoding="utf-8")
    print(json.dumps({"classCount": len(classes), **output["counts"], "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
