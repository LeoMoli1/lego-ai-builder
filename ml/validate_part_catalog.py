#!/usr/bin/env python3
"""Validate the generated Rebrickable lookup against classifier metadata."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Classifier metadata JSON")
    parser.add_argument("--catalog", type=Path, required=True, help="Generated part catalog JSON")
    args = parser.parse_args()

    model = json.loads(args.model.read_text(encoding="utf-8"))
    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    classes = model.get("classes")
    parts = catalog.get("parts")
    counts = catalog.get("counts")

    if not isinstance(classes, list) or not classes or not all(isinstance(item, str) and item for item in classes):
        raise SystemExit("Classifier metadata has no valid non-empty classes list.")
    if len(classes) != len(set(classes)):
        raise SystemExit("Classifier metadata contains duplicate class IDs.")
    if not isinstance(parts, dict) or set(parts) != set(classes):
        raise SystemExit("Catalog keys do not exactly match the classifier classes.")
    if catalog.get("classCount") != len(classes):
        raise SystemExit("Catalog classCount does not match classifier metadata.")
    if not isinstance(counts, dict):
        raise SystemExit("Catalog counts object is missing.")

    actual = {"matched": 0, "aliasGroups": 0, "notFound": 0}
    for class_id, entry in parts.items():
        if not isinstance(entry, dict):
            raise SystemExit(f"Invalid catalog entry for class {class_id!r}.")
        status = entry.get("status")
        candidates = entry.get("candidates")
        if status not in {"matched", "alias_group", "not_found"} or not isinstance(candidates, list):
            raise SystemExit(f"Invalid status or candidates for class {class_id!r}.")
        if status == "matched":
            if len(candidates) != 1:
                raise SystemExit(f"Matched class {class_id!r} must have exactly one candidate.")
            actual["matched"] += 1
        elif status == "alias_group":
            if len(candidates) < 2:
                raise SystemExit(f"Alias group {class_id!r} must have at least two candidates.")
            actual["aliasGroups"] += 1
        else:
            if len(candidates) > 1:
                raise SystemExit(f"Unmatched class {class_id!r} has an invalid candidate list.")
            actual["notFound"] += 1

        seen = set()
        for candidate in candidates:
            if not isinstance(candidate, dict):
                raise SystemExit(f"Invalid candidate in class {class_id!r}.")
            part_num, name, category = (candidate.get(key) for key in ("partNum", "name", "category"))
            if not all(isinstance(value, str) and value.strip() for value in (part_num, name, category)):
                raise SystemExit(f"Incomplete candidate metadata in class {class_id!r}.")
            if part_num in seen:
                raise SystemExit(f"Duplicate candidate {part_num!r} in class {class_id!r}.")
            seen.add(part_num)

    if counts != actual:
        raise SystemExit(f"Catalog summary counts mismatch: expected {actual}, got {counts}.")
    if sum(actual.values()) != len(classes):
        raise SystemExit("Catalog status totals do not equal the classifier class count.")

    print(json.dumps({"status": "passed", "classes": len(classes), **actual}, indent=2))


if __name__ == "__main__":
    main()
