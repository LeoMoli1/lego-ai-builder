#!/usr/bin/env python3
"""Audit an ImageFolder-style LEGO classification dataset before training.

Checks class-folder consistency, empty classes, unreadable images, exact
duplicate files, and exact-image leakage across train/validation/test splits.
This does not detect perceptual duplicates or images from the same capture
session.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_image(path: Path) -> tuple[str | None, str | None]:
    try:
        with Image.open(path) as image:
            image.verify()
        return sha256(path), None
    except Exception as error:  # PIL raises several format-specific exceptions
        return None, str(error)


def class_name_for(path: Path, split_root: Path) -> str:
    return path.relative_to(split_root).parts[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Dataset root with train/val/test")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path")
    parser.add_argument(
        "--fail-on-leakage",
        action="store_true",
        help="Exit with status 1 when an exact image appears in multiple splits",
    )
    args = parser.parse_args()

    split_names = ("train", "val", "test")
    split_roots: dict[str, Path] = {}
    split_classes: dict[str, set[str]] = {}
    split_files: dict[str, list[Path]] = {}
    for split in split_names:
        root = args.data / split
        if not root.is_dir():
            parser.error(f"Missing split directory: {root}")
        split_roots[split] = root
        split_classes[split] = {p.name for p in root.iterdir() if p.is_dir()}
        split_files[split] = sorted(
            p for p in root.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )

    reference_classes = split_classes["train"]
    class_mismatches = {
        split: {
            "missing": sorted(reference_classes - split_classes[split]),
            "extra": sorted(split_classes[split] - reference_classes),
        }
        for split in split_names if split != "train"
    }
    class_counts: dict[str, dict[str, int]] = {}
    empty_classes: dict[str, list[str]] = {}
    for split in split_names:
        counts = Counter(class_name_for(path, split_roots[split]) for path in split_files[split])
        class_counts[split] = {name: counts.get(name, 0) for name in sorted(reference_classes)}
        empty_classes[split] = sorted(
            name for name in reference_classes if counts.get(name, 0) == 0
        )

    hash_locations: dict[str, list[dict[str, str]]] = defaultdict(list)
    unreadable: list[dict[str, str]] = []
    for split, paths in split_files.items():
        for path in paths:
            digest, error = inspect_image(path)
            if error:
                unreadable.append({"path": str(path), "error": error})
            elif digest:
                hash_locations[digest].append({
                    "split": split,
                    "class": class_name_for(path, split_roots[split]),
                    "path": str(path),
                })

    cross_split_duplicates = []
    same_split_duplicates = []
    for digest, locations in hash_locations.items():
        splits = {item["split"] for item in locations}
        if len(splits) > 1:
            cross_split_duplicates.append({"sha256": digest, "files": locations})
        elif len(locations) > 1:
            same_split_duplicates.append({"sha256": digest, "files": locations})

    report = {
        "dataset": str(args.data),
        "classes": len(reference_classes),
        "class_folder_mismatches": class_mismatches,
        "empty_classes_by_split": empty_classes,
        "image_counts": {split: len(paths) for split, paths in split_files.items()},
        "class_counts": class_counts,
        "unreadable_images": unreadable,
        "exact_duplicates_within_split": same_split_duplicates,
        "exact_duplicates_across_splits": cross_split_duplicates,
        "warning": (
            "A clean exact-hash audit does not rule out perceptual duplicates, "
            "near-identical crops, or capture-session leakage. Keep capture sessions "
            "together and reserve a separately collected real-photo test set."
        ),
    }
    serialized = json.dumps(report, indent=2)
    print(serialized)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")

    has_folder_mismatch = any(
        item["missing"] or item["extra"] for item in class_mismatches.values()
    )
    has_empty_split = any(not split_files[split] for split in split_names)
    has_empty_classes = any(empty_classes[split] for split in split_names)
    has_cross_split_leakage = bool(cross_split_duplicates)
    if has_folder_mismatch or has_empty_split or has_empty_classes or unreadable:
        raise SystemExit(2)
    if args.fail_on_leakage and has_cross_split_leakage:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
