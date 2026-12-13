#!/usr/bin/env python3
"""Prepare a real-photo LEGO classification dataset for ImageFolder training.

Expected source layout from the Most Wiedzy classification archive:
  SOURCE/photos/<official_part_id>/*.(jpg|jpeg|png)
Optionally SOURCE/renders/<official_part_id>/*, but real photos are the default.

Creates train/val/test/<part_id>/ copies and a manifest. Splits are stratified
per part ID and deterministic. Exact duplicate files are de-duplicated by SHA256.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Extracted dataset root")
    parser.add_argument("--output", type=Path, default=Path("data/lego-classification"))
    parser.add_argument("--source-kind", choices=("photos", "renders"), default="photos")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-images-per-class", type=int, default=3)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    test_ratio = 1.0 - args.train_ratio - args.val_ratio
    if args.min_images_per_class < 3:
        parser.error("--min-images-per-class must be at least 3")
    if args.train_ratio <= 0 or args.val_ratio <= 0 or test_ratio <= 0:
        parser.error("train/val/test ratios must all be greater than zero")

    source_root = args.source / args.source_kind
    if not source_root.is_dir():
        parser.error(f"Could not find source directory: {source_root}")
    if args.output.exists() and any(args.output.iterdir()):
        if not args.overwrite:
            parser.error(f"Output directory is not empty: {args.output} (use --overwrite)")
        shutil.rmtree(args.output)

    classes: dict[str, list[Path]] = {}
    duplicate_count = 0
    invalid_count = 0
    for class_dir in sorted(p for p in source_root.iterdir() if p.is_dir()):
        images: list[Path] = []
        class_hashes: set[str] = set()
        for path in sorted(class_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            try:
                digest = sha256(path)
            except OSError:
                invalid_count += 1
                continue
            if digest in class_hashes:
                duplicate_count += 1
                continue
            class_hashes.add(digest)
            images.append(path)
        if len(images) >= args.min_images_per_class:
            classes[class_dir.name] = images

    if len(classes) < 2:
        parser.error(
            "Fewer than two classes have enough images. Check the extracted archive and --source-kind."
        )

    rng = random.Random(args.seed)
    manifest = {
        "format": "lego-ai-builder-classification-split-v1",
        "source_kind": args.source_kind,
        "seed": args.seed,
        "ratios": {"train": args.train_ratio, "val": args.val_ratio, "test": test_ratio},
        "classes": {},
        "excluded_classes": sorted(
            p.name for p in source_root.iterdir()
            if p.is_dir() and p.name not in classes
        ),
        "exact_duplicates_removed": duplicate_count,
        "unreadable_files": invalid_count,
        "warning": (
            "Random per-image splits do not guarantee separation of near-duplicates or capture sessions. "
            "Review groups and preserve a separate real-world test set before claiming generalization."
        ),
    }

    totals = defaultdict(int)
    for class_name, paths in classes.items():
        rng.shuffle(paths)
        count = len(paths)
        train_count = max(1, int(round(count * args.train_ratio)))
        train_count = min(train_count, count - 2)
        val_count = max(1, int(round(count * args.val_ratio)))
        val_count = min(val_count, count - train_count - 1)
        val_end = train_count + val_count
        partitions = {
            "train": paths[:train_count],
            "val": paths[train_count:val_end],
            "test": paths[val_end:],
        }
        manifest["classes"][class_name] = {}
        for split, split_paths in partitions.items():
            destination = args.output / split / class_name
            destination.mkdir(parents=True, exist_ok=True)
            for index, src in enumerate(split_paths):
                target = destination / f"{index:06d}{src.suffix.lower()}"
                shutil.copy2(src, target)
            manifest["classes"][class_name][split] = len(split_paths)
            totals[split] += len(split_paths)

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({
        "classes": len(classes),
        "images": dict(totals),
        "exact_duplicates_removed": duplicate_count,
        "unreadable_files": invalid_count,
        "output": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
