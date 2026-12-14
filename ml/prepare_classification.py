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
    parser.add_argument("--max-images-per-class", type=int, default=0, help="Optional deterministic cap per class; 0 keeps all images")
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
        source_root = args.source
    if not source_root.is_dir():
        parser.error(f"Could not find source directory: {source_root}")
    if args.output.exists() and any(args.output.iterdir()):
        if not args.overwrite:
            parser.error(f"Output directory is not empty: {args.output} (use --overwrite)")
        shutil.rmtree(args.output)

    classes: dict[str, list[Path]] = {}
    duplicate_count = 0
    invalid_count = 0
    # Some Most Wiedzy archives are nested as category/official_part_id/*.jpg.
    # Use leaf folders containing images as classes, regardless of the category depth.
    for class_dir in sorted(p for p in source_root.rglob("*") if p.is_dir()):
        images: list[Path] = []
        class_hashes: set[str] = set()
        for path in sorted(class_dir.iterdir()):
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
        if images:
            classes.setdefault(class_dir.name, []).extend(images)

    for class_name, images in list(classes.items()):
        # Remove duplicates across category paths for the same part ID.
        unique_images = []
        seen_hashes = set()
        for path in images:
            digest = sha256(path)
            if digest not in seen_hashes:
                seen_hashes.add(digest)
                unique_images.append(path)
            else:
                duplicate_count += 1
        images = unique_images
        if args.max_images_per_class > 0 and len(images) > args.max_images_per_class:
            random.Random(f"{args.seed}:{class_name}").shuffle(images)
            images = images[:args.max_images_per_class]
        classes[class_name] = images

    classes = {name: images for name, images in classes.items() if len(images) >= args.min_images_per_class}


    if not classes:
        image_count = sum(
            1 for path in source_root.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        raise SystemExit(
            f"No class folders with at least {args.min_images_per_class} unique images found "
            f"under {source_root}. Image files discovered: {image_count}. "
            "Inspect the archive's folder layout before assigning labels."
        )

    rng = random.Random(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source": str(source_root),
        "seed": args.seed,
        "ratios": {"train": args.train_ratio, "val": args.val_ratio, "test": test_ratio},
        "max_images_per_class": args.max_images_per_class,
        "min_images_per_class": args.min_images_per_class,
        "duplicate_files_removed": duplicate_count,
        "unreadable_files_skipped": invalid_count,
        "classes": {},
        "splits": {"train": 0, "val": 0, "test": 0},
    }

    for split in ("train", "val", "test"):
        (args.output / split).mkdir(parents=True, exist_ok=True)

    for class_name in sorted(classes):
        images = list(classes[class_name])
        rng.shuffle(images)
        count = len(images)
        train_count = max(1, int(count * args.train_ratio))
        val_count = max(1, int(count * args.val_ratio))
        # Keep at least one sample for each split, even for the minimum class size.
        if train_count + val_count >= count:
            train_count = count - 2
            val_count = 1
        partitions = {
            "train": images[:train_count],
            "val": images[train_count:train_count + val_count],
            "test": images[train_count + val_count:],
        }
        manifest["classes"][class_name] = {
            split: len(paths) for split, paths in partitions.items()
        }
        for split, paths in partitions.items():
            target_dir = args.output / split / class_name
            target_dir.mkdir(parents=True, exist_ok=True)
            for index, source_path in enumerate(paths):
                suffix = source_path.suffix.lower()
                target_path = target_dir / f"{index:05d}_{source_path.stem}{suffix}"
                shutil.copy2(source_path, target_path)
                manifest["splits"][split] += 1

    manifest["class_count"] = len(classes)
    manifest["total_images"] = sum(manifest["splits"].values())
    manifest_path = args.output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "class_count": manifest["class_count"],
        "total_images": manifest["total_images"],
        "split_images": manifest["splits"],
        "duplicate_files_removed": duplicate_count,
        "unreadable_files_skipped": invalid_count,
        "manifest": str(manifest_path),
    }, indent=2))


if __name__ == "__main__":
    main()
