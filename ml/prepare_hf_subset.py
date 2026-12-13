#!/usr/bin/env python3
"""Create a small, balanced ImageFolder subset from the public Hugging Face LEGO dataset.

This pipeline downloads only the rows needed for a first CPU baseline. It does not
require user photographs or manual archive downloads. The source images are synthetic
renders; metrics must never be presented as real-photo performance.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

from datasets import load_dataset
from PIL import Image


def label_name(value, feature) -> str:
    if isinstance(value, int) and feature is not None and hasattr(feature, "int2str"):
        return str(feature.int2str(value))
    if isinstance(value, dict):
        for key in ("name", "label", "id"):
            if key in value:
                return str(value[key])
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="pvrancx/legobricks")
    parser.add_argument("--output", type=Path, default=Path("data/hf-legobricks"))
    parser.add_argument("--max-rows", type=int, default=40000)
    parser.add_argument("--max-images", type=int, default=3000)
    parser.add_argument("--per-class", type=int, default=12)
    parser.add_argument("--buffer-size", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if min(args.max_rows, args.max_images, args.per_class, args.buffer_size) < 1:
        parser.error("All limits must be positive")

    random.seed(args.seed)
    staging = args.output.parent / f"{args.output.name}-staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.dataset} in streaming mode...")
    stream = load_dataset(args.dataset, split="train", streaming=True)
    label_feature = stream.features.get("label") if getattr(stream, "features", None) else None
    if hasattr(stream, "shuffle"):
        stream = stream.shuffle(seed=args.seed, buffer_size=args.buffer_size)

    counts: Counter[str] = Counter()
    saved: dict[str, list[Path]] = {}
    rows_seen = 0
    images_saved = 0

    for row in stream:
        rows_seen += 1
        if rows_seen > args.max_rows or images_saved >= args.max_images:
            break
        label = label_name(row.get("label", "unknown"), label_feature)
        if counts[label] >= args.per_class:
            continue
        image_value = row.get("image")
        if image_value is None:
            continue
        try:
            if isinstance(image_value, Image.Image):
                image = image_value.convert("RGB")
            elif isinstance(image_value, dict) and image_value.get("bytes"):
                import io
                image = Image.open(io.BytesIO(image_value["bytes"])).convert("RGB")
            elif isinstance(image_value, dict) and image_value.get("path"):
                image = Image.open(image_value["path"]).convert("RGB")
            else:
                continue
            image.thumbnail((256, 256))
            safe_label = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)[:80]
            class_dir = staging / safe_label
            class_dir.mkdir(parents=True, exist_ok=True)
            image_path = class_dir / f"{counts[label]:04d}.jpg"
            image.save(image_path, format="JPEG", quality=88, optimize=True)
            saved.setdefault(label, []).append(image_path)
            counts[label] += 1
            images_saved += 1
        except Exception as exc:
            print(f"Skipping unreadable image at row {rows_seen}: {exc}")

        if rows_seen % 2000 == 0:
            print(f"rows={rows_seen} saved={images_saved} classes={len(counts)}")

    # Only retain classes with enough examples for all three splits.
    eligible = {name: paths for name, paths in saved.items() if len(paths) >= 6}
    if len(eligible) < 2:
        raise RuntimeError(
            f"Not enough classes with >=6 examples. rows={rows_seen}, "
            f"images={images_saved}, class_counts={dict(counts)}"
        )

    if args.output.exists():
        shutil.rmtree(args.output)
    for split in ("train", "val", "test"):
        (args.output / split).mkdir(parents=True, exist_ok=True)

    manifest_classes = {}
    for class_name in sorted(eligible):
        paths = eligible[class_name][:]
        random.Random(f"{args.seed}:{class_name}").shuffle(paths)
        n = len(paths)
        n_val = max(1, round(n * 0.17))
        n_test = max(1, round(n * 0.17))
        n_train = n - n_val - n_test
        if n_train < 2:
            continue
        assignments = {
            "train": paths[:n_train],
            "val": paths[n_train:n_train + n_val],
            "test": paths[n_train + n_val:],
        }
        for split, split_paths in assignments.items():
            target_dir = args.output / split / class_name
            target_dir.mkdir(parents=True, exist_ok=True)
            for index, source in enumerate(split_paths):
                shutil.copy2(source, target_dir / f"{index:04d}.jpg")
        manifest_classes[class_name] = {split: len(items) for split, items in assignments.items()}

    shutil.rmtree(staging, ignore_errors=True)
    manifest = {
        "dataset": args.dataset,
        "source_license_declared": "apache-2.0",
        "source_type": "synthetic rendered LEGO part images",
        "seed": args.seed,
        "rows_examined": rows_seen,
        "images_saved_before_filtering": images_saved,
        "classes_retained": len(manifest_classes),
        "images_by_split": {
            split: sum(values[split] for values in manifest_classes.values())
            for split in ("train", "val", "test")
        },
        "class_counts": manifest_classes,
        "limitations": [
            "The source consists of synthetic renders, not photographs of physical LEGO pieces.",
            "The split is image-level; different rotations of the same 3D part may appear across splits.",
            "Metrics are a pipeline baseline only and do not estimate real-world iPhone-camera accuracy.",
            "The dataset viewer currently reports 216 label classes while the dataset card describes 1000; actual labels are enumerated from streamed records.",
        ],
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "class_counts"}, indent=2))


if __name__ == "__main__":
    main()
