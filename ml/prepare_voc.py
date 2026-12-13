#!/usr/bin/env python3
"""Convert PASCAL VOC LEGO detection annotations to a YOLO dataset.

Expected input: images and same-basename XML files, nested in any folders.
All annotated objects become one class: lego_piece. This is intentionally a
detector-only first stage; part-ID classification is a separate model/task.
"""
from __future__ import annotations

import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_annotation(xml_path: Path):
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    if size is None:
        raise ValueError(f"Missing <size> in {xml_path}")
    width = int(size.findtext("width", "0"))
    height = int(size.findtext("height", "0"))
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions in {xml_path}")

    boxes = []
    for obj in root.findall("object"):
        box = obj.find("bndbox")
        if box is None:
            continue
        x1 = float(box.findtext("xmin", "0"))
        y1 = float(box.findtext("ymin", "0"))
        x2 = float(box.findtext("xmax", "0"))
        y2 = float(box.findtext("ymax", "0"))
        x1, x2 = max(0.0, min(x1, width)), max(0.0, min(x2, width))
        y1, y2 = max(0.0, min(y1, height)), max(0.0, min(y2, height))
        if x2 <= x1 or y2 <= y1:
            continue
        cx, cy = ((x1 + x2) / 2) / width, ((y1 + y2) / 2) / height
        bw, bh = (x2 - x1) / width, (y2 - y1) / height
        boxes.append((cx, cy, bw, bh))
    return width, height, boxes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Extracted dataset folder")
    parser.add_argument("--output", type=Path, required=True, help="Output YOLO dataset folder")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train", type=float, default=0.8)
    parser.add_argument("--val", type=float, default=0.1)
    parser.add_argument("--max-images", type=int, default=0, help="Optional deterministic cap on annotated images; 0 keeps all")
    parser.add_argument("--max-side", type=int, default=1024, help="Resize images so the longest side is at most this many pixels")
    args = parser.parse_args()

    if not args.source.is_dir():
        parser.error(f"Source folder does not exist: {args.source}")
    if args.train <= 0 or args.val <= 0 or args.train + args.val >= 1:
        parser.error("train and val must be positive and sum to less than 1")

    pairs = []
    for image_path in args.source.rglob("*"):
        if image_path.is_file() and image_path.suffix.lower() in IMAGE_SUFFIXES:
            xml_path = image_path.with_suffix(".xml")
            if xml_path.exists():
                pairs.append((image_path, xml_path))
    pairs.sort(key=lambda pair: str(pair[0]).lower())
    if not pairs:
        raise SystemExit("No image/XML pairs found. Check the extracted dataset structure.")

    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    if args.max_images > 0:
        pairs = pairs[:args.max_images]
    if len(pairs) < 3:
        raise SystemExit("At least 3 annotated image/XML pairs are required for train/val/test splits.")
    train_end = min(max(1, round(len(pairs) * args.train)), len(pairs) - 2)
    val_count = max(1, round(len(pairs) * args.val))
    val_end = min(train_end + val_count, len(pairs) - 1)
    splits = {
        "train": pairs[:train_end],
        "val": pairs[train_end:val_end],
        "test": pairs[val_end:],
    }

    args.output.mkdir(parents=True, exist_ok=True)
    copied = 0
    empty = 0
    for split, items in splits.items():
        image_dir = args.output / "images" / split
        label_dir = args.output / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        for index, (image_path, xml_path) in enumerate(items):
            try:
                _, _, boxes = parse_annotation(xml_path)
            except (ET.ParseError, ValueError) as error:
                print(f"SKIP {xml_path}: {error}")
                continue
            if not boxes:
                empty += 1
            name = f"{split}_{index:06d}{image_path.suffix.lower()}"
            target_image = image_dir / name
            with Image.open(image_path) as source_image:
                image = source_image.convert("RGB")
                if args.max_side > 0 and max(image.size) > args.max_side:
                    scale = args.max_side / max(image.size)
                    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
                    image = image.resize(size, Image.Resampling.LANCZOS)
                image.save(target_image, quality=90, optimize=True)
            label_text = "".join(
                "0 " + " ".join(f"{value:.6f}" for value in box) + "\n"
                for box in boxes
            )
            (label_dir / f"{Path(name).stem}.txt").write_text(label_text, encoding="utf-8")
            copied += 1

    yaml_text = (
        f"path: {args.output.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        "names:\n"
        "  0: lego_piece\n"
    )
    (args.output / "data.yaml").write_text(yaml_text, encoding="utf-8")
    print(f"Converted {copied} image/XML pairs; {empty} images had no valid boxes.")
    print(f"Input pairs selected: {len(pairs)}; maximum image side: {args.max_side}px.")
    print(f"Dataset config: {args.output / 'data.yaml'}")
    print("Review the split and labels before training; this script does not assess annotation quality.")


if __name__ == "__main__":
    main()
