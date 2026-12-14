#!/usr/bin/env python3
"""Train a one-class LEGO-piece detector from the YOLO dataset made by prepare_voc.py.

This model detects piece locations only. It does not predict LEGO part IDs.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from PIL import Image, ImageEnhance
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


class YoloDetectionDataset(Dataset):
    def __init__(self, root: Path, split: str):
        self.images = sorted((root / "images" / split).glob("*"))
        self.labels = root / "labels" / split
        self.to_tensor = transforms.ToTensor()
        if not self.images:
            raise ValueError(f"No images found in {root / 'images' / split}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        path = self.images[index]
        with Image.open(path) as source:
            image = source.convert("RGB")
            width, height = image.size
        label_path = self.labels / f"{path.stem}.txt"
        boxes = []
        if label_path.exists():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                values = line.split()
                if len(values) != 5:
                    continue
                _, cx, cy, bw, bh = map(float, values)
                x1 = max(0.0, (cx - bw / 2) * width)
                y1 = max(0.0, (cy - bh / 2) * height)
                x2 = min(float(width), (cx + bw / 2) * width)
                y2 = min(float(height), (cy + bh / 2) * height)
                if x2 > x1 and y2 > y1:
                    boxes.append([x1, y1, x2, y2])

        # Camera-domain augmentation: vary lighting and color, and mirror scenes
        # while keeping every box aligned with its LEGO object.
        if split == "train":
            if random.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                boxes = [[width - x2, y1, width - x1, y2] for x1, y1, x2, y2 in boxes]
            if random.random() < 0.8:
                image = ImageEnhance.Brightness(image).enhance(random.uniform(0.75, 1.25))
                image = ImageEnhance.Contrast(image).enhance(random.uniform(0.8, 1.2))
                image = ImageEnhance.Color(image).enhance(random.uniform(0.8, 1.2))
        tensor = self.to_tensor(image)
        box_tensor = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        target = {
            "boxes": box_tensor,
            "labels": torch.ones((len(boxes),), dtype=torch.int64),
            "image_id": torch.tensor([index]),
            "area": (box_tensor[:, 2] - box_tensor[:, 0]) * (box_tensor[:, 3] - box_tensor[:, 1]),
            "iscrowd": torch.zeros((len(boxes),), dtype=torch.int64),
        }
        return tensor, target


def collate_fn(batch):
    return tuple(zip(*batch))


def box_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if a.numel() == 0 or b.numel() == 0:
        return torch.zeros((a.shape[0], b.shape[0]))
    top_left = torch.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = (bottom_right - top_left).clamp(min=0)
    intersection = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return intersection / (area_a[:, None] + area_b[None, :] - intersection).clamp(min=1e-8)


def evaluate(model, loader, device, score_threshold: float, iou_threshold: float):
    model.eval()
    tp = fp = fn = 0
    with torch.no_grad():
        for images, targets in loader:
            predictions = model([image.to(device) for image in images])
            for prediction, target in zip(predictions, targets):
                keep = prediction["scores"].cpu() >= score_threshold
                predicted_boxes = prediction["boxes"].cpu()[keep]
                actual_boxes = target["boxes"]
                overlaps = box_iou(predicted_boxes, actual_boxes)
                matched_actual = set()
                # Match highest-confidence detections first; each ground-truth box can match once.
                for pred_index in range(len(predicted_boxes)):
                    if overlaps.shape[1] == 0:
                        fp += 1
                        continue
                    available = [
                        j for j in range(overlaps.shape[1]) if j not in matched_actual
                    ]
                    if not available:
                        fp += 1
                        continue
                    candidate_ious = overlaps[pred_index, available]
                    best_offset = int(candidate_ious.argmax())
                    actual_index = available[best_offset]
                    if candidate_ious[best_offset].item() >= iou_threshold:
                        tp += 1
                        matched_actual.add(actual_index)
                    else:
                        fp += 1
                fn += len(actual_boxes) - len(matched_actual)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="YOLO dataset folder from prepare_voc.py")
    parser.add_argument("--output", type=Path, default=Path("ml/runs/lego-detector-v1"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=0.0002)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--pretrained", action="store_true", help="Initialize detector from COCO-pretrained Faster R-CNN weights")
    parser.add_argument("--freeze-backbone-epochs", type=int, default=0, help="Freeze the feature backbone for the initial epochs")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch-size must be positive")
    if args.freeze_backbone_epochs < 0:
        parser.error("--freeze-backbone-epochs cannot be negative")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")

    train_ds = YoloDetectionDataset(args.data, "train")
    val_ds = YoloDetectionDataset(args.data, "val")
    test_ds = YoloDetectionDataset(args.data, "test")
    loader_args = {"batch_size": args.batch_size, "num_workers": args.workers, "collate_fn": collate_fn}
    train_loader = DataLoader(train_ds, shuffle=True, **loader_args)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_args)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_args)

    detector_weights = (
        models.detection.FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
        if args.pretrained else None
    )
    model = models.detection.fasterrcnn_mobilenet_v3_large_fpn(
        weights=detector_weights,
        weights_backbone=None if args.pretrained else None,
        min_size=640,
        max_size=1024,
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)
    model = model.to(device)

    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate, weight_decay=1e-4,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0
    stale = 0

    for epoch in range(1, args.epochs + 1):
        freeze_backbone = args.pretrained and epoch <= args.freeze_backbone_epochs
        for parameter in model.backbone.parameters():
            parameter.requires_grad = not freeze_backbone
        model.train()
        running = 0.0
        steps = 0
        for images, targets in train_loader:
            images = [image.to(device) for image in images]
            targets = [{key: value.to(device) for key, value in target.items()} for target in targets]
            losses = model(images, targets)
            loss = sum(losses.values())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running += float(loss.detach())
            steps += 1

        val_metrics = evaluate(model, val_loader, device, args.score_threshold, args.iou_threshold)
        print(f"epoch={epoch:03d} train_loss={running / max(steps, 1):.4f} val={json.dumps(val_metrics)}")
        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            stale = 0
            torch.save({
                "state_dict": model.cpu().state_dict(),
                "architecture": "fasterrcnn_mobilenet_v3_large_fpn",
                "classes": ["background", "lego_piece"],
                "score_threshold": args.score_threshold,
                "iou_threshold": args.iou_threshold,
                "pretrained_coco_initialization": bool(args.pretrained),
            }, args.output / "best.pt")
            model.to(device)
        else:
            stale += 1
            if stale >= args.patience:
                print("Early stopping: validation F1 did not improve.")
                break

    checkpoint = torch.load(args.output / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])

    # Select the operating confidence threshold on validation only; keep test data untouched.
    threshold_results = []
    for threshold in (0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90):
        metrics = evaluate(model, val_loader, device, threshold, args.iou_threshold)
        threshold_results.append({"threshold": threshold, **metrics})
    selected = max(
        threshold_results,
        key=lambda item: (item["f1"], item["precision"], item["recall"]),
    )
    checkpoint["score_threshold"] = selected["threshold"]
    torch.save(checkpoint, args.output / "best.pt")
    test_metrics = evaluate(model, test_loader, device, selected["threshold"], args.iou_threshold)
    report = {
        "test": test_metrics,
        "test_images": len(test_ds),
        "selected_score_threshold": selected["threshold"],
        "validation_threshold_sweep": threshold_results,
        "architecture": checkpoint["architecture"],
        "pretrained_coco_initialization": checkpoint["pretrained_coco_initialization"],
        "warning": "Threshold selected on validation data only. Test metrics are valid only for a clean, independent test set. This is a one-class detector, not part-ID recognition. Precision/recall/F1 at fixed IoU are not COCO mAP.",
    }
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
