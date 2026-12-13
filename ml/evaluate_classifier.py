#!/usr/bin/env python3
"""Evaluate a trained LEGO MobileNetV3 classifier on a held-out ImageFolder test set.

Reports top-1/top-5 accuracy, macro precision/recall/F1, per-class recall,
confusion matrix and average inference latency. The test set must contain
independent real photos and must not be used for model selection.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True, help="ImageFolder root: test/<part_id>/*.jpg")
    parser.add_argument("--output", type=Path, default=Path("ml/runs/evaluation.json"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
            else "cpu"
        )
    else:
        device = torch.device(args.device)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    classes = checkpoint["classes"]
    size = int(checkpoint.get("image_size", 224))
    transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    dataset = datasets.ImageFolder(args.test, transform=transform)
    if dataset.classes != classes:
        parser.error("Test class folders/order do not match the checkpoint class list")
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=device.type == "cuda"
    )

    model = models.mobilenet_v3_small(weights=None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(classes))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()

    class_count = len(classes)
    confusion = torch.zeros((class_count, class_count), dtype=torch.int64)
    total = top1 = top5 = 0
    elapsed = 0.0
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            logits = model(images)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed += time.perf_counter() - start
            predictions = logits.argmax(1)
            k = min(5, class_count)
            topk = logits.topk(k, dim=1).indices
            top1 += (predictions == labels).sum().item()
            top5 += (topk == labels[:, None]).any(1).sum().item()
            total += labels.numel()
            for actual, predicted in zip(labels.cpu(), predictions.cpu()):
                confusion[int(actual), int(predicted)] += 1

    per_class = {}
    precisions, recalls, f1s = [], [], []
    for index, name in enumerate(classes):
        tp = int(confusion[index, index])
        fp = int(confusion[:, index].sum()) - tp
        fn = int(confusion[index, :].sum()) - tp
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        per_class[name] = {
            "images": int(confusion[index, :].sum()),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    result = {
        "checkpoint": str(args.checkpoint),
        "test_directory": str(args.test),
        "device": str(device),
        "classes": class_count,
        "test_images": total,
        "top1_accuracy": top1 / max(total, 1),
        "top5_accuracy": top5 / max(total, 1),
        "macro_precision": sum(precisions) / max(class_count, 1),
        "macro_recall": sum(recalls) / max(class_count, 1),
        "macro_f1": sum(f1s) / max(class_count, 1),
        "mean_model_latency_ms_per_image": elapsed * 1000 / max(total, 1),
        "confusion_matrix": confusion.tolist(),
        "per_class": per_class,
        "warning": (
            "Latency excludes image decoding/preprocessing and is hardware-dependent. "
            "Metrics only estimate real-world performance if this is a genuinely "
            "independent real-photo test set with no capture-session or near-duplicate leakage."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("confusion_matrix", "per_class")}, indent=2))
    print(f"Full report: {args.output}")


if __name__ == "__main__":
    main()
