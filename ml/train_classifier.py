#!/usr/bin/env python3
"""Train a lightweight LEGO part classifier from an ImageFolder dataset.

Expected layout:
  dataset/train/<part_id>/*.jpg
  dataset/val/<part_id>/*.jpg
  dataset/test/<part_id>/*.jpg

The network is MobileNetV3-Small trained from scratch (no pretrained weights).
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Folder containing train/val/test")
    parser.add_argument("--output", type=Path, default=Path("ml/runs/lego-mobilenet-v1"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or mps")
    parser.add_argument("--pretrained", action="store_true", help="Initialize the feature extractor with ImageNet MobileNetV3-Small weights")
    parser.add_argument("--freeze-backbone-epochs", type=int, default=0, help="Freeze feature extractor for this many initial epochs")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.image_size < 64:
        parser.error("epochs, batch-size and image-size must be positive (image-size >= 64)")
    for split in ("train", "val", "test"):
        if not (args.data / split).is_dir():
            parser.error(f"Missing split folder: {args.data / split}")

    seed_everything(args.seed)
    device = choose_device(args.device)
    size = args.image_size
    train_tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(12),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.12),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_ds = datasets.ImageFolder(args.data / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(args.data / "val", transform=eval_tf)
    test_ds = datasets.ImageFolder(args.data / "test", transform=eval_tf)
    if len(train_ds.classes) < 2:
        parser.error("At least two part-ID folders/classes are required")
    if train_ds.class_to_idx != val_ds.class_to_idx or train_ds.class_to_idx != test_ds.class_to_idx:
        parser.error("train, val and test must contain exactly the same class folders")

    pin_memory = device.type == "cuda"
    loader_args = {"batch_size": args.batch_size, "num_workers": args.workers, "pin_memory": pin_memory}
    train_loader = DataLoader(train_ds, shuffle=True, **loader_args)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_args)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_args)

    initial_weights = models.MobileNet_V3_Small_Weights.DEFAULT if args.pretrained else None
    model = models.mobilenet_v3_small(weights=initial_weights)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(train_ds.classes))
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=2)

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "class_to_idx.json").write_text(
        json.dumps(train_ds.class_to_idx, indent=2), encoding="utf-8"
    )
    best_accuracy = -1.0
    stale_epochs = 0

    def evaluate(loader: DataLoader) -> tuple[float, float]:
        model.eval()
        total_loss = 0.0
        correct = 0
        count = 0
        with torch.no_grad():
            for images, labels in loader:
                images, labels = images.to(device), labels.to(device)
                logits = model(images)
                total_loss += criterion(logits, labels).item() * labels.size(0)
                correct += (logits.argmax(1) == labels).sum().item()
                count += labels.size(0)
        return total_loss / max(count, 1), correct / max(count, 1)

    if args.freeze_backbone_epochs < 0:
        parser.error("--freeze-backbone-epochs cannot be negative")

    for epoch in range(1, args.epochs + 1):
        freeze_backbone = args.pretrained and epoch <= args.freeze_backbone_epochs
        for parameter in model.features.parameters():
            parameter.requires_grad = not freeze_backbone
        model.train()
        running_loss = 0.0
        seen = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)
            seen += labels.size(0)

        val_loss, val_accuracy = evaluate(val_loader)
        scheduler.step(val_accuracy)
        print(
            f"epoch={epoch:03d} train_loss={running_loss / max(seen, 1):.4f} "
            f"val_loss={val_loss:.4f} val_top1={val_accuracy:.4f}"
        )
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            stale_epochs = 0
            torch.save({
                "state_dict": model.cpu().state_dict(),
                "classes": train_ds.classes,
                "class_to_idx": train_ds.class_to_idx,
                "image_size": size,
                "architecture": "mobilenet_v3_small",
                "pretrained": bool(args.pretrained),
            }, args.output / "best.pt")
            model.to(device)
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print("Early stopping: validation accuracy did not improve.")
                break

    checkpoint = torch.load(args.output / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])

    def collect_confidence(loader: DataLoader) -> tuple[list[float], list[bool]]:
        model.eval()
        confidences: list[float] = []
        correct_flags: list[bool] = []
        with torch.no_grad():
            for images, labels in loader:
                logits = model(images.to(device))
                probabilities = torch.softmax(logits, dim=1)
                confidence, prediction = probabilities.max(dim=1)
                confidences.extend(float(value) for value in confidence.cpu())
                correct_flags.extend(bool(value) for value in (prediction.cpu() == labels))
        return confidences, correct_flags

    # Calibrate a selective-prediction threshold on validation only.
    val_confidence, val_correct = collect_confidence(val_loader)
    threshold_candidates = sorted(set([0.0, *val_confidence]))
    calibrated = []
    for threshold in threshold_candidates:
        accepted = [ok for confidence, ok in zip(val_confidence, val_correct) if confidence >= threshold]
        coverage = len(accepted) / max(len(val_correct), 1)
        precision = sum(accepted) / max(len(accepted), 1)
        if coverage >= 0.20 and precision >= 0.95:
            calibrated.append((coverage, precision, threshold))
    if calibrated:
        coverage, selective_precision, confidence_threshold = max(calibrated)
    else:
        fallback = []
        for threshold in threshold_candidates:
            accepted = [ok for confidence, ok in zip(val_confidence, val_correct) if confidence >= threshold]
            coverage = len(accepted) / max(len(val_correct), 1)
            precision = sum(accepted) / max(len(accepted), 1)
            if coverage >= 0.20:
                fallback.append((precision, coverage, threshold))
        if fallback:
            selective_precision, coverage, confidence_threshold = max(fallback)
        else:
            confidence_threshold = 1.0
            coverage = 0.0
            selective_precision = 0.0

    checkpoint["confidence_threshold"] = float(confidence_threshold)
    checkpoint["validation_selective_precision"] = float(selective_precision)
    checkpoint["validation_selective_coverage"] = float(coverage)
    torch.save(checkpoint, args.output / "best.pt")

    test_loss, test_accuracy = evaluate(test_loader)
    test_confidence, test_correct = collect_confidence(test_loader)
    accepted_test = [
        ok for confidence, ok in zip(test_confidence, test_correct)
        if confidence >= confidence_threshold
    ]
    metrics = {
        "test_loss": test_loss,
        "test_top1_accuracy": test_accuracy,
        "test_selective_accuracy": sum(accepted_test) / max(len(accepted_test), 1),
        "test_selective_coverage": len(accepted_test) / max(len(test_correct), 1),
        "confidence_threshold": confidence_threshold,
        "validation_selective_precision": selective_precision,
        "validation_selective_coverage": coverage,
        "classes": len(train_ds.classes),
        "test_images": len(test_ds),
        "best_validation_top1_accuracy": best_accuracy,
        "device": str(device),
        "pretrained_initialization": bool(args.pretrained),
        "warning": "Confidence threshold is calibrated on known LEGO classes only; it is not an out-of-distribution detector. Metrics require independent real photos.",
    }
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
