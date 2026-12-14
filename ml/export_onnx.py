#!/usr/bin/env python3
"""Export a trained LEGO MobileNetV3-Small classifier to ONNX."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torchvision import models


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("ml/models/lego-classifier.onnx"))
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    classes = checkpoint["classes"]
    model = models.mobilenet_v3_small(weights=None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(classes))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    image_size = int(checkpoint.get("image_size", 224))
    dummy = torch.zeros(1, 3, image_size, image_size)
    torch.onnx.export(
        model,
        dummy,
        str(args.output),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=args.opset,
        do_constant_folding=True,
        dynamo=False,  # use the stable TorchScript exporter; avoids onnxscript dependency
    )
    metadata = {
        "architecture": checkpoint.get("architecture", "mobilenet_v3_small"),
        "image_size": image_size,
        "classes": classes,
        "confidence_threshold": float(checkpoint.get("confidence_threshold", 0.0)),
        "validation_selective_precision": checkpoint.get("validation_selective_precision"),
        "validation_selective_coverage": checkpoint.get("validation_selective_coverage"),
        "class_to_idx": checkpoint["class_to_idx"],
        "normalization": {
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "output": "logits; apply softmax and a calibrated confidence threshold in the app",
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Exported {args.output}")


if __name__ == "__main__":
    main()
