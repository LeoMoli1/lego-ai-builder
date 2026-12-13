#!/usr/bin/env python3
"""Check ONNX Runtime parity against the trained PyTorch classifier on held-out images."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("ml/runs/onnx-validation.json"))
    args = parser.parse_args()

    onnx.checker.check_model(onnx.load(str(args.onnx)))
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
        raise RuntimeError("Test class order does not match checkpoint class order")
    if len(dataset) == 0:
        raise RuntimeError("Held-out test split is empty")

    model = models.mobilenet_v3_small(weights=None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(classes))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    session = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    indices = list(range(min(16, len(dataset))))
    max_abs_error = 0.0
    matching_top1 = 0
    compared = 0
    for start in range(0, len(indices), 8):
        batch = [dataset[i][0] for i in indices[start:start + 8]]
        tensor = torch.stack(batch)
        with torch.inference_mode():
            torch_logits = model(tensor).cpu().numpy()
        onnx_logits = session.run(None, {input_name: tensor.numpy()})[0]
        max_abs_error = max(max_abs_error, float(np.max(np.abs(torch_logits - onnx_logits))))
        matching_top1 += int((torch_logits.argmax(1) == onnx_logits.argmax(1)).sum())
        compared += len(batch)

    result = {
        "onnx_model": str(args.onnx),
        "test_images_compared": compared,
        "top1_prediction_agreement": matching_top1 / max(compared, 1),
        "max_absolute_logit_error": max_abs_error,
        "onnx_graph_valid": True,
        "note": "Numerical parity check on a small CPU batch; not an iPhone Safari performance test.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if result["top1_prediction_agreement"] < 0.99 or max_abs_error > 1e-3:
        raise SystemExit("ONNX/PyTorch parity check failed")


if __name__ == "__main__":
    main()
