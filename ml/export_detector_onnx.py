#!/usr/bin/env python3
"""Export the trained one-class Faster R-CNN LEGO detector to ONNX.

The exported model accepts one RGB image as float32 [1, 3, 640, 640] in [0, 1]
and returns boxes in input-pixel coordinates, confidence scores, and class IDs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import onnx
import onnxruntime as ort
import torch
from torch import nn
from torchvision import models
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


class DetectorWrapper(nn.Module):
    def __init__(self, detector: nn.Module):
        super().__init__()
        self.detector = detector

    def forward(self, image: torch.Tensor):
        result = self.detector([image[0]])[0]
        return result["boxes"], result["scores"], result["labels"]


def build_detector(checkpoint_path: Path) -> tuple[nn.Module, dict]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    detector = models.detection.fasterrcnn_mobilenet_v3_large_fpn(
        weights=None,
        weights_backbone=None,
        min_size=640,
        max_size=1024,
    )
    in_features = detector.roi_heads.box_predictor.cls_score.in_features
    detector.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)
    detector.load_state_dict(checkpoint["state_dict"])
    detector.eval()
    return detector, checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("ml/runs/lego-detector/lego-detector.onnx"))
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    detector, checkpoint = build_detector(args.checkpoint)
    wrapper = DetectorWrapper(detector).eval()
    dummy = torch.rand(1, 3, args.image_size, args.image_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        wrapper,
        dummy,
        str(args.output),
        input_names=["image"],
        output_names=["boxes", "scores", "labels"],
        dynamic_axes={
            "boxes": {0: "num_detections"},
            "scores": {0: "num_detections"},
            "labels": {0: "num_detections"},
        },
        opset_version=args.opset,
        do_constant_folding=True,
        dynamo=False,
    )

    graph = onnx.load(str(args.output))
    onnx.checker.check_model(graph)
    session = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    sample = dummy.numpy()
    outputs = session.run(None, {"image": sample})
    boxes, scores, labels = outputs
    if boxes.ndim != 2 or boxes.shape[-1] != 4:
        raise RuntimeError(f"Unexpected ONNX boxes shape: {boxes.shape}")
    if scores.ndim != 1 or labels.ndim != 1 or len(boxes) != len(scores) or len(scores) != len(labels):
        raise RuntimeError("ONNX detector outputs have inconsistent dimensions")
    if not (torch.isfinite(torch.from_numpy(boxes)).all() and torch.isfinite(torch.from_numpy(scores)).all()):
        raise RuntimeError("ONNX detector returned non-finite values")

    metadata = {
        "architecture": checkpoint.get("architecture", "fasterrcnn_mobilenet_v3_large_fpn"),
        "input_name": "image",
        "input_shape": [1, 3, args.image_size, args.image_size],
        "input_color": "RGB",
        "input_range": [0.0, 1.0],
        "input_preprocessing": "letterbox to square; preserve aspect ratio and pad with ImageNet RGB mean so normalized padding is zero",
        "outputs": {"boxes": "xyxy input-pixel coordinates", "scores": "confidence", "labels": "1=lego_piece"},
        "score_threshold": checkpoint.get("score_threshold", 0.5),
        "iou_threshold": checkpoint.get("iou_threshold", 0.5),
        "max_detections": 100,
        "export_smoke_test": {
            "onnx_valid": True,
            "runtime": "onnxruntime CPU",
            "dummy_detection_count": int(len(scores)),
        },
        "warning": "One-class piece detector only; it does not identify LEGO part IDs. Test-set metrics are not COCO mAP.",
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    print(f"Exported {args.output}")


if __name__ == "__main__":
    main()
