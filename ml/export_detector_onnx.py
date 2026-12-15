#!/usr/bin/env python3
"""Export the trained one-class Faster R-CNN LEGO detector to ONNX.

The exported model accepts one RGB image as float32 [1, 3, 640, 640] in [0, 1]
and returns boxes in input-pixel coordinates, confidence scores, and class IDs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from torchvision.transforms.functional import to_tensor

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
    # Keep browser inference bounded: Faster R-CNN's default 1,000 proposals
    # per stage are unnecessarily expensive for a single-image mobile scanner.
    detector.rpn._pre_nms_top_n["testing"] = 300
    detector.rpn._post_nms_top_n["testing"] = 100
    detector.roi_heads.detections_per_img = 50
    detector.eval()
    return detector, checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("ml/runs/lego-detector/lego-detector.onnx"))
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--validation-samples", type=Path, default=None)
    args = parser.parse_args()

    detector, checkpoint = build_detector(args.checkpoint)
    wrapper = DetectorWrapper(detector).eval()
    sample_paths = []
    if args.validation_samples and args.validation_samples.exists():
        sample_paths = sorted(
            path for path in args.validation_samples.rglob("*")
            if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )[:12]
        if not sample_paths:
            raise RuntimeError("Validation-samples folder exists but contains no real photos")

    def prepare_sample(path: Path) -> torch.Tensor:
        with Image.open(path) as source:
            image = source.convert("RGB")
        scale = min(args.image_size / image.width, args.image_size / image.height)
        resized = image.resize((
            max(1, round(image.width * scale)),
            max(1, round(image.height * scale)),
        ), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (args.image_size, args.image_size), (124, 116, 104))
        offset = ((args.image_size - resized.width) // 2, (args.image_size - resized.height) // 2)
        canvas.paste(resized, offset)
        return to_tensor(canvas).unsqueeze(0)

    # Torchvision Faster R-CNN's legacy ONNX exporter requires fixed input and
    # output shapes. Use a held-out real photo as the tracing example, and do
    # not mark post-NMS detection counts as dynamic axes.
    dummy = prepare_sample(sample_paths[0]) if sample_paths else torch.rand(1, 3, args.image_size, args.image_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        wrapper,
        dummy,
        str(args.output),
        input_names=["image"],
        output_names=["boxes", "scores", "labels"],
        opset_version=args.opset,
        do_constant_folding=True,
        dynamo=False,
    )

    graph = onnx.load(str(args.output))
    onnx.checker.check_model(graph)
    session = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    # Do not execute a random dummy image here: Faster R-CNN's proposal/ROI
    # graph can produce degenerate shapes for noise that never occur on natural
    # images. Validate runtime behavior on the held-out real photographs below.
    real_sample_parity = {"sample_count": 0, "max_box_abs_error": 0.0, "max_score_abs_error": 0.0}
    if args.validation_samples and args.validation_samples.exists():
        sample_paths = sorted(
            path for path in args.validation_samples.rglob("*")
            if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )[:12]
        max_box_error = 0.0
        max_score_error = 0.0
        for sample_path in sample_paths:
            sample = prepare_sample(sample_path).numpy()
            torch_boxes, torch_scores, _ = wrapper(torch.from_numpy(sample))
            onnx_boxes, onnx_scores, _ = session.run(None, {"image": sample})
            if torch_boxes.shape != onnx_boxes.shape or torch_scores.shape != onnx_scores.shape:
                raise RuntimeError(f"PyTorch/ONNX output shape mismatch for {sample_path.name}")
            box_error = float(np.max(np.abs(torch_boxes.detach().cpu().numpy() - onnx_boxes))) if onnx_boxes.size else 0.0
            score_error = float(np.max(np.abs(torch_scores.detach().cpu().numpy() - onnx_scores))) if onnx_scores.size else 0.0
            max_box_error = max(max_box_error, box_error)
            max_score_error = max(max_score_error, score_error)
            if not np.allclose(torch_boxes.detach().cpu().numpy(), onnx_boxes, atol=1e-3, rtol=1e-3):
                raise RuntimeError(f"PyTorch/ONNX box mismatch for real photo {sample_path.name}")
            if not np.allclose(torch_scores.detach().cpu().numpy(), onnx_scores, atol=1e-3, rtol=1e-3):
                raise RuntimeError(f"PyTorch/ONNX score mismatch for real photo {sample_path.name}")
        real_sample_parity = {
            "sample_count": len(sample_paths),
            "max_box_abs_error": max_box_error,
            "max_score_abs_error": max_score_error,
        }
        if not sample_paths:
            raise RuntimeError("Validation-samples folder exists but contains no real photos")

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
        "max_detections": 50,
        "rpn_pre_nms_top_n": 300,
        "rpn_post_nms_top_n": 100,
        "export_smoke_test": {
            "onnx_valid": True,
            "runtime": "onnxruntime CPU",
            "dummy_runtime_skipped": True,
            "real_sample_parity": real_sample_parity,
        },
        "warning": "One-class piece detector only; it does not identify LEGO part IDs. Test-set metrics are not COCO mAP.",
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    print(f"Exported {args.output}")


if __name__ == "__main__":
    main()
