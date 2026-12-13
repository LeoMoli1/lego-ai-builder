# LEGO AI Builder — ML preparation

This folder contains the first reproducible data-preparation step for a LEGO-piece detector.

## Scope

The current script converts PASCAL VOC XML bounding boxes into YOLO text labels. All annotated objects are mapped to one class, `lego_piece`. This model stage answers **where are the pieces?** It does not identify a part number or distinguish visually similar part types. Classification is a separate stage.

## Prepare a dataset

1. Download and extract a permitted copy of the *Tagged images with LEGO bricks* dataset from the institutional record linked in the research paper.
2. Keep the image files and their same-basename XML annotation files together. Nested folders are supported.
3. Use Python 3.10+:

```bash
python ml/prepare_voc.py --source /path/to/extracted-dataset --output ./data/lego-detection
```

The script creates `images/{train,val,test}`, `labels/{train,val,test}`, and `data.yaml`. The default split is 80/10/10 and is deterministic (seed 42). It only includes images with a matching XML file. Inspect the output and annotation quality before training.

## Important evaluation caveat

A random image split is a baseline, not a guarantee against near-duplicate leakage or session-level correlation. Before reporting metrics, group images from the same capture session or near-duplicate sequence into a single split where that metadata is available. Keep a separate test set made only of real photographs that were never used for training or model selection. Synthetic renders can supplement training but must not replace real-photo evaluation.

## Next stages

- Train and evaluate a lightweight detector using a framework and model license compatible with the intended app distribution.
- Train a separate classifier for part IDs using verified single-piece crops and a curated class mapping.
- Export a mobile-friendly model (for example ONNX) only after verifying conversion parity and iPhone Safari performance.
- Integrate on-device inference only after model weights, licensing, accuracy, confidence thresholds, and offline behavior are verified.

No trained weights are included. The app must continue to label its current photo workflow as assisted scanning until a model has passed real-photo evaluation.

## Dataset and attribution

Research reference: Boiński, *Photos and rendered images of LEGO bricks*, Scientific Data (2023), https://doi.org/10.1038/s41597-023-02682-2.

The article describes several distinct data records. Check the terms and licensing of the specific data record and any third-party materials before downloading, training, redistributing images, or publishing model weights. Do not assume the article's publication license automatically governs every embedded or linked dataset asset.
