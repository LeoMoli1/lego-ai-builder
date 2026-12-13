# LEGO AI Builder — ML preparation

This folder contains a reproducible first machine-learning pipeline. The app does not yet ship trained weights.

## Model design

The first classifier baseline is **MobileNetV3-Small**, trained with PyTorch/torchvision. The training script supports both training from scratch and optional ImageNet-pretrained initialization (`--pretrained`), with optional initial backbone freezing (`--freeze-backbone-epochs`). The Colab notebook uses pretrained initialization as a practical baseline for a dataset with relatively few real photographs per part ID. It is intentionally compact and suitable for later ONNX conversion. It classifies a crop that already contains one LEGO piece; it does not locate multiple pieces in a full photograph. Detection and classification remain separate tasks.

The classifier's output classes are the folder names (ideally verified LEGO part IDs). Color is not part of the class label and should be estimated separately. The app must retain an "uncertain/unknown" outcome rather than forcing a prediction.

## Prepare a classification dataset

Arrange verified single-piece crops into the following structure. Each folder name must be a stable part ID:

```text
data/lego-classification/
  train/
    3001/
    3002/
  val/
    3001/
    3002/
  test/
    3001/
    3002/
```

All three splits must contain the same class folders. Prefer the real-photo classification dataset described in the research paper. If the source also contains synthetic renders, keep track of them and do not let render-only evaluation stand in for real-photo performance.

Before training, inspect the class mapping and remove incorrect crops. Keep near-duplicate images and photos from the same capture session in only one split. The final test split should contain real photographs that are never used for training, augmentation, threshold selection, or model selection.

## Audit before training

Run the integrity audit after preparing the split and before training:

```bash
python ml/audit_dataset.py --data data/lego-classification --output ml/runs/dataset-audit.json --fail-on-leakage
```

It checks class-folder consistency, unreadable images and exact SHA256 duplicates within/across splits. A non-zero exit code indicates a structural problem or, when `--fail-on-leakage` is set, exact duplicate leakage across splits. A clean report does **not** rule out perceptual duplicates or photos from the same capture session; group those manually and keep a separate real-world test set.

## Train

Install dependencies. Choose a PyTorch build for your machine from the official PyTorch installation selector, then install the remaining packages:

```bash
python -m pip install -r ml/requirements.txt
python ml/train_classifier.py --data data/lego-classification --epochs 30 --batch-size 32
```

The script automatically selects CUDA, Apple Silicon MPS, or CPU. It writes the best validation checkpoint, class mapping and test metrics to `ml/runs/lego-mobilenet-v1/`. Training from scratch may take a long time on CPU; a GPU is recommended for the full dataset.

## Export for browser inference

After a successful training run:

```bash
python -m pip install onnx
python ml/export_onnx.py --checkpoint ml/runs/lego-mobilenet-v1/best.pt
```

This creates an ONNX model and a JSON sidecar containing class order and preprocessing metadata. ONNX export is not proof of iPhone Safari compatibility: verify numerical parity, memory use, latency and offline inference on the actual device before integrating it into the PWA.

## Evaluate the held-out real-photo test set

After training, run the detailed evaluation on the untouched test split:

```bash
python ml/evaluate_classifier.py --checkpoint ml/runs/lego-mobilenet-v1/best.pt --test data/lego-classification/test --output ml/runs/lego-mobilenet-v1/evaluation.json
```

The report includes top-1/top-5 accuracy, macro precision/recall/F1, per-class results, a confusion matrix and model-only latency on the selected training device. This latency is not an iPhone measurement and excludes browser image decoding and preprocessing. Never use the final test report to tune the model.

## iPhone browser validation

ONNX Runtime Web documents its WebAssembly backend as supported on Safari for iOS. Its WebGPU backend is not listed as supported on Safari for iOS, so the first iPhone target should be WASM, not WebGPU. This is a platform support statement, not proof that this particular model meets performance or memory targets.

After exporting ONNX, validate on the actual iPhone and Safari version: compare browser logits with PyTorch on the same image, run a batch of varied real photos, record cold-start and warm inference latency, check peak memory and confirm inference after enabling airplane mode with the PWA already installed/cached. Keep the model out of the production app until those checks pass.

## Detection remains separate

`prepare_voc.py` converts PASCAL VOC boxes into a one-class YOLO dataset for a detector. It answers "where is a piece?" only. No detector training weights are included yet. Do not treat the classifier as a full-photo detector.

## Evaluation and limitations

The classifier evaluation script reports top-1/top-5 accuracy, macro precision/recall/F1, per-class results, confusion analysis and model-only latency. These metrics are meaningful only when the test set is independent and consists of real photographs. Calibration and a manually collected iPhone test set are still required before considering the model production-ready.

A random split is a baseline, not a guarantee against near-duplicate leakage or session-level correlation. Group images from the same capture session or near-duplicate sequence into one split wherever possible.

## Dataset and attribution

Research reference: Boiński, *Photos and rendered images of LEGO bricks*, Scientific Data (2023), https://doi.org/10.1038/s41597-023-02682-2.

The article describes multiple distinct datasets hosted by Most Wiedzy. Verify the terms for the specific data record and any third-party materials before downloading, training, redistributing images or publishing model weights. Do not assume the article's publication license automatically governs every asset in every linked dataset.

## Prepare the published classification archive

The paper describes a classification archive with part-ID folders and separate `photos/` and `renders/` directories. For the first baseline, prepare **real photos only**:

```bash
python ml/prepare_classification.py --source /path/to/extracted/archive --source-kind photos --output data/lego-classification
```

The script performs exact-file SHA256 de-duplication, keeps classes with at least three images, and creates deterministic stratified train/validation/test folders. It does not claim to detect perceptual duplicates or separate capture sessions. Inspect `manifest.json` and the audit report before training. Do not mix renders into the real-photo test split.

## Train the one-class detector

The detector is a separate Faster R-CNN MobileNetV3-FPN model. It locates LEGO pieces but does not identify their part IDs. First prepare the VOC annotations:

```bash
python ml/prepare_voc.py --source /path/to/tagged-photos --output data/lego-detection
python ml/train_detector.py --data data/lego-detection --epochs 20 --batch-size 2 --pretrained --freeze-backbone-epochs 2
```

The detector can initialize from COCO-pretrained Faster R-CNN weights with `--pretrained`; `--freeze-backbone-epochs 2` optionally freezes the feature backbone during the first two epochs. The training script reports precision, recall and F1 at a configurable confidence and IoU threshold. These fixed-threshold metrics are not COCO mAP. Inspect annotations and test on a genuinely independent set of real photographs. The detector checkpoint is a PyTorch model and is not yet integrated into browser inference.


## Google Colab GPU workflow

A guided notebook is available at [LEGO_AI_Builder_Colab_Training.ipynb](./LEGO_AI_Builder_Colab_Training.ipynb). Open it in Google Colab and select a GPU runtime. The classification path requires the MostWiedzy classification ZIP (DOI `10.34808/rcza-jy08`); the optional detector path requires the separately published tagged-image ZIP (DOI `10.34808/anq4-rn44`). The notebook prepares the real-photo split, audits it, trains MobileNetV3-Small, evaluates the held-out split, exports/checks ONNX and compares PyTorch/ONNX logits. It can also convert VOC annotations and train a one-class Faster R-CNN detector. The detector locates pieces but does not identify their part IDs. The final package contains model artifacts and reports, not the source datasets.

Colab GPU availability and session duration depend on Google's current account/runtime limits. A successful Colab run is still not an iPhone benchmark. The notebook intentionally does not upload the dataset or trained weights to the public repository.


## Automatic training without user uploads

The repository includes an automatic baseline pipeline for the public Hugging Face dataset `pvrancx/legobricks`. It streams a bounded sample, writes a balanced ImageFolder subset, trains MobileNetV3-Small with ImageNet initialization on a GitHub-hosted CPU runner, evaluates a held-out synthetic-render split, exports ONNX and checks PyTorch/ONNX numerical parity. The workflow runs automatically when the ML pipeline files change and publishes the checkpoint, ONNX model and reports as a GitHub Actions artifact.

Dataset page: https://huggingface.co/datasets/pvrancx/legobricks. Its card declares Apache-2.0 and describes 400,000 synthetic renders across 1,000 part IDs, while the live viewer currently reports 216 label classes. The preparation script therefore enumerates the actual labels from streamed records and records the observed class count in its manifest rather than assuming either figure is correct.

Run locally:

```bash
python -m pip install datasets pillow
python ml/prepare_hf_subset.py --output data/hf-legobricks
python -m pip install -r ml/requirements.txt
python ml/train_classifier.py --data data/hf-legobricks --output ml/runs/hf-legobricks-baseline --epochs 4 --batch-size 64 --pretrained --freeze-backbone-epochs 1 --patience 2
python ml/evaluate_classifier.py --checkpoint ml/runs/hf-legobricks-baseline/best.pt --test data/hf-legobricks/test --output ml/runs/hf-legobricks-baseline/evaluation.json
python -m pip install onnx onnxruntime
python ml/export_onnx.py --checkpoint ml/runs/hf-legobricks-baseline/best.pt --output ml/runs/hf-legobricks-baseline/lego-classifier.onnx
python ml/validate_onnx.py --checkpoint ml/runs/hf-legobricks-baseline/best.pt --onnx ml/runs/hf-legobricks-baseline/lego-classifier.onnx --test data/hf-legobricks/test --output ml/runs/hf-legobricks-baseline/onnx-validation.json
```

Important limitations: this is a small, synthetic-render baseline. The split is image-level, so different views of the same 3D part may appear across splits. Its metrics do not estimate performance on real photos, crowded scenes, color identification, or iPhone Safari. The workflow's ONNX parity check validates numerical consistency on the runner only. The detector and on-device inference are still separate future milestones.
