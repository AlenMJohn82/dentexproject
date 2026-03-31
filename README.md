# 🦷 DENTEX: Dental Disease Detection with YOLOv8

[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-blue)](https://github.com/ultralytics/ultralytics)
[![Python](https://img.shields.io/badge/Python-3.8+-green)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A deep learning pipeline for **automated dental disease detection** in panoramic X-rays using the [DENTEX (Dental Enumeration and Diagnosis on X-ray) Challenge](https://dentex.grand-challenge.org/) dataset and YOLOv8 object detection.

---

## 📌 Problem Statement

Diagnosing dental diseases such as caries, periapical lesions, and impacted teeth from panoramic radiographs is time-consuming and requires expert radiologists. This project automates the detection of four key dental pathologies directly from X-ray images using a fine-tuned YOLOv8 model, aiming to assist clinicians with faster and more consistent diagnosis.

---

## 🏥 Disease Classes

| Class ID | Disease              | Description |
|----------|----------------------|-------------|
| 0        | **Impacted**         | Tooth failed to erupt into normal position |
| 1        | **Caries**           | Tooth decay / cavity |
| 2        | **Periapical Lesion**| Infection at root tip of tooth |
| 3        | **Deep Caries**      | Advanced cavity reaching the pulp |

---

## 📁 Repository Structure

```
dentex/
│
├── convert_yolo.py         # Converts DENTEX COCO JSON annotations → YOLO format
├── train.py                # Baseline training script (YOLOv8n, 50 epochs, 640px)
├── train_balanced.py       # Main training script (YOLOv8m, 300 epochs, 1024px, augmented)
│
├── yolo_dataset/
│   └── data.yaml           # YOLO dataset configuration (class names, paths)
│
└── yolo_runs/
    ├── dentex_disease_only/    # Baseline run: YOLOv8n, 50 epochs
    ├── dentex_balanced_m/      # Intermediate: YOLOv8m (early stopped at 11 epochs)
    └── dentex_balanced_m2/     # ✅ Best run: YOLOv8m, 300 epochs, advanced augmentations
        ├── weights/
        │   ├── best.pt         # Best model checkpoint (used for inference)
        │   └── last.pt         # Final epoch checkpoint
        ├── results.csv         # Training metrics per epoch
        ├── results.png         # Training/validation loss and metric curves
        ├── confusion_matrix.png
        ├── confusion_matrix_normalized.png
        ├── BoxPR_curve.png     # Precision-Recall curve
        ├── BoxF1_curve.png     # F1 vs confidence curve
        ├── BoxP_curve.png      # Precision vs confidence curve
        ├── BoxR_curve.png      # Recall vs confidence curve
        └── val_batch*_pred.jpg # Validation predictions visualization
```

---

## 🏗️ Methodology

### 1. Dataset Preparation (`convert_yolo.py`)
- Source: DENTEX challenge dataset (COCO-format JSON annotations).
- Extracts **quadrant-enumeration-disease** annotations with 4 disease categories.
- Converts bounding boxes from COCO format (`x_min, y_min, w, h`) to YOLO format (`x_center, y_center, w, h` — normalized).
- Creates an **80/20 train/validation split** automatically.

### 2. Baseline Training (`train.py`)
- Model: **YOLOv8n** (nano — fastest, least parameters)
- Resolution: 640×640 px
- Epochs: 50, Batch: 16
- No special augmentation — serves as a quick baseline.

### 3. Optimized Training (`train_balanced.py`)
To handle the challenges of:
- **Tiny lesions** (caries are often just a few pixels)
- **Class imbalance** (caries and periapical lesions appear far more than impacted teeth)
- **Medical image specificity** (X-rays differ greatly from natural images)

The following strategy was applied:

| Hyperparameter   | Value  | Rationale |
|------------------|--------|-----------|
| Model            | YOLOv8m | Better capacity for small objects |
| Image Size       | 1024×1024 | High-res to capture tiny lesions |
| Batch Size       | 8      | Required for 1024px with medium model |
| Epochs           | 300    | Allow full convergence |
| Early Stopping   | 50     | Prevent overfitting |
| HSV Augmentation | Enabled | Simulate X-ray exposure variation |
| Rotation         | ±10°   | Slight positional variation |
| MixUp            | 0.2    | Smooth class distributions |
| Copy-Paste       | 0.2    | Duplicate rare lesion instances |
| Flip LR          | 0.5    | Mirror left/right dental arches |
| Flip UD          | OFF    | Teeth have a fixed top/bottom orientation |

---

## 📊 Final Results (Best Run: `dentex_balanced_m2`)

Training ran for the full **300 epochs** on the YOLOv8m model.

### Overall Performance
| Metric              | Value    |
|---------------------|----------|
| **Precision**       | 89.60%   |
| **Recall**          | 81.40%   |
| **mAP@50**          | 85.90%   |
| **mAP@50-95**       | 72.60%   |

### Detailed Per-Class Metrics
| Class              | Precision | Recall | mAP@50 | F1-Score |
|--------------------|-----------|--------|--------|----------|
| **Impacted**       | 93.8%     | 95.4%  | 94.6%  | 94.6%    |
| **Caries**         | 87.3%     | 73.3%  | 82.2%  | 79.7%    |
| **Periapical Lesion** | 85.4%     | 75.5%  | 77.1%  | 80.2%    |
| **Deep Caries**    | 91.9%     | 81.3%  | 89.5%  | 86.3%    |
| **All (Mean)**     | 89.6%     | 81.4%  | 85.9%  | 85.3%    |

> 📈 **Note**: The model performs exceptionally well on "Impacted" teeth (94.6% mAP). "Periapical Lesions" represent the most challenging category (77.1% mAP), which is expected due to their subtler appearance and smaller sample size (49 instances in validation).

---

## 🚀 Getting Started

### Prerequisites
```bash
pip install ultralytics
```

### 1. Prepare the Dataset
Download the DENTEX dataset and update paths in `convert_yolo.py`, then:
```bash
python convert_yolo.py
```

### 2. Train the Model
```bash
# Baseline (fast)
python train.py

# Optimized (recommended)
python train_balanced.py
```

### 3. Run Inference
```python
from ultralytics import YOLO

model = YOLO("yolo_runs/dentex_balanced_m2/weights/best.pt")
results = model.predict("path/to/xray.jpg", conf=0.25, save=True)
```

---

## 📈 Training Curves

The following plots are available in `yolo_runs/dentex_balanced_m2/`:

- **`results.png`** — Loss and mAP curves across all 300 epochs
- **`BoxPR_curve.png`** — Precision-Recall tradeoff per class
- **`BoxF1_curve.png`** — F1 score vs confidence threshold
- **`confusion_matrix_normalized.png`** — Normalized class confusion matrix

---

## ⚠️ Dataset

The DENTEX dataset is **not included** in this repository due to size and licensing constraints. You can download it from the official challenge page:
👉 [https://dentex.grand-challenge.org/](https://dentex.grand-challenge.org/)

---

## 📚 References

- [DENTEX Challenge 2023](https://dentex.grand-challenge.org/)
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [YOLOv8 Paper: Real-Time Object Detection](https://arxiv.org/abs/2304.00501)

---

## 🤝 Acknowledgements

This project was developed as part of an M.Tech thesis work focused on applying deep learning to medical imaging for automated dental diagnosis.
