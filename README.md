# Chest X-Ray Intelligent Diagnostic Assistant System Based on the RAD-DINO Visual Foundation Model

> Track: Bioinformatics & Medical Imaging Analysis

## Highlights

- **Visual foundation model**: RAD-DINO (Microsoft 2024), the SOTA self-supervised ViT-B/14 pre-trained on 838K chest X-rays.
- **Parameter-efficient fine-tuning**: freeze the first 10 Transformer blocks, fine-tune only the last 2 blocks + LayerNorm + downstream modules — about **15M trainable parameters** in total.
- **End-to-end explainability**: Grad-CAM lesion localization + KNN similar-case retrieval + Conformal prediction set.
- **Reliable probabilities**: Temperature Scaling + Conformal Prediction reduce ECE from **0.302 → 0.136** (a 56% drop).

## System Architecture

```
Chest X-ray image (224×224)
        ↓
RAD-DINO ViT-B/14 encoder
  ├── Block 1–10  frozen   (preserve general medical-imaging prior)
  └── Block 11–12 fine-tuned (adapt to ChestX-ray14 distribution)
        ↓
Multi-layer feature extraction (Block 6 / 9 / 12)
        ↓
Visual Prompt Tuning (VPT) + GeM pooling
        ↓
Feature concatenation (768 × 3 = 2304 dim)
        ↓
MLP classifier head (2304 → 512 → 14)
        ↓
Sigmoid + Temperature scaling T + Conformal Prediction
        ↓
4-channel outputs:
  (1) 14-class pathology probability distribution
  (2) Grad-CAM lesion heatmap
  (3) Conformal candidate-disease set (90% confidence)
  (4) Top-K similar cases retrieved via KNN
```

## Project Layout

```
代码/                                # project root (Chinese folder name)
├── README.md                        # Chinese version
├── README-2.md                      # this file (English)
├── requirements.txt                 # Python dependencies
├── configs/
│   ├── default.yaml                 # main training config
│   └── ablation.yaml                # ablation experiments
├── src/
│   ├── data/                        # Dataset, transforms, 14-class labels
│   ├── models/                      # encoder, VPT, GeM, MLP head, losses
│   ├── calibration/                 # Temperature Scaling + Conformal Prediction
│   ├── explain/                     # Grad-CAM + KNN retrieval
│   ├── inference/                   # unified predictor
│   ├── utils/                       # metrics, logger, seed
│   ├── prepare_data.py              # train/val/test split
│   ├── extract_features.py          # offline feature extraction (for KNN)
│   ├── train.py                     # main training entry point
│   ├── eval.py                      # model evaluation
│   ├── run_ablation.py              # ablation runner
│   └── build_knn_index.py           # FAISS index builder
├── app/
│   └── gradio_demo.py               # web demo UI
└── outputs/                         # training artifacts (auto-generated)
    ├── rad_dino_unfreeze2/
    │   ├── best.pt                  # best model + T + Conformal thresholds
    │   ├── history.json             # per-epoch training log
    │   ├── test_metrics.json        # final test-set metrics
    │   └── training_curve.png       # loss / AUROC curves
    └── knn_index/                   # FAISS index for similar-case retrieval
```

> The dataset folder `datas/` lives next to `代码/`. Expected layout:
> `datas/{images_001, images_002, pretrained/rad-dino, splits/, features/, Data_Entry_2017_v2020.csv, train_val_list.txt, test_list.txt}`

## Quick Start

### 1. Environment

```bash
conda create -n pytorch python=3.10 -y
conda activate pytorch
pip install -r requirements.txt
```

### 2. Download the dataset

NIH ChestX-ray14 (publicly available, no application required):

```bash
# Visit https://nihcc.app.box.com/v/ChestXray-NIHCC and download:
#   - images_001.tar.gz ~ images_012.tar.gz
#     (this project uses images_001 + images_002, 14,999 images total)
#   - Data_Entry_2017_v2020.csv
#   - train_val_list.txt, test_list.txt
# Extract everything into ../datas/
```

### 3. Download the RAD-DINO pre-trained weights

```bash
# (a) Via HuggingFace mirror (recommended for users behind GFW)
set HF_ENDPOINT=https://hf-mirror.com
huggingface-cli download microsoft/rad-dino --local-dir ../datas/pretrained/rad-dino

# (b) Or let the training script download on first run (HF mirror still required)
```

### 4. Prepare data splits (run once)

```bash
python src/prepare_data.py
# Splits the official train_val_list.txt 80/20 into train/val,
# and uses test_list.txt as the test set.
# Output: ../datas/splits/{train,val,test}.txt
```

### 5. Train

```bash
python src/train.py
# Default config: configs/default.yaml
# Freeze the first 10 RAD-DINO blocks, unfreeze the last 2 + LayerNorm.
# Differential learning rates: backbone 1e-5, head/VPT 1e-3.
# 15 epochs, early stopping patience = 5.
# Output: outputs/rad_dino_unfreeze2/best.pt
```

### 6. Evaluate

```bash
python src/eval.py
# Loads outputs/rad_dino_unfreeze2/best.pt automatically.
# Prints per-class AUROC, macro averages, ECE, Conformal coverage.
```

### 7. Extract training-set features (required for KNN retrieval)

```bash
python src/extract_features.py
# Default --split train
# Output: ../datas/features/{train_features.npy, train_labels.npy, train_paths.txt}
```

### 8. Build the KNN index

```bash
python src/build_knn_index.py
# Output: outputs/knn_index/{index.faiss, paths.json, labels.npy}
```

### 9. Launch the web demo

```bash
python app/gradio_demo.py
# Opens http://127.0.0.1:7860 in the browser automatically.
# Upload a chest X-ray → click "Start Diagnosis" → view 4 output panels.
```

### 10. Ablation experiments (optional)

```bash
python src/run_ablation.py --config configs/ablation.yaml
```

## Six Innovations

| # | Innovation | File(s) | Role in the system |
|---|---|---|---|
| 1 | Partial fine-tuning strategy | `src/models/encoder.py` | Freeze the first 10 blocks to preserve prior knowledge; unfreeze the last 2 to learn task-specific features. Only ~1.5% of parameters are trained. |
| 2 | Dual-channel explainability | `src/explain/gradcam_vit.py`, `knn_retrieval.py` | Grad-CAM lesion localization + KNN retrieval of similar training cases. |
| 3 | Visual Prompt Tuning (VPT) | `src/models/vpt_prompt.py` | CoOp-style learnable prompts on the vision side; only 36,864 parameters adapt the backbone to the downstream task. |
| 4 | Asymmetric Focal Loss | `src/models/losses.py` | Mitigates the long-tail distribution across the 14 multi-label classes. |
| 5 | Multi-layer ViT feature fusion via GeM | `src/models/multi_layer_gem.py` | Extracts features from Block 6 / 9 / 12, GeM-pools each, then concatenates. |
| 6 | Conformal Prediction calibration | `src/calibration/conformal.py` | Temperature Scaling refines probabilities; Conformal Prediction yields confidence-guaranteed candidate sets. |

## Experimental Results (NIH ChestX-ray14 subset, 14,999 images)

| Metric | Value |
|---|---|
| Macro-AUROC | **0.7678** |
| Macro-F1 | 0.2373 |
| Conformal coverage (target 90%) | **94.8%** |
| ECE (before calibration) | 0.302 |
| **ECE (after calibration)** | **0.136** (−56%) |

**Per-class AUROC** is stored in `outputs/rad_dino_unfreeze2/test_metrics.json`.
Top three classes: Hernia 0.93, Emphysema 0.91, Cardiomegaly 0.89.

## Hardware Requirements

| GPU | Training | Inference |
|---|---|---|
| RTX 3060 6GB | `batch=8`, `accum_steps=2`, 224×224, gradient checkpointing on | ✅ |
| RTX 3060 12GB / 3070 | `batch=16`, 224×224 | ✅ |
| RTX 3090 / 4090 | `batch=32+`, 518×518 | ✅ |
| CPU only | not recommended | ✅ (slow) |

Training time: ~1.5 min per epoch on RTX 3060 with AMP and 2-block unfreezing; 15 epochs with early stopping take roughly 35 minutes.

## Dataset Split

| Split | # samples | Source |
|---|---|---|
| train | 10,032 | 80% of the official `train_val_list.txt` |
| val | 2,508 | 20% of the official `train_val_list.txt` |
| test | 2,459 | Intersection of `test_list.txt` and the locally available images |

## Notes

- **Research and educational demonstration only — NOT for clinical decision-making.**
- 14,999 images cover only ~13% of the full NIH ChestX-ray14 dataset (112,120 images). The resulting AUROC is about 5 points below state-of-the-art numbers reported on the full dataset.
- Unfreezing the last 2 blocks is a **performance / VRAM / time trade-off**. Users with larger GPUs can experiment with unfreezing more blocks or full fine-tuning.
