# DermaLens AI — Model Card

> **Status:** `trained` — Verified on a strictly **lesion-grouped** held-out HAM10000 test split (`992` images across `747` unique lesions, zero `lesion_id` overlap with training or validation).

## Model Summary

- **Project:** DermaLens AI (reorganized upgrade of `Skin-Disease-Detection`)
- **Task:** 7-class dermoscopic skin lesion classification (educational screening research)
- **Backbone:** `efficientnet_b0` (ImageNet-1K pretrained, fine-tuned with AMP on Tesla T4)
- **Head:** `AdaptiveAvgPool2d(1) → Dropout(p=0.3) → Linear(1280, 7)` (fixes legacy post-logit dropout bug)
- **Inference Artifact:** Single self-contained `dermalens_ham10000.onnx` (`15.83 MB`, SHA-256 `9f4bee8cd3b92b35f0ca51a3362efe2ff8824ed5ea0d3b1f6bfa40fb20292510`)
- **ONNX Parity:** Max logit error `3.10e-06`, max feature-map error `2.72e-05`
- **Explainability:** Dual-output ONNX graph (`logits [B, 7]`, `feature_maps [B, 1280, 7, 7]`) + `classifier_weights.npy` → mathematically exact Grad-CAM via NumPy + OpenCV (zero PyTorch in production container)

## Verified Held-Out Test Metrics

| Metric | Value | Notes |
|---|---|---|
| **Macro ROC-AUC (OvR)** | **0.9608** | Across all 7 lesion categories |
| **Balanced Accuracy** | **81.54%** | Unweighted average recall |
| **Macro-F1** | **0.6220** | Checkpoint selection metric (best epoch: 17/20) |
| **Weighted-F1** | **0.7222** | Support-weighted F1 |
| **Overall Accuracy** | **69.66%** | Intentional recall tradeoff vs majority class `nv` |
| **ECE (Uncalibrated → Calibrated)** | **0.1584 → 0.1213** | Post-hoc temperature scaling (`T = 0.7879`) |

### Secondary Binary Screening View (`mel` + `bcc` + `akiec` vs Benign)

| Metric | Value |
|---|---|
| **Sensitivity (Recall)** | **90.70%** |
| **Specificity** | **76.83%** |
| **ROC-AUC** | **0.9325** |

### Per-Class Breakdown (`n = 992` test images)

| Class | Precision | Sensitivity | Specificity | F1 | ROC-AUC | Support |
|---|---:|---:|---:|---:|---:|---:|
| **AKIEC** (Actinic Keratosis) | 51.7% | 81.6% | 97.0% | 0.633 | 0.958 | 38 |
| **BCC** (Basal Cell Carcinoma) | 71.4% | 83.3% | 97.6% | 0.769 | 0.974 | 66 |
| **BKL** (Benign Keratosis) | 56.6% | 72.3% | 93.7% | 0.635 | 0.919 | 101 |
| **DF** (Dermatofibroma) | 27.8% | 100.0% | 97.4% | 0.435 | 1.000 | 10 |
| **MEL** (Melanoma) | 38.7% | 82.9% | 83.4% | 0.527 | 0.927 | 111 |
| **NV** (Melanocytic Nevi) | 98.8% | 64.1% | 98.5% | 0.777 | 0.962 | 651 |
| **VASC** (Vascular Lesion) | 43.3% | 86.7% | 98.3% | 0.578 | 0.985 | 15 |

*Note on tradeoff:* Using Focal Loss (`γ = 2.0`) with capped inverse-frequency class weights deliberately prioritizes high sensitivity (`81–87%`) on malignant/pre-cancerous and rare classes over maximizing raw accuracy on the dominant `nv` class (`66%` of HAM10000).

## Dataset & Split Strategy

- **Source:** HAM10000 (`10,015` dermoscopic images, `7,470` unique lesions, loaded via Hugging Face `marmal88/skin_cancer`)
- **Leakage Prevention:** `StratifiedGroupKFold(n_splits=10)` grouped strictly by `lesion_id` — train `7,995` (`5,975` lesions) / val `1,028` (`748` lesions) / test `992` (`747` lesions). Assertions verify zero `lesion_id` overlap across splits.
- **Training Recipe:** `AdamW(lr=3e-4)`, `CosineAnnealingLR`, mixed precision (AMP), label smoothing `0.05`, Focal Loss (`γ = 2.0`), early stopping on validation Macro-F1.

## Ethical Considerations & Known Limitations

1. **Skin-tone representation gap:** HAM10000 predominantly contains lighter skin phototypes (Fitzpatrick I–III). Accuracy and sensitivity may degrade substantially on darker skin tones (IV–VI).
2. **Domain shift:** Trained on clinical dermoscopy captures. Consumer smartphone photos with harsh flash, hair occlusion, shadows, or motion blur represent a major distribution shift (partially mitigated by the OpenCV quality gate).
3. **Class imbalance & small rare-class support:** Test support for `df` (`10`) and `vasc` (`15`) is small, so point estimates carry wide confidence intervals.
4. **Non-diagnostic framing:** DermaLens AI cannot stage melanoma or replace clinical dermoscopy and biopsy. Low-confidence outputs trigger an explicit *Uncertain / Inconclusive* warning.
