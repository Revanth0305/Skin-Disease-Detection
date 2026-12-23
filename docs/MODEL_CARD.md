# DermaLens AI — Model Card

> **Status:** `awaiting_training` — Zero synthetic or fabricated metrics are reported.
> Run [`backend/ml_pipeline/DermaLens_HAM10000_Colab.ipynb`](../backend/ml_pipeline/DermaLens_HAM10000_Colab.ipynb) on a free Colab/Kaggle T4 GPU to generate verified held-out metrics and ONNX artifacts.

## Model Summary

- **Project:** DermaLens AI (reorganized upgrade of `Skin-Disease-Detection`)
- **Task:** 7-class dermoscopic skin lesion classification (educational screening research)
- **Backbone:** `efficientnet_b0` (configurable to `resnet18`)
- **Head:** `AdaptiveAvgPool2d(1) → Dropout(p=0.3) → Linear(C, 7)` (fixes legacy post-logit dropout bug)
- **Inference Runtime:** Lightweight ONNX Runtime (`~300 MB` container — zero PyTorch required at serve time)
- **Explainability:** Dual-output ONNX graph (`logits`, `feature_maps`) + exact linear weights → mathematically exact Grad-CAM via NumPy + OpenCV

## Dataset & Split Strategy

- **Dataset:** HAM10000 (ISIC 2018 Task 3) — 10,015 dermatoscopic images across 7 diagnostic classes:
  - `akiec`: Actinic keratoses / intraepithelial carcinoma
  - `bcc`: Basal cell carcinoma
  - `bkl`: Benign keratosis-like lesions
  - `df`: Dermatofibroma
  - `mel`: Melanoma
  - `nv`: Melanocytic nevi
  - `vasc`: Vascular lesions
- **Leakage Prevention:** `StratifiedGroupKFold(n_splits=10)` grouped strictly by `lesion_id` (80% train / 10% validation / 10% held-out test). Assertions verify zero `lesion_id` overlap across splits.
- **Imbalance Mitigation:** Focal Loss (`γ = 2.0`) with capped inverse-frequency class weights; early stopping selects best checkpoint by **validation Macro-F1** (not raw accuracy).
- **Calibration:** Post-hoc temperature scaling (`T`) fitted on validation logits via NLL minimization; Expected Calibration Error (ECE) reported before and after scaling.

## Ethical Considerations & Known Limitations

1. **Skin-tone representation gap:** HAM10000 predominantly contains lighter skin phototypes (Fitzpatrick I–III). Accuracy and sensitivity may degrade substantially on darker skin tones (IV–VI).
2. **Domain shift:** Trained on clinical dermoscopy captures. Consumer smartphone photos with harsh flash, hair occlusion, shadows, or motion blur represent a major distribution shift (mitigated partially by the OpenCV quality gate).
3. **Class imbalance:** Rare classes (`df`, `vasc`, `akiec`) have far fewer unique lesions than melanocytic nevi (`nv`), yielding wider confidence variance.
4. **Non-diagnostic framing:** DermaLens AI cannot stage melanoma or replace clinical dermoscopy and biopsy. Low-confidence outputs trigger an explicit *Uncertain / Inconclusive* warning.
