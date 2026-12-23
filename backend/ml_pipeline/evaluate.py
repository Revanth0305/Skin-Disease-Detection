"""Evaluate trained DermaLens AI checkpoint on held-out lesion-grouped test split.

Generates a verified `model_card.json` consumed directly by FastAPI `/api/model-info`
and the React Model Lab dashboard (Confusion Matrix, ROC curves, per-class metrics,
ECE calibration, and binary screening sensitivity/specificity).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.constants import (  # noqa: E402
    CLASS_CODES,
    CLASS_METADATA,
    IMAGE_SIZE,
    MALIGNANT_OR_PRECANCEROUS_CODES,
    NUM_CLASSES,
)
from ml_pipeline.dataset import HAM10000Dataset, build_eval_transforms  # noqa: E402
from ml_pipeline.model import DermaLensClassifier  # noqa: E402
from ml_pipeline.train import collect_logits, softmax_np  # noqa: E402


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error across confidence bins."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > edges[i]) & (confidences <= edges[i + 1])
        if mask.any():
            ece += (mask.mean()) * abs(accuracies[mask].mean() - confidences[mask].mean())
    return float(ece)


def downsample_roc_curve(fpr: np.ndarray, tpr: np.ndarray, max_points: int = 60) -> List[Dict[str, float]]:
    if len(fpr) <= max_points:
        idxs = np.arange(len(fpr))
    else:
        idxs = np.linspace(0, len(fpr) - 1, max_points, dtype=int)
    return [{"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4)} for i in idxs]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate DermaLens AI on held-out test set")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to best_model.pth")
    parser.add_argument("--test-csv", type=Path, required=True, help="Path to split_test.csv")
    parser.add_argument("--temperature-json", type=Path, default=None, help="Optional temperature.json from train.py")
    parser.add_argument("--output", type=Path, default=Path("backend/artifacts/model_card.json"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    arch = ckpt["arch"]
    dropout = float(ckpt["dropout"])

    model = DermaLensClassifier(
        num_classes=NUM_CLASSES,
        arch=arch,
        dropout=dropout,
        pretrained=False,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)

    temperature = 1.0
    if args.temperature_json and args.temperature_json.exists():
        temperature = float(json.loads(args.temperature_json.read_text())["temperature"])

    test_df = pd.read_csv(args.test_csv)
    test_ds = HAM10000Dataset(test_df, transform=build_eval_transforms(img_size=IMAGE_SIZE))
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    logits, labels = collect_logits(model, test_loader, device)
    probs_raw = softmax_np(logits, temperature=1.0)
    probs_cal = softmax_np(logits, temperature=temperature)
    preds = probs_cal.argmax(axis=1)

    cm = confusion_matrix(labels, preds, labels=list(range(NUM_CLASSES)))
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, preds, labels=list(range(NUM_CLASSES)), zero_division=0
    )

    per_class: List[Dict[str, Any]] = []
    roc_curves: Dict[str, List[Dict[str, float]]] = {}
    for i, code in enumerate(CLASS_CODES):
        tp = int(cm[i, i])
        fn = int(cm[i, :].sum() - tp)
        fp = int(cm[:, i].sum() - tp)
        tn = int(cm.sum() - tp - fn - fp)
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        y_bin = (labels == i).astype(int)
        if y_bin.sum() > 0 and y_bin.sum() < len(y_bin):
            auc_i = float(roc_auc_score(y_bin, probs_cal[:, i]))
            fpr, tpr, _ = roc_curve(y_bin, probs_cal[:, i])
            roc_curves[code] = downsample_roc_curve(fpr, tpr)
        else:
            auc_i = 0.0
            roc_curves[code] = []

        per_class.append(
            {
                "code": code,
                "name": CLASS_METADATA[code]["short_name"],
                "risk_tier": CLASS_METADATA[code]["risk_tier"],
                "precision": round(float(precision[i]), 4),
                "sensitivity": round(float(recall[i]), 4),
                "specificity": round(float(specificity), 4),
                "f1": round(float(f1[i]), 4),
                "roc_auc": round(auc_i, 4),
                "support": int(support[i]),
            }
        )

    # Secondary binary screening summary (Melanoma / BCC / AKIEC vs others)
    mal_indices = [CLASS_CODES.index(c) for c in MALIGNANT_OR_PRECANCEROUS_CODES]
    y_mal = np.isin(labels, mal_indices).astype(int)
    p_mal = probs_cal[:, mal_indices].sum(axis=1)
    pred_mal = np.isin(preds, mal_indices).astype(int)
    tp_m = int(((pred_mal == 1) & (y_mal == 1)).sum())
    fn_m = int(((pred_mal == 0) & (y_mal == 1)).sum())
    fp_m = int(((pred_mal == 1) & (y_mal == 0)).sum())
    tn_m = int(((pred_mal == 0) & (y_mal == 0)).sum())
    binary_auc = float(roc_auc_score(y_mal, p_mal)) if 0 < y_mal.sum() < len(y_mal) else 0.0
    fpr_m, tpr_m, _ = roc_curve(y_mal, p_mal)

    macro_auc = float(roc_auc_score(labels, probs_cal, multi_class="ovr", average="macro"))

    card: Dict[str, Any] = {
        "project": "DermaLens AI",
        "status": "trained",
        "model_ready": True,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "architecture": arch,
        "dataset": {
            "name": "HAM10000 (ISIC 2018 Task 3)",
            "num_classes": NUM_CLASSES,
            "classes": CLASS_CODES,
            "split_strategy": "StratifiedGroupKFold (10-fold, grouped strictly by lesion_id, 80/10/10)",
            "test_images": int(len(test_df)),
            "test_unique_lesions": int(test_df["lesion_id"].nunique()),
        },
        "training": {
            "best_epoch": int(ckpt.get("best_epoch", 0)),
            "loss": ckpt.get("loss", "focal"),
            "dropout_before_linear": dropout,
            "seed": int(ckpt.get("seed", 42)),
            "temperature": round(temperature, 4),
        },
        "metrics": {
            "accuracy": round(float(accuracy_score(labels, preds)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(labels, preds)), 4),
            "macro_f1": round(float(f1_score(labels, preds, average="macro", zero_division=0)), 4),
            "weighted_f1": round(float(f1_score(labels, preds, average="weighted", zero_division=0)), 4),
            "macro_roc_auc": round(macro_auc, 4),
            "ece_uncalibrated": round(compute_ece(probs_raw, labels), 4),
            "ece_calibrated": round(compute_ece(probs_cal, labels), 4),
            "binary_screening": {
                "positive_classes": list(MALIGNANT_OR_PRECANCEROUS_CODES),
                "sensitivity": round(tp_m / max(tp_m + fn_m, 1), 4),
                "specificity": round(tn_m / max(tn_m + fp_m, 1), 4),
                "roc_auc": round(binary_auc, 4),
                "roc_curve": downsample_roc_curve(fpr_m, tpr_m),
            },
            "per_class": per_class,
            "confusion_matrix": cm.tolist(),
            "roc_curves": roc_curves,
        },
        "limitations": [
            "HAM10000 predominantly contains lighter skin phototypes (Fitzpatrick I–III); accuracy may degrade substantially on darker skin tones (IV–VI).",
            "Images are clinical dermoscopy captures — smartphone macro photos with glare, hair, or uneven lighting represent a domain shift.",
            "Rare classes (df, vasc, akiec) have far fewer lesions than melanocytic nevi (nv), causing wider confidence variance.",
            "Educational screening prototype only — cannot determine melanoma staging or replace biopsy.",
        ],
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(card, indent=2))
    print(f"[evaluate] Wrote verified model card to {args.output}")
    print(
        f"[evaluate] Test Macro-F1={card['metrics']['macro_f1']:.4f} | "
        f"Macro-AUC={card['metrics']['macro_roc_auc']:.4f} | "
        f"Binary Screening Sens={card['metrics']['binary_screening']['sensitivity']:.4f}"
    )


if __name__ == "__main__":
    main()
