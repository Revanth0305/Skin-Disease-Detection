"""Reproducible HAM10000 training script for DermaLens AI.

Usage (Colab / Kaggle GPU or local CUDA):
    python -m ml_pipeline.train \
        --data-dir /path/to/ham10000 \
        --output-dir backend/ml_pipeline/outputs \
        --arch efficientnet_b0 \
        --epochs 20 \
        --loss focal
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.constants import CLASS_CODES, IMAGE_SIZE, NUM_CLASSES  # noqa: E402
from ml_pipeline.dataset import (  # noqa: E402
    HAM10000Dataset,
    build_eval_transforms,
    build_train_transforms,
    compute_class_weights,
    load_ham10000_metadata,
    make_grouped_splits,
)
from ml_pipeline.model import DermaLensClassifier, FocalLoss  # noqa: E402


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def collect_logits(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_logits: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        logits = model(inputs)
        all_logits.append(logits.cpu().numpy())
        all_labels.append(labels.numpy())
    return np.concatenate(all_logits, axis=0), np.concatenate(all_labels, axis=0)


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """Fit post-hoc temperature scalar T > 0 minimizing validation NLL."""
    logits_t = torch.tensor(val_logits, dtype=torch.float32)
    labels_t = torch.tensor(val_labels, dtype=torch.long)
    criterion = nn.CrossEntropyLoss()

    def nll(temp: float) -> float:
        return float(criterion(logits_t / temp, labels_t).item())

    result = minimize_scalar(nll, bounds=(0.3, 5.0), method="bounded")
    return round(float(result.x), 4)


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(temperature, 1e-6)
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DermaLens AI 7-class HAM10000 classifier")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory containing HAM10000_metadata.csv and images")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Where to save checkpoints, splits, and history")
    parser.add_argument("--arch", choices=["resnet18", "efficientnet_b0"], default="efficientnet_b0")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--loss", choices=["focal", "weighted_ce"], default="focal")
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--patience", type=int, default=6, help="Early stopping patience on validation Macro-F1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet pretraining (debug only)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"[train] Device: {device} | AMP: {use_amp} | Arch: {args.arch} | Loss: {args.loss}")

    df = load_ham10000_metadata(args.data_dir)
    train_df, val_df, test_df = make_grouped_splits(df, seed=args.seed)

    # Persist exact split manifests so evaluate.py runs strictly on held-out test lesions
    train_df.to_csv(args.output_dir / "split_train.csv", index=False)
    val_df.to_csv(args.output_dir / "split_val.csv", index=False)
    test_df.to_csv(args.output_dir / "split_test.csv", index=False)

    print(
        f"[train] Grouped splits (zero lesion leakage): "
        f"train={len(train_df)} ({train_df['lesion_id'].nunique()} lesions), "
        f"val={len(val_df)} ({val_df['lesion_id'].nunique()} lesions), "
        f"test={len(test_df)} ({test_df['lesion_id'].nunique()} lesions)"
    )

    train_ds = HAM10000Dataset(train_df, transform=build_train_transforms(IMAGE_SIZE))
    val_ds = HAM10000Dataset(val_df, transform=build_eval_transforms(img_size=IMAGE_SIZE))

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=use_amp,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=use_amp,
    )

    class_weights_np = compute_class_weights(train_df["label"].to_numpy())
    class_weights_t = torch.tensor(class_weights_np, dtype=torch.float32, device=device)
    print(f"[train] Class weights: {dict(zip(CLASS_CODES, [round(float(w), 3) for w in class_weights_np]))}")

    model = DermaLensClassifier(
        num_classes=NUM_CLASSES,
        arch=args.arch,
        dropout=args.dropout,
        pretrained=not args.no_pretrained,
    ).to(device)

    if args.loss == "focal":
        criterion: nn.Module = FocalLoss(
            gamma=2.0,
            weight=class_weights_t,
            label_smoothing=args.label_smoothing,
        )
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights_t, label_smoothing=args.label_smoothing)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_macro_f1 = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    history: List[Dict[str, float]] = []
    ckpt_path = args.output_dir / "best_model.pth"

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for inputs, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False):
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(inputs)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item()) * inputs.size(0)

        scheduler.step()
        train_loss = running_loss / len(train_ds)

        val_logits, val_labels = collect_logits(model, val_loader, device)
        val_probs = softmax_np(val_logits, temperature=1.0)
        val_preds = val_probs.argmax(axis=1)

        val_macro_f1 = float(f1_score(val_labels, val_preds, average="macro", zero_division=0))
        val_acc = float((val_preds == val_labels).mean())
        try:
            val_auc = float(roc_auc_score(val_labels, val_probs, multi_class="ovr", average="macro"))
        except ValueError:
            val_auc = float("nan")

        row = {
            "epoch": epoch,
            "lr": round(float(optimizer.param_groups[0]["lr"]), 7),
            "train_loss": round(train_loss, 4),
            "val_acc": round(val_acc, 4),
            "val_macro_f1": round(val_macro_f1, 4),
            "val_macro_auc": round(val_auc, 4) if not np.isnan(val_auc) else -1.0,
        }
        history.append(row)
        print(
            f"[epoch {epoch:02d}/{args.epochs}] loss={train_loss:.4f} "
            f"val_acc={val_acc:.4f} val_macro_f1={val_macro_f1:.4f} val_auc={val_auc:.4f}"
        )

        if val_macro_f1 > best_macro_f1:
            best_macro_f1 = val_macro_f1
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "arch": args.arch,
                    "classes": CLASS_CODES,
                    "dropout": args.dropout,
                    "img_size": IMAGE_SIZE,
                    "best_epoch": best_epoch,
                    "best_val_macro_f1": best_macro_f1,
                    "seed": args.seed,
                    "loss": args.loss,
                },
                ckpt_path,
            )
            print(f"  -> Saved best checkpoint (val_macro_f1={best_macro_f1:.4f})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"[train] Early stopping triggered after {args.patience} epochs without Macro-F1 gain.")
                break

    # Reload best checkpoint and fit temperature calibration on validation split
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    val_logits, val_labels = collect_logits(model, val_loader, device)
    temperature = fit_temperature(val_logits, val_labels)
    print(f"[train] Fitted temperature scaling T={temperature:.4f} on validation set.")

    (args.output_dir / "temperature.json").write_text(
        json.dumps({"temperature": temperature, "best_epoch": best_epoch, "best_val_macro_f1": round(best_macro_f1, 4)}, indent=2)
    )
    (args.output_dir / "training_history.json").write_text(json.dumps(history, indent=2))
    print(f"[train] Complete. Checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
