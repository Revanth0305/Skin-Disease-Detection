"""HAM10000 dataset loader with leakage-free lesion_id grouped splitting.

Fixes from legacy main.py:
- Uses StratifiedGroupKFold grouped by `lesion_id` so duplicate captures of the
  same lesion never leak across train / validation / test sets.
- Always transposes EXIF orientation and converts to RGB (RGBA/grayscale safe).
- Shares exact validation/test geometry (Resize(256) -> CenterCrop(224)) and
  ImageNet normalization constants with FastAPI inference (`app.constants`).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset
from torchvision import transforms

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.constants import (  # noqa: E402
    CLASS_CODES,
    CLASS_TO_IDX,
    IMAGE_RESIZE_SHORT_SIDE,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
)


def build_train_transforms(img_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Dermoscopy-appropriate augmentations preserving diagnostic pigment cues."""
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0), ratio=(0.85, 1.18)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=180),
            transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.1, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_eval_transforms(
    resize_short: int = IMAGE_RESIZE_SHORT_SIDE,
    img_size: int = IMAGE_SIZE,
) -> transforms.Compose:
    """Exact deterministic eval/inference transform matching `app/services/preprocess.py`."""
    return transforms.Compose(
        [
            transforms.Resize(resize_short),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def _index_image_files(data_dir: Path) -> Dict[str, Path]:
    """Locate HAM10000 image files across common Kaggle/ISIC directory layouts."""
    candidate_dirs = [
        data_dir / "images",
        data_dir / "HAM10000_images_part_1",
        data_dir / "HAM10000_images_part_2",
        data_dir,
    ]
    image_map: Dict[str, Path] = {}
    for folder in candidate_dirs:
        if not folder.exists():
            continue
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            for path in folder.glob(ext):
                image_map.setdefault(path.stem, path)
    return image_map


def load_ham10000_metadata(
    data_dir: Path,
    metadata_filename: str = "HAM10000_metadata.csv",
) -> pd.DataFrame:
    """Load and validate HAM10000 metadata CSV, resolving image paths."""
    meta_path = data_dir / metadata_filename
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Metadata CSV not found at {meta_path}. "
            "Expected HAM10000_metadata.csv in --data-dir."
        )

    df = pd.read_csv(meta_path)
    required_cols = {"lesion_id", "image_id", "dx"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Metadata CSV missing required columns: {sorted(missing)}")

    # Keep only canonical 7 classes
    df = df[df["dx"].isin(CLASS_TO_IDX)].copy()
    df["label"] = df["dx"].map(CLASS_TO_IDX)

    image_map = _index_image_files(data_dir)
    df["image_path"] = df["image_id"].map(lambda iid: str(image_map[iid]) if iid in image_map else None)
    found_mask = df["image_path"].notna()
    dropped = int((~found_mask).sum())
    if dropped > 0:
        print(f"[dataset] Warning: {dropped} rows had no matching image file and were skipped.")
    df = df[found_mask].reset_index(drop=True)
    if len(df) == 0:
        raise RuntimeError(f"No HAM10000 images resolved inside {data_dir}.")
    return df


def make_grouped_splits(
    df: pd.DataFrame,
    seed: int = 42,
    n_folds: int = 10,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split HAM10000 into 80/10/10 train/val/test grouped strictly by lesion_id.

    Using StratifiedGroupKFold(n_splits=10):
      - fold 0 -> test (~10%)
      - fold 1 -> val  (~10%)
      - folds 2..9 -> train (~80%)
    Guarantees zero lesion overlap between splits.
    """
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = np.full(len(df), -1, dtype=int)
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(df, df["label"], df["lesion_id"])):
        folds[val_idx] = fold_idx

    df = df.copy()
    df["fold"] = folds

    test_df = df[df["fold"] == 0].reset_index(drop=True)
    val_df = df[df["fold"] == 1].reset_index(drop=True)
    train_df = df[df["fold"] >= 2].reset_index(drop=True)

    # Assert zero leakage
    assert set(train_df["lesion_id"]).isdisjoint(val_df["lesion_id"]), "Train/val lesion leakage!"
    assert set(train_df["lesion_id"]).isdisjoint(test_df["lesion_id"]), "Train/test lesion leakage!"
    assert set(val_df["lesion_id"]).isdisjoint(test_df["lesion_id"]), "Val/test lesion leakage!"

    return train_df, val_df, test_df


def compute_class_weights(labels: np.ndarray, max_weight: float = 10.0) -> np.ndarray:
    """Inverse-frequency balanced class weights capped to avoid noisy rare-class gradients."""
    counts = np.bincount(labels, minlength=len(CLASS_CODES)).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    total = counts.sum()
    weights = total / (len(CLASS_CODES) * counts)
    weights = np.clip(weights, 0.25, max_weight)
    return weights / weights.mean()


class HAM10000Dataset(Dataset):
    """PyTorch Dataset returning (image_tensor, label_idx) pairs safely as RGB."""

    def __init__(self, df: pd.DataFrame, transform: Optional[transforms.Compose] = None) -> None:
        self.paths: List[str] = df["image_path"].tolist()
        self.labels: List[int] = df["label"].astype(int).tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        with Image.open(self.paths[idx]) as raw:
            img = ImageOps.exif_transpose(raw).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[idx]
