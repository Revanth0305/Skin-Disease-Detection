"""Shared DermaLens AI model definitions with proper Dropout placement.

Fixes from legacy main.py / app.py:
- Dropout is placed strictly BEFORE the final Linear layer (inside the head),
  never after logits.
- Both training and inference share this exact module — no `strict=False` hacks.
- Supports `forward_with_features(x)` so ONNX exports `(logits, feature_maps)`
  and exact Grad-CAM can run in lightweight ONNX Runtime without PyTorch.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


SUPPORTED_ARCHS = ("resnet18", "efficientnet_b0")


class DermaLensClassifier(nn.Module):
    """CNN backbone with GAP + Dropout(p) + Linear(C, num_classes) head.

    Because the head is purely Global Average Pooling -> Dropout -> Linear,
    Grad-CAM channel weights equal the classifier linear weights exactly:
        CAM_c(h, w) = ReLU(sum_k W[c, k] * feature_map[k, h, w])
    """

    def __init__(
        self,
        num_classes: int = 7,
        arch: str = "efficientnet_b0",
        dropout: float = 0.3,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        if arch not in SUPPORTED_ARCHS:
            raise ValueError(f"Unsupported arch '{arch}'. Choose from {SUPPORTED_ARCHS}.")

        self.arch = arch
        self.num_classes = num_classes
        self.dropout_rate = dropout

        if arch == "resnet18":
            weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = models.resnet18(weights=weights)
            in_features = backbone.fc.in_features
            # Extract convolutional feature trunk cleanly (up through layer4)
            self.features = nn.Sequential(
                backbone.conv1,
                backbone.bn1,
                backbone.relu,
                backbone.maxpool,
                backbone.layer1,
                backbone.layer2,
                backbone.layer3,
                backbone.layer4,
            )
            self.classifier_weight_channels = in_features
        else:
            weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = models.efficientnet_b0(weights=weights)
            in_features = backbone.classifier[1].in_features
            self.features = backbone.features
            self.classifier_weight_channels = in_features

        self.pool = nn.AdaptiveAvgPool2d(1)
        # Dropout strictly BEFORE Linear (fixes legacy post-logit dropout bug)
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )

    def forward_with_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return both classification logits [B, num_classes] and final spatial maps [B, C, H', W']."""
        feat_map = self.features(x)
        pooled = self.pool(feat_map).flatten(1)
        logits = self.head(pooled)
        return logits, feat_map

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_features(x)
        return logits

    def get_classifier_weights(self) -> np.ndarray:
        """Return final Linear weight matrix [num_classes, C] for ONNX Grad-CAM."""
        linear: nn.Linear = self.head[1]  # type: ignore[assignment]
        return linear.weight.detach().cpu().numpy().astype(np.float32)


class FocalLoss(nn.Module):
    """Multi-class Focal Loss with optional class weights for severe HAM10000 imbalance."""

    def __init__(
        self,
        gamma: float = 2.0,
        weight: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight if weight is not None else None)
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits,
            targets,
            weight=self.weight,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        pt = torch.exp(-ce)
        loss = ((1.0 - pt) ** self.gamma) * ce
        return loss.mean()
