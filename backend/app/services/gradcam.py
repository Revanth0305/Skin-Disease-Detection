"""Exact Grad-CAM / CAM heatmap & overlay generator using NumPy + OpenCV only.

For architectures with Global Average Pooling -> Dropout -> Linear head
(ResNet-18 and EfficientNet-B0), the gradient of class logit c with respect to
final conv map A_k is proportional to W[c, k]. Computing:

    CAM_c(h, w) = ReLU(sum_k W[c, k] * A[k, h, w])

yields mathematically exact Grad-CAM attribution maps directly from ONNX
Runtime outputs — with zero PyTorch dependency in production.
"""

from __future__ import annotations

import cv2
import numpy as np

from app.schemas import GradCamPayload
from app.services.preprocess import encode_rgb_png_data_url


def generate_gradcam(
    feature_maps: np.ndarray,
    classifier_weights: np.ndarray,
    target_class_idx: int,
    target_class_code: str,
    crop_rgb_uint8: np.ndarray,
    blend_alpha: float = 0.46,
) -> GradCamPayload:
    """Compute exact CAM/Grad-CAM for `target_class_idx` and encode PNG data URLs."""
    # feature_maps: [1, C, H', W'] -> [C, H', W']
    fmap = feature_maps[0] if feature_maps.ndim == 4 else feature_maps
    class_w = classifier_weights[target_class_idx]  # [C]

    # Weighted sum across channels + ReLU
    cam = np.tensordot(class_w, fmap, axes=(0, 0)).astype(np.float32)
    cam = np.maximum(cam, 0.0)

    cam_max = float(cam.max())
    if cam_max > 1e-8:
        cam = cam / cam_max
    else:
        cam = np.zeros_like(cam, dtype=np.float32)

    out_h, out_w = crop_rgb_uint8.shape[:2]
    cam_resized = cv2.resize(cam, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
    cam_resized = np.clip(cam_resized, 0.0, 1.0)

    # Locate peak activation coordinates (normalized 0..1)
    peak_y, peak_x = np.unravel_index(int(np.argmax(cam_resized)), cam_resized.shape)
    high_focus_ratio = float((cam_resized >= 0.5).mean())

    # Apply Turbo perceptually smooth colormap (OpenCV returns BGR)
    heatmap_bgr = cv2.applyColorMap((cam_resized * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    # Blend overlay
    overlay_rgb = (
        (1.0 - blend_alpha) * crop_rgb_uint8.astype(np.float32)
        + blend_alpha * heatmap_rgb.astype(np.float32)
    )
    overlay_rgb_uint8 = np.clip(overlay_rgb, 0, 255).astype(np.uint8)

    return GradCamPayload(
        target_class=target_class_code,
        method="exact_gap_cam_onnx",
        peak_activation_x=round(float(peak_x / max(out_w - 1, 1)), 3),
        peak_activation_y=round(float(peak_y / max(out_h - 1, 1)), 3),
        high_focus_ratio=round(high_focus_ratio, 4),
        original_data_url=encode_rgb_png_data_url(crop_rgb_uint8),
        heatmap_data_url=encode_rgb_png_data_url(heatmap_rgb),
        overlay_data_url=encode_rgb_png_data_url(overlay_rgb_uint8),
    )
