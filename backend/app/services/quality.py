"""OpenCV Image Quality Gate for dermatology screening inputs.

Evaluates sharpness (Laplacian variance), exposure/glare, contrast, and
resolution strictly in memory before trusting any model probability.
"""

from __future__ import annotations

from typing import List

import cv2
import numpy as np

from app.config import settings
from app.schemas import QualityIssue, QualityReport
from app.services.preprocess import PreparedImage


def evaluate_image_quality(prepared: PreparedImage) -> QualityReport:
    """Compute real OpenCV image quality diagnostics on a preprocessed RGB frame."""
    gray_orig = cv2.cvtColor(prepared.original_rgb_uint8, cv2.COLOR_RGB2GRAY)

    # Normalize analysis frame size so Laplacian variance stays scale-consistent
    analysis_max = 512
    h, w = gray_orig.shape
    scale = min(1.0, analysis_max / max(h, w))
    if scale < 1.0:
        gray_eval = cv2.resize(
            gray_orig,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        gray_eval = gray_orig

    blur_score = float(cv2.Laplacian(gray_eval, cv2.CV_64F).var())
    brightness_mean = float(gray_eval.mean())
    contrast_std = float(gray_eval.std())
    dark_ratio = float((gray_eval <= 20).mean())
    overexposed_ratio = float((gray_eval >= 245).mean())

    issues: List[QualityIssue] = []
    recommendations: List[str] = []

    min_dim = min(prepared.width, prepared.height)
    if min_dim < settings.min_resolution_px:
        issues.append(
            QualityIssue(
                code="low_resolution",
                severity="poor",
                message=f"Resolution {prepared.width}×{prepared.height}px is below minimum {settings.min_resolution_px}px.",
            )
        )
        recommendations.append("Retake closer to the lesion with a sharper camera (≥ 512px recommended).")

    if blur_score < settings.blur_poor_threshold:
        issues.append(
            QualityIssue(
                code="severe_blur",
                severity="poor",
                message=f"Image is significantly blurry (Laplacian variance {blur_score:.1f} < {settings.blur_poor_threshold:.0f}).",
            )
        )
        recommendations.append("Steady your hand, tap to focus directly on the lesion border, and avoid motion blur.")
    elif blur_score < settings.blur_warn_threshold:
        issues.append(
            QualityIssue(
                code="mild_blur",
                severity="warn",
                message=f"Image sharpness is modest (Laplacian variance {blur_score:.1f}).",
            )
        )
        recommendations.append("For clearer border features, retake in sharper focus at steady arm's distance.")

    if brightness_mean < settings.brightness_dark_threshold:
        issues.append(
            QualityIssue(
                code="underexposed",
                severity="poor",
                message=f"Image is very dark (mean luminance {brightness_mean:.1f}/255).",
            )
        )
        recommendations.append("Move to bright, indirect natural daylight and avoid casting shadows over the skin.")
    elif brightness_mean > settings.brightness_bright_threshold or overexposed_ratio > settings.glare_ratio_warn:
        severity = "poor" if brightness_mean > 235 or overexposed_ratio > 0.25 else "warn"
        issues.append(
            QualityIssue(
                code="overexposed_glare",
                severity=severity,
                message=(
                    f"Bright glare/overexposure detected (mean luminance {brightness_mean:.1f}/255, "
                    f"{overexposed_ratio * 100:.1f}% clipped highlights)."
                ),
            )
        )
        recommendations.append("Turn off harsh direct flash and angle the camera slightly to reduce surface glare.")

    if contrast_std < settings.contrast_warn_threshold:
        issues.append(
            QualityIssue(
                code="low_contrast",
                severity="warn",
                message=f"Low tonal contrast (std {contrast_std:.1f}) — lesion edges may blend into background.",
            )
        )
        recommendations.append("Frame the lesion centered with balanced lighting so pigment variation stays visible.")

    if any(i.severity == "poor" for i in issues):
        status = "poor"
    elif any(i.severity == "warn" for i in issues):
        status = "warn"
    else:
        status = "pass"
        recommendations.append("Image passes focus, lighting, contrast, and resolution checks.")

    return QualityReport(
        status=status,
        width=prepared.width,
        height=prepared.height,
        mime_type=prepared.mime_type,
        original_mode=prepared.original_mode,
        file_size_bytes=prepared.file_size_bytes,
        blur_score=round(blur_score, 2),
        brightness_mean=round(brightness_mean, 2),
        contrast_std=round(contrast_std, 2),
        dark_pixel_ratio=round(dark_ratio, 4),
        overexposed_pixel_ratio=round(overexposed_ratio, 4),
        exif_stripped=True,
        issues=issues,
        recommendations=recommendations,
    )
