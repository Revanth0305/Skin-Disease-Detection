"""Privacy-first in-memory image validation & shared preprocessing service.

Fixes legacy app.py & predicition.py bugs:
- Zero disk writes (strictly io.BytesIO) — medical photos never touch the filesystem.
- Magic-byte verification (JPEG, PNG, WebP) instead of trusting client filename/extension.
- Hard byte-size and pixel-count caps (guards against DoS / decompression bombs).
- EXIF orientation transpose + metadata stripping + forced `.convert("RGB")`
  (RGBA PNGs, grayscale 'L', palette 'P', and CMYK never crash Normalize).
- Exact Resize(256) -> CenterCrop(224) + ImageNet normalization matching `ml_pipeline.dataset`.
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from typing import Tuple

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app.config import settings
from app.constants import (
    IMAGE_RESIZE_SHORT_SIDE,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
)


class ImageValidationError(ValueError):
    """Raised when uploaded bytes fail security or image integrity checks."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass
class PreparedImage:
    tensor_nchw: np.ndarray  # float32 [1, 3, 224, 224] normalized
    crop_rgb_uint8: np.ndarray  # uint8 [224, 224, 3] aligned with Grad-CAM
    original_rgb_uint8: np.ndarray  # uint8 [H, W, 3] for OpenCV quality gate
    width: int
    height: int
    mime_type: str
    original_mode: str
    file_size_bytes: int


def detect_magic_mime(raw_bytes: bytes) -> str:
    """Validate image magic bytes strictly (JPEG, PNG, WebP only)."""
    if len(raw_bytes) < 12:
        raise ImageValidationError("File is empty or too small to be a valid image.", status_code=400)
    if raw_bytes[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if raw_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "image/webp"
    raise ImageValidationError(
        "Unsupported file format. Upload a valid JPEG, PNG, or WebP image.",
        status_code=415,
    )


def _resize_short_side_and_center_crop(
    img: Image.Image,
    resize_short: int = IMAGE_RESIZE_SHORT_SIDE,
    crop_size: int = IMAGE_SIZE,
) -> Image.Image:
    """Mirror `torchvision.transforms.Resize(256) + CenterCrop(224)` exactly."""
    w, h = img.size
    if w <= h:
        new_w = resize_short
        new_h = max(resize_short, int(round(h * (resize_short / w))))
    else:
        new_h = resize_short
        new_w = max(resize_short, int(round(w * (resize_short / h))))

    resized = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
    left = (new_w - crop_size) // 2
    top = (new_h - crop_size) // 2
    return resized.crop((left, top, left + crop_size, top + crop_size))


def normalize_rgb_to_nchw(rgb_uint8: np.ndarray) -> np.ndarray:
    """Convert uint8 [H, W, 3] RGB image to ImageNet-normalized float32 [1, 3, H, W]."""
    arr = rgb_uint8.astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    norm = (arr - mean) / std
    return np.transpose(norm, (2, 0, 1))[np.newaxis, ...].astype(np.float32)


def encode_rgb_png_data_url(rgb_uint8: np.ndarray) -> str:
    """Encode RGB uint8 array to a metadata-free PNG base64 data URL."""
    buf = io.BytesIO()
    Image.fromarray(rgb_uint8, mode="RGB").save(buf, format="PNG", optimize=False)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def validate_and_preprocess(raw_bytes: bytes) -> PreparedImage:
    """Validate raw bytes in RAM and return preprocessed tensors + arrays."""
    file_size = len(raw_bytes)
    if file_size == 0:
        raise ImageValidationError("Uploaded file is empty.", status_code=400)
    if file_size > settings.max_upload_bytes:
        max_mb = settings.max_upload_bytes / (1024 * 1024)
        raise ImageValidationError(
            f"Image exceeds maximum allowed size of {max_mb:.0f} MB.",
            status_code=413,
        )

    mime_type = detect_magic_mime(raw_bytes)
    Image.MAX_IMAGE_PIXELS = settings.max_image_pixels

    try:
        with Image.open(io.BytesIO(raw_bytes)) as raw_img:
            raw_img.load()
            original_mode = raw_img.mode
            if raw_img.width * raw_img.height > settings.max_image_pixels:
                raise ImageValidationError("Image resolution exceeds safety limit.", status_code=413)
            # Transpose using EXIF orientation, then copy cleanly to drop all metadata
            oriented = ImageOps.exif_transpose(raw_img)
            rgb_img = oriented.convert("RGB")
            clean_rgb = Image.fromarray(np.array(rgb_img, dtype=np.uint8), mode="RGB")
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ImageValidationError(f"Invalid or corrupted image data: {exc}", status_code=400) from exc

    width, height = clean_rgb.size
    original_rgb_uint8 = np.array(clean_rgb, dtype=np.uint8)
    crop_img = _resize_short_side_and_center_crop(clean_rgb, IMAGE_RESIZE_SHORT_SIDE, IMAGE_SIZE)
    crop_rgb_uint8 = np.array(crop_img, dtype=np.uint8)
    tensor_nchw = normalize_rgb_to_nchw(crop_rgb_uint8)

    return PreparedImage(
        tensor_nchw=tensor_nchw,
        crop_rgb_uint8=crop_rgb_uint8,
        original_rgb_uint8=original_rgb_uint8,
        width=width,
        height=height,
        mime_type=mime_type,
        original_mode=original_mode,
        file_size_bytes=file_size,
    )
