"""Generate deterministic synthetic calibration phantoms for the OpenCV quality gate.

These PNGs are explicitly NOT real clinical dermoscopy photos — they are
synthetic skin-tone + pigmented-lesion test targets crafted to trigger each
quality-gate regime (pass, mild/severe blur, underexposure, glare, low-res).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ARTIFACTS_SAMPLES_DIR = Path(__file__).resolve().parents[1] / "artifacts" / "samples"


def _make_base_phantom(size: int = 512, seed: int = 7, asymmetric: bool = False) -> Image.Image:
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    cx, cy = size * 0.5, size * 0.5

    # Subtle textured skin-like backdrop with gentle vignette
    base = np.zeros((size, size, 3), dtype=np.float32)
    base[..., 0] = 205.0
    base[..., 1] = 166.0
    base[..., 2] = 144.0

    # Fine grain + micro-reticulation so sharp captures have crisp Laplacian energy
    grain = rng.normal(0.0, 5.5, size=(size, size, 1)).astype(np.float32)
    pores = (
        np.sin(x * 0.19) * np.cos(y * 0.17) * 3.0
        + np.sin(x * 0.43 + y * 0.29) * 2.5
    )[..., None]
    base += grain + pores

    # Radial lesion profile
    nx = (x - cx) / (size * 0.17)
    ny = (y - cy) / (size * 0.16)
    if asymmetric:
        angle = np.arctan2(ny, nx)
        warp = 1.0 + 0.22 * np.sin(3 * angle) + 0.14 * np.cos(5 * angle + 0.7)
        dist = np.sqrt((nx * 1.12) ** 2 + (ny * 0.92) ** 2) / warp
    else:
        dist = np.sqrt(nx ** 2 + ny ** 2)

    mask = np.clip((1.0 - dist) * 5.2, 0.0, 1.0)
    # Multi-tone pigment network texture inside the lesion
    pigment_noise = (
        0.5 + 0.5 * np.sin(x * 0.25 + np.cos(y * 0.21) * 1.4)
    ) * (0.5 + 0.5 * np.cos(y * 0.31))
    lesion_r = 78.0 + (44.0 if asymmetric else 26.0) * pigment_noise
    lesion_g = 48.0 + (22.0 if asymmetric else 20.0) * pigment_noise
    lesion_b = 38.0 + (18.0 if asymmetric else 16.0) * pigment_noise

    for ch, target in enumerate((lesion_r, lesion_g, lesion_b)):
        base[..., ch] = base[..., ch] * (1.0 - mask) + target * mask

    # Add subtle high-contrast pigment dots inside lesion boundary
    if asymmetric:
        inner_dark = np.clip((0.55 - np.sqrt((nx + 0.28) ** 2 + (ny - 0.18) ** 2)) * 6.0, 0.0, 1.0)
        base[..., 0] *= 1.0 - 0.45 * inner_dark
        base[..., 1] *= 1.0 - 0.48 * inner_dark
        base[..., 2] *= 1.0 - 0.40 * inner_dark

    # Subtle radial dermoscope edge vignette
    edge_r = np.sqrt(((x - cx) / (size * 0.5)) ** 2 + ((y - cy) / (size * 0.5)) ** 2)
    vignette = np.clip(1.0 - 0.14 * (edge_r ** 2.2), 0.72, 1.0)[..., None]
    base *= vignette

    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode="RGB")

    # Fine calibration hairs/markings outside the lesion for realistic sharpness signal
    draw = ImageDraw.Draw(img)
    for k in range(18):
        x0 = int((k * 37) % size)
        y0 = int((k * 61) % size)
        if abs(x0 - cx) < size * 0.18 and abs(y0 - cy) < size * 0.18:
            continue
        draw.arc([x0, y0, x0 + 28, y0 + 18], start=15, end=140, fill=(138, 108, 92), width=1)
    return img


def main() -> None:
    ARTIFACTS_SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Sharp well-lit symmetric phantom (PASS)
    sharp = _make_base_phantom(size=512, seed=7, asymmetric=False)
    sharp.save(ARTIFACTS_SAMPLES_DIR / "phantom_sharp_well_lit.png", format="PNG")

    # 2. Sharp asymmetric multi-tone phantom (PASS)
    asym = _make_base_phantom(size=512, seed=19, asymmetric=True)
    asym.save(ARTIFACTS_SAMPLES_DIR / "phantom_asymmetric_border.png", format="PNG")

    # 3. Motion-blurred phantom (POOR - blur)
    blurry = _make_base_phantom(size=512, seed=11, asymmetric=False).filter(
        ImageFilter.GaussianBlur(radius=6.5)
    )
    blurry.save(ARTIFACTS_SAMPLES_DIR / "phantom_blurry.png", format="PNG")

    # 4. Underexposed low-light phantom (POOR - dark)
    dark_arr = np.array(_make_base_phantom(size=512, seed=23), dtype=np.float32) * 0.20
    Image.fromarray(np.clip(dark_arr, 0, 255).astype(np.uint8), mode="RGB").save(
        ARTIFACTS_SAMPLES_DIR / "phantom_underexposed.png", format="PNG"
    )

    # 5. Overexposed flash glare phantom (WARN/POOR - glare)
    glare_arr = np.array(_make_base_phantom(size=512, seed=31), dtype=np.float32) * 1.28 + 38.0
    y, x = np.mgrid[0:512, 0:512].astype(np.float32)
    hotspot = np.exp(-(((x - 210) ** 2 + (y - 190) ** 2) / (2 * 95 ** 2)))[..., None] * 120.0
    glare_arr += hotspot
    Image.fromarray(np.clip(glare_arr, 0, 255).astype(np.uint8), mode="RGB").save(
        ARTIFACTS_SAMPLES_DIR / "phantom_overexposed_glare.png", format="PNG"
    )

    # 6. Tiny low-resolution thumbnail (POOR - resolution)
    tiny = _make_base_phantom(size=512, seed=41).resize((112, 112), Image.Resampling.BILINEAR)
    tiny.save(ARTIFACTS_SAMPLES_DIR / "phantom_low_res.png", format="PNG")

    manifest = [
        {
            "id": "sharp-symmetric",
            "filename": "phantom_sharp_well_lit.png",
            "title": "Sharp & Well-Lit Phantom",
            "description": "512×512 balanced lighting, crisp micro-texture, symmetric lesion target.",
            "expected_quality": "pass",
            "is_synthetic": True,
            "notes": "Synthetic calibration image — passes all OpenCV quality checks.",
        },
        {
            "id": "sharp-asymmetric",
            "filename": "phantom_asymmetric_border.png",
            "title": "Asymmetric Multi-Tone Phantom",
            "description": "512×512 irregular border with pigment variation for Grad-CAM visualization.",
            "expected_quality": "pass",
            "is_synthetic": True,
            "notes": "Synthetic calibration image — illustrates irregular ABCDE border morphology.",
        },
        {
            "id": "blurry-motion",
            "filename": "phantom_blurry.png",
            "title": "Out-of-Focus Blurry Phantom",
            "description": "Heavy Gaussian blur simulating hand shake or missed macro focus.",
            "expected_quality": "poor",
            "is_synthetic": True,
            "notes": "Triggers Laplacian sharpness gate warning.",
        },
        {
            "id": "low-light",
            "filename": "phantom_underexposed.png",
            "title": "Underexposed Low-Light Phantom",
            "description": "Dim indoor capture with crushed shadow luminance.",
            "expected_quality": "poor",
            "is_synthetic": True,
            "notes": "Triggers low luminance / exposure gate warning.",
        },
        {
            "id": "glare-overexposed",
            "filename": "phantom_overexposed_glare.png",
            "title": "Flash Glare Overexposed Phantom",
            "description": "Direct flash hotspot washing out lesion border and color tones.",
            "expected_quality": "poor",
            "is_synthetic": True,
            "notes": "Triggers glare / highlight-clipping gate warning.",
        },
        {
            "id": "low-resolution",
            "filename": "phantom_low_res.png",
            "title": "Tiny Thumbnail (112×112)",
            "description": "Low-resolution cropped image below the 160px screening floor.",
            "expected_quality": "poor",
            "is_synthetic": True,
            "notes": "Triggers resolution gate warning.",
        },
    ]
    (ARTIFACTS_SAMPLES_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[samples] Generated {len(manifest)} synthetic calibration phantoms in {ARTIFACTS_SAMPLES_DIR}")


if __name__ == "__main__":
    main()
