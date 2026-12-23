"""Comprehensive Pytest suite for DermaLens AI backend."""

from __future__ import annotations

import io
from pathlib import Path
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageFilter

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import settings  # noqa: E402
from app.constants import CLASS_CODES, NUM_CLASSES  # noqa: E402
from app.main import create_app  # noqa: E402
from app.services.gradcam import generate_gradcam  # noqa: E402
from app.services.inference import engine  # noqa: E402
from app.services.preprocess import ImageValidationError, validate_and_preprocess  # noqa: E402
from app.services.quality import evaluate_image_quality  # noqa: E402


def _make_image_bytes(
    size: tuple[int, int] = (320, 320),
    mode: str = "RGB",
    fmt: str = "PNG",
    color: tuple = (180, 140, 120),
    noisy: bool = True,
    blur: float = 0.0,
) -> bytes:
    rng = np.random.default_rng(42)
    if mode == "L":
        arr = np.full((size[1], size[0]), 140, dtype=np.float32)
        if noisy:
            arr += rng.normal(0, 28, arr.shape)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")
    elif mode == "RGBA":
        arr = np.zeros((size[1], size[0], 4), dtype=np.float32)
        arr[..., :3] = color[:3]
        arr[..., 3] = 255.0
        if noisy:
            arr[..., :3] += rng.normal(0, 22, (size[1], size[0], 3))
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGBA")
    else:
        arr = np.zeros((size[1], size[0], 3), dtype=np.float32)
        arr[..., :3] = color[:3]
        if noisy:
            arr[..., :3] += rng.normal(0, 22, (size[1], size[0], 3))
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

    if blur > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app())


class TestPreprocessAndSecurity:
    def test_rgba_png_converts_safely_to_rgb_tensor(self) -> None:
        raw = _make_image_bytes(mode="RGBA", fmt="PNG")
        prepared = validate_and_preprocess(raw)
        assert prepared.original_mode == "RGBA"
        assert prepared.tensor_nchw.shape == (1, 3, 224, 224)
        assert prepared.tensor_nchw.dtype == np.float32
        assert prepared.crop_rgb_uint8.shape == (224, 224, 3)

    def test_grayscale_converts_safely_to_rgb_tensor(self) -> None:
        raw = _make_image_bytes(mode="L", fmt="PNG")
        prepared = validate_and_preprocess(raw)
        assert prepared.original_mode == "L"
        assert prepared.tensor_nchw.shape == (1, 3, 224, 224)

    def test_jpeg_and_webp_accepted(self) -> None:
        for fmt, expected_mime in (("JPEG", "image/jpeg"), ("WEBP", "image/webp")):
            raw = _make_image_bytes(mode="RGB", fmt=fmt)
            prepared = validate_and_preprocess(raw)
            assert prepared.mime_type == expected_mime

    def test_rejects_disguised_non_image_magic_bytes(self) -> None:
        fake_payload = b"#!/bin/bash\nrm -rf /\n" + b"X" * 100
        with pytest.raises(ImageValidationError) as exc:
            validate_and_preprocess(fake_payload)
        assert exc.value.status_code == 415

    def test_rejects_oversized_upload(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(settings, "max_upload_bytes", 1024)
        big_raw = _make_image_bytes(size=(300, 300), fmt="PNG")
        with pytest.raises(ImageValidationError) as exc:
            validate_and_preprocess(big_raw)
        assert exc.value.status_code == 413

    def test_rectangular_image_uses_center_crop_not_squash(self) -> None:
        raw = _make_image_bytes(size=(640, 320), fmt="PNG")
        prepared = validate_and_preprocess(raw)
        assert prepared.width == 640
        assert prepared.height == 320
        assert prepared.crop_rgb_uint8.shape == (224, 224, 3)


class TestQualityGate:
    def test_sharp_well_lit_passes(self) -> None:
        # Use a real generated sharp phantom with clear lesion contrast
        sample_path = settings.samples_dir / "phantom_sharp_well_lit.png"
        report = evaluate_image_quality(validate_and_preprocess(sample_path.read_bytes()))
        assert report.status == "pass"
        assert report.exif_stripped is True

    def test_blurry_image_flagged_poor(self) -> None:
        raw = _make_image_bytes(size=(512, 512), color=(180, 145, 130), noisy=True, blur=8.0)
        report = evaluate_image_quality(validate_and_preprocess(raw))
        assert report.status == "poor"
        assert any(i.code == "severe_blur" for i in report.issues)

    def test_dark_image_flagged_underexposed(self) -> None:
        raw = _make_image_bytes(size=(400, 400), color=(18, 16, 15), noisy=True)
        report = evaluate_image_quality(validate_and_preprocess(raw))
        assert report.status == "poor"
        assert any(i.code == "underexposed" for i in report.issues)

    def test_tiny_image_flagged_low_resolution(self) -> None:
        raw = _make_image_bytes(size=(100, 100), noisy=True)
        report = evaluate_image_quality(validate_and_preprocess(raw))
        assert report.status == "poor"
        assert any(i.code == "low_resolution" for i in report.issues)


class TestGradCam:
    def test_gradcam_generates_valid_data_urls(self) -> None:
        rng = np.random.default_rng(0)
        fmap = rng.uniform(0.0, 2.0, size=(1, 16, 7, 7)).astype(np.float32)
        weights = rng.normal(0.0, 0.5, size=(NUM_CLASSES, 16)).astype(np.float32)
        crop = np.full((224, 224, 3), 150, dtype=np.uint8)
        payload = generate_gradcam(fmap, weights, target_class_idx=4, target_class_code="mel", crop_rgb_uint8=crop)
        assert payload.target_class == "mel"
        assert payload.original_data_url.startswith("data:image/png;base64,")
        assert payload.heatmap_data_url.startswith("data:image/png;base64,")
        assert payload.overlay_data_url.startswith("data:image/png;base64,")
        assert 0.0 <= payload.peak_activation_x <= 1.0
        assert 0.0 <= payload.peak_activation_y <= 1.0


class TestApiContracts:
    def test_health_reports_honest_model_readiness(self, client: TestClient) -> None:
        res = client.get("/api/health")
        assert res.status_code == 200
        body = res.json()
        assert body["service"] == "DermaLens AI"
        assert body["classes"] == CLASS_CODES
        assert body["model_ready"] is engine.model_ready
        assert body["status"] == ("ok" if engine.model_ready else "degraded")

    def test_security_headers_present(self, client: TestClient) -> None:
        res = client.get("/api/health")
        assert res.headers["x-content-type-options"] == "nosniff"
        assert res.headers["x-frame-options"] == "DENY"

    def test_model_info_never_fabricates_metrics_when_untrained(self, client: TestClient) -> None:
        res = client.get("/api/model-info")
        assert res.status_code == 200
        body = res.json()
        assert len(body["classes"]) == 7
        assert len(body["abcde_checklist"]) == 5
        if not body["model_ready"]:
            assert body["card"]["status"] == "awaiting_training"
            assert body["card"]["metrics"] is None

    def test_quality_check_endpoint_handles_rgba_and_strips_cache(self, client: TestClient) -> None:
        raw = _make_image_bytes(size=(512, 512), mode="RGBA", fmt="PNG")
        res = client.post("/api/quality-check", files={"file": ("../../evil.png", raw, "image/png")})
        assert res.status_code == 200
        assert res.headers["cache-control"] == "no-store"
        body = res.json()
        assert body["quality"]["original_mode"] == "RGBA"
        assert body["preview_data_url"].startswith("data:image/png;base64,")

    def test_analyze_fails_closed_503_when_weights_missing(self, client: TestClient) -> None:
        if engine.model_ready:
            pytest.skip("ONNX model is installed; skipping missing-weights check.")
        raw = _make_image_bytes(size=(400, 400), fmt="PNG")
        res = client.post("/api/analyze", files={"file": ("scan.png", raw, "image/png")})
        assert res.status_code == 503
        body = res.json()
        assert body["error_code"] == "MODEL_NOT_READY"
        assert "quality" in body

    def test_analyze_live_onnx_and_gradcam_when_model_ready(self, client: TestClient) -> None:
        if not engine.model_ready:
            pytest.skip("ONNX model not installed yet.")
        sample_path = settings.samples_dir / "phantom_sharp_well_lit.png"
        res = client.post(
            "/api/analyze",
            files={"file": ("phantom.png", sample_path.read_bytes(), "image/png")},
        )
        assert res.status_code == 200
        assert res.headers["cache-control"] == "no-store"
        body = res.json()
        assert len(body["probabilities"]) == NUM_CLASSES
        prob_sum = sum(p["probability"] for p in body["probabilities"])
        assert abs(prob_sum - 1.0) < 0.02
        assert body["gradcam"]["original_data_url"].startswith("data:image/png;base64,")
        assert body["gradcam"]["heatmap_data_url"].startswith("data:image/png;base64,")
        assert body["gradcam"]["overlay_data_url"].startswith("data:image/png;base64,")
        assert body["quality"]["status"] == "pass"
        assert len(body["abcde_checklist"]) == 5

    def test_model_info_exposes_verified_metrics_when_trained(self, client: TestClient) -> None:
        if not engine.model_ready:
            pytest.skip("ONNX model not installed yet.")
        res = client.get("/api/model-info")
        assert res.status_code == 200
        body = res.json()
        assert body["card"]["status"] == "trained"
        metrics = body["card"]["metrics"]
        assert metrics["macro_roc_auc"] > 0.9
        assert len(metrics["confusion_matrix"]) == NUM_CLASSES
        assert len(metrics["per_class"]) == NUM_CLASSES

    def test_samples_path_traversal_blocked(self, client: TestClient) -> None:
        res = client.get("/api/samples/..%2F..%2Fapp%2Fmain.py/image")
        assert res.status_code in (400, 404)

    def test_built_in_samples_list_and_quality_check(self, client: TestClient) -> None:
        res = client.get("/api/samples")
        assert res.status_code == 200
        samples = res.json()["samples"]
        assert len(samples) >= 5
        first_id = samples[0]["id"]
        img_res = client.get(f"/api/samples/{first_id}/image")
        assert img_res.status_code == 200
        assert img_res.headers["content-type"] == "image/png"
        qc_res = client.post(f"/api/samples/{first_id}/quality-check")
        assert qc_res.status_code == 200
        assert qc_res.json()["quality"]["status"] == samples[0]["expected_quality"]

    def test_rejects_bad_upload_mime_via_api(self, client: TestClient) -> None:
        res = client.post("/api/quality-check", files={"file": ("fake.jpg", b"not an image at all", "image/jpeg")})
        assert res.status_code == 415
