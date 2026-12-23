"""Environment-driven Pydantic settings for DermaLens AI backend."""

from __future__ import annotations

from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DERMALENS_",
        env_file=".env",
        extra="ignore",
    )

    env: str = "development"
    api_title: str = "DermaLens AI API"
    api_version: str = "2.0.0"

    # Security & upload guardrails (in-memory only, zero disk writes)
    allowed_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    max_upload_bytes: int = 10 * 1024 * 1024  # 10 MB hard cap
    max_image_pixels: int = 25_000_000  # Decompression-bomb guard

    # Artifacts directory (ONNX model, linear weights, manifest, model card, samples)
    artifacts_dir: Path = BACKEND_ROOT / "artifacts"
    model_filename: str = "dermalens_ham10000.onnx"
    classifier_weights_filename: str = "classifier_weights.npy"
    export_manifest_filename: str = "export_manifest.json"
    model_card_filename: str = "model_card.json"

    # Calibration & uncertainty gating
    uncertainty_threshold: float = 0.55
    default_temperature: float = 1.0

    # OpenCV quality gate thresholds
    min_resolution_px: int = 160
    blur_poor_threshold: float = 35.0
    blur_warn_threshold: float = 85.0
    brightness_dark_threshold: float = 45.0
    brightness_bright_threshold: float = 215.0
    glare_ratio_warn: float = 0.12
    contrast_warn_threshold: float = 22.0

    @property
    def cors_origins(self) -> List[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]

    @property
    def model_path(self) -> Path:
        return self.artifacts_dir / self.model_filename

    @property
    def classifier_weights_path(self) -> Path:
        return self.artifacts_dir / self.classifier_weights_filename

    @property
    def export_manifest_path(self) -> Path:
        return self.artifacts_dir / self.export_manifest_filename

    @property
    def model_card_path(self) -> Path:
        return self.artifacts_dir / self.model_card_filename

    @property
    def samples_dir(self) -> Path:
        return self.artifacts_dir / "samples"


settings = Settings()
