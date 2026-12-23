"""ONNX Runtime inference service with fail-closed loading & calibration.

Fixes legacy app.py silent-random-weights bug:
- Never initializes untrained random weights when model artifacts are missing.
- Exposes explicit `model_ready` boolean and diagnostic `load_error`.
- Applies temperature-scaled softmax, uncertainty gating, and exact Grad-CAM.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.config import settings
from app.constants import (
    CLASS_CODES,
    CLASS_METADATA,
    DISCLAIMER_TEXT,
    MALIGNANT_OR_PRECANCEROUS_CODES,
    NUM_CLASSES,
)
from app.schemas import ClassProbability, GradCamPayload
from app.services.gradcam import generate_gradcam

logger = logging.getLogger("dermalens.inference")


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(temperature, 1e-6)
    shifted = scaled - np.max(scaled)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


class InferenceEngine:
    """Thread-safe wrapper around ONNX Runtime CPU session + Grad-CAM weights."""

    def __init__(self) -> None:
        self.session: Any = None
        self.input_name: str = "input"
        self.classifier_weights: Optional[np.ndarray] = None
        self.temperature: float = settings.default_temperature
        self.architecture: Optional[str] = None
        self.model_ready: bool = False
        self.load_error: Optional[str] = None
        self.manifest: Dict[str, Any] = {}
        self.load()

    def load(self) -> None:
        """Attempt strict artifact loading; fail loudly into `model_ready=False` if absent."""
        self.session = None
        self.classifier_weights = None
        self.model_ready = False
        self.load_error = None
        self.architecture = None
        self.manifest = {}

        model_path = settings.model_path
        weights_path = settings.classifier_weights_path
        manifest_path = settings.export_manifest_path

        if not model_path.exists():
            self.load_error = (
                f"Trained ONNX model not found at '{model_path.name}'. "
                "Run backend/ml_pipeline/DermaLens_HAM10000_Colab.ipynb on a free GPU "
                "and place dermalens_ham10000.onnx, classifier_weights.npy, export_manifest.json, "
                "and model_card.json inside backend/artifacts/."
            )
            logger.warning(self.load_error)
            return

        if not weights_path.exists():
            self.load_error = (
                f"Grad-CAM classifier weights not found at '{weights_path.name}'. "
                "Re-run export_onnx.py to generate both the ONNX graph and classifier_weights.npy."
            )
            logger.warning(self.load_error)
            return

        try:
            import onnxruntime as ort

            if manifest_path.exists():
                self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                self.temperature = float(self.manifest.get("temperature", settings.default_temperature))
                self.architecture = self.manifest.get("arch")

            weights = np.load(weights_path).astype(np.float32)
            if weights.ndim != 2 or weights.shape[0] != NUM_CLASSES:
                raise ValueError(
                    f"Expected classifier_weights shape ({NUM_CLASSES}, C), got {weights.shape}."
                )

            session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
            self.input_name = session.get_inputs()[0].name
            output_names = [o.name for o in session.get_outputs()]
            if len(output_names) < 2:
                raise ValueError(
                    "ONNX model must export two outputs (logits, feature_maps) for Grad-CAM. "
                    "Use backend/ml_pipeline/export_onnx.py."
                )

            self.session = session
            self.classifier_weights = weights
            self.model_ready = True
            self.architecture = self.architecture or "efficientnet_b0"
            logger.info(
                "Loaded DermaLens ONNX model (%s, T=%.4f, weights=%s)",
                self.architecture,
                self.temperature,
                weights.shape,
            )
        except Exception as exc:
            self.load_error = f"Failed to load ONNX artifacts: {exc}"
            logger.exception(self.load_error)

    def predict(
        self,
        tensor_nchw: np.ndarray,
        crop_rgb_uint8: np.ndarray,
    ) -> Tuple[List[ClassProbability], float, bool, Optional[str], GradCamPayload]:
        """Run calibrated 7-class inference and exact Grad-CAM attribution."""
        if not self.model_ready or self.session is None or self.classifier_weights is None:
            raise RuntimeError(self.load_error or "Model artifacts are not loaded.")

        outputs = self.session.run(None, {self.input_name: tensor_nchw})
        logits = np.asarray(outputs[0], dtype=np.float32)[0]
        feature_maps = np.asarray(outputs[1], dtype=np.float32)

        probs = _softmax(logits, temperature=self.temperature)
        ranked_indices = np.argsort(probs)[::-1]

        prob_items: List[ClassProbability] = []
        for idx in ranked_indices:
            code = CLASS_CODES[int(idx)]
            meta = CLASS_METADATA[code]
            prob_items.append(
                ClassProbability(
                    code=code,
                    name=meta["name"],
                    short_name=meta["short_name"],
                    probability=round(float(probs[idx]), 4),
                    risk_tier=meta["risk_tier"],
                    category=meta["category"],
                    color=meta["color"],
                )
            )

        high_attention_prob = float(
            sum(probs[CLASS_CODES.index(c)] for c in MALIGNANT_OR_PRECANCEROUS_CODES)
        )

        top = prob_items[0]
        is_uncertain = top.probability < settings.uncertainty_threshold
        uncertainty_reason: Optional[str] = None
        if is_uncertain:
            uncertainty_reason = (
                f"Top calibrated confidence ({top.probability * 100:.1f}%) is below the "
                f"{settings.uncertainty_threshold * 100:.0f}% screening certainty gate — "
                "treat as inconclusive and consult a dermatologist."
            )

        top_idx = int(ranked_indices[0])
        gradcam = generate_gradcam(
            feature_maps=feature_maps,
            classifier_weights=self.classifier_weights,
            target_class_idx=top_idx,
            target_class_code=top.code,
            crop_rgb_uint8=crop_rgb_uint8,
        )

        return (
            prob_items,
            round(high_attention_prob, 4),
            is_uncertain,
            uncertainty_reason,
            gradcam,
        )

    def load_model_card(self) -> Dict[str, Any]:
        """Load verified model card JSON, or return honest un-trained default."""
        card_path = settings.model_card_path
        if card_path.exists():
            try:
                card = json.loads(card_path.read_text(encoding="utf-8"))
                card["model_ready"] = self.model_ready
                return card
            except Exception as exc:
                logger.error("Failed reading model_card.json: %s", exc)

        return {
            "project": "DermaLens AI",
            "status": "awaiting_training",
            "model_ready": False,
            "generated_at": None,
            "architecture": "efficientnet_b0",
            "dataset": {
                "name": "HAM10000 (ISIC 2018 Task 3)",
                "num_classes": NUM_CLASSES,
                "classes": CLASS_CODES,
                "split_strategy": "StratifiedGroupKFold (10-fold, grouped strictly by lesion_id, 80/10/10)",
                "test_images": None,
                "test_unique_lesions": None,
            },
            "training": None,
            "metrics": None,
            "limitations": [
                "No trained ONNX checkpoint is currently installed — zero synthetic metrics are shown.",
                "HAM10000 predominantly contains lighter skin phototypes (Fitzpatrick I–III); accuracy may degrade on darker skin tones (IV–VI).",
                "Clinical dermoscopy images differ from smartphone macro photos with glare, hair, or uneven lighting.",
                "Educational screening prototype only — cannot determine melanoma staging or replace biopsy.",
            ],
            "disclaimer": DISCLAIMER_TEXT,
        }


# Singleton engine loaded once at process startup
engine = InferenceEngine()
