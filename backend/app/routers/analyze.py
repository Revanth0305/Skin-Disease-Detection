"""In-memory image quality check and calibrated 7-class analysis endpoints."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, File, HTTPException, Response, UploadFile
from fastapi.responses import JSONResponse

from app.config import settings
from app.constants import ABCDE_CHECKLIST, CLASS_METADATA, DISCLAIMER_TEXT
from app.routers.samples import get_sample_bytes
from app.schemas import AbcdeItem, AnalysisResponse, QualityCheckResponse
from app.services.inference import engine
from app.services.preprocess import (
    ImageValidationError,
    encode_rgb_png_data_url,
    validate_and_preprocess,
)
from app.services.quality import evaluate_image_quality

router = APIRouter(prefix="/api", tags=["analysis"])


async def _read_upload_bounded(file: UploadFile) -> bytes:
    """Read upload bytes safely with a hard cap (+1 byte to detect overflow)."""
    max_bytes = settings.max_upload_bytes
    raw = await file.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Image exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB.",
        )
    return raw


def _run_analysis_pipeline(raw_bytes: bytes, source_label: str, response: Response) -> AnalysisResponse | JSONResponse:
    """Shared strictly in-memory pipeline for both uploaded files and allowlisted samples."""
    response.headers["Cache-Control"] = "no-store"

    try:
        prepared = validate_and_preprocess(raw_bytes)
    except ImageValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    quality = evaluate_image_quality(prepared)

    # Fail closed — never return fake/random predictions when model weights are missing
    if not engine.model_ready:
        return JSONResponse(
            status_code=503,
            headers={"Cache-Control": "no-store"},
            content={
                "error_code": "MODEL_NOT_READY",
                "detail": engine.load_error or "Trained ONNX model artifacts are not installed.",
                "quality": quality.model_dump(),
                "preview_data_url": encode_rgb_png_data_url(prepared.crop_rgb_uint8),
                "disclaimer": DISCLAIMER_TEXT,
            },
        )

    probs, high_attention_prob, is_uncertain, uncertainty_reason, gradcam = engine.predict(
        tensor_nchw=prepared.tensor_nchw,
        crop_rgb_uint8=prepared.crop_rgb_uint8,
    )
    top = probs[0]
    meta = CLASS_METADATA[top.code]

    return AnalysisResponse(
        analysis_id=str(uuid.uuid4()),
        source=source_label,
        top_class=top,
        probabilities=probs,
        high_attention_probability=high_attention_prob,
        confidence_temperature=engine.temperature,
        uncertainty_threshold=settings.uncertainty_threshold,
        is_uncertain=is_uncertain,
        uncertainty_reason=uncertainty_reason,
        educational_description=meta["description"],
        guidance=meta["guidance"],
        abcde_checklist=[AbcdeItem(**item) for item in ABCDE_CHECKLIST],
        quality=quality,
        gradcam=gradcam,
        architecture=engine.architecture or "efficientnet_b0",
        disclaimer=DISCLAIMER_TEXT,
    )


@router.post("/quality-check", response_model=QualityCheckResponse)
async def quality_check(response: Response, file: UploadFile = File(...)) -> QualityCheckResponse:
    """Always-available OpenCV image quality gate + metadata-stripped preview."""
    response.headers["Cache-Control"] = "no-store"
    raw_bytes = await _read_upload_bounded(file)
    try:
        prepared = validate_and_preprocess(raw_bytes)
    except ImageValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    quality = evaluate_image_quality(prepared)
    return QualityCheckResponse(
        quality=quality,
        preview_data_url=encode_rgb_png_data_url(prepared.crop_rgb_uint8),
        model_ready=engine.model_ready,
        disclaimer=DISCLAIMER_TEXT,
    )


@router.post("/analyze", response_model=AnalysisResponse)
async def analyze_image(response: Response, file: UploadFile = File(...)):
    """Run full in-memory quality gate + calibrated 7-class ONNX inference + Grad-CAM."""
    raw_bytes = await _read_upload_bounded(file)
    return _run_analysis_pipeline(raw_bytes, source_label="upload", response=response)


@router.post("/samples/{sample_id}/analyze", response_model=AnalysisResponse)
def analyze_sample(sample_id: str, response: Response):
    """Run full quality gate + inference on a built-in allowlisted sample phantom."""
    raw_bytes = get_sample_bytes(sample_id)
    return _run_analysis_pipeline(raw_bytes, source_label=f"sample:{sample_id}", response=response)


@router.post("/samples/{sample_id}/quality-check", response_model=QualityCheckResponse)
def quality_check_sample(sample_id: str, response: Response) -> QualityCheckResponse:
    """Run OpenCV quality gate on a built-in allowlisted sample phantom."""
    response.headers["Cache-Control"] = "no-store"
    raw_bytes = get_sample_bytes(sample_id)
    prepared = validate_and_preprocess(raw_bytes)
    quality = evaluate_image_quality(prepared)
    return QualityCheckResponse(
        quality=quality,
        preview_data_url=encode_rgb_png_data_url(prepared.crop_rgb_uint8),
        model_ready=engine.model_ready,
        disclaimer=DISCLAIMER_TEXT,
    )
