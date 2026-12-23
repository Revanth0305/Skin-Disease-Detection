"""Model card, honest held-out metrics, and HAM10000 class metadata endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from app.constants import ABCDE_CHECKLIST, CLASS_CODES, CLASS_METADATA, DISCLAIMER_TEXT
from app.schemas import AbcdeItem, ModelInfoResponse
from app.services.inference import engine

router = APIRouter(prefix="/api", tags=["model-info"])


@router.get("/model-info", response_model=ModelInfoResponse)
def get_model_info() -> ModelInfoResponse:
    return ModelInfoResponse(
        model_ready=engine.model_ready,
        model_reason=engine.load_error,
        card=engine.load_model_card(),
        classes=[CLASS_METADATA[code] for code in CLASS_CODES],
        abcde_checklist=[AbcdeItem(**item) for item in ABCDE_CHECKLIST],
        disclaimer=DISCLAIMER_TEXT,
    )
