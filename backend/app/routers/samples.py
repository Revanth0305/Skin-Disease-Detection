"""Built-in sample pack router (safe allowlisted access, zero path traversal)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from app.config import settings
from app.schemas import SampleItem, SampleListResponse

router = APIRouter(prefix="/api/samples", tags=["samples"])


def load_sample_manifest() -> List[Dict]:
    manifest_path = settings.samples_dir / "manifest.json"
    if not manifest_path.exists():
        return []
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def get_sample_bytes(sample_id: str) -> bytes:
    """Resolve sample bytes strictly by allowlisted ID (no arbitrary path joins)."""
    manifest = load_sample_manifest()
    entry = next((item for item in manifest if item["id"] == sample_id), None)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Sample '{sample_id}' not found.")

    samples_root = settings.samples_dir.resolve()
    target = (samples_root / entry["filename"]).resolve()
    if samples_root not in target.parents or not target.is_file():
        raise HTTPException(status_code=404, detail="Sample asset unavailable.")
    return target.read_bytes()


@router.get("", response_model=SampleListResponse)
def list_samples() -> SampleListResponse:
    manifest = load_sample_manifest()
    items = [
        SampleItem(
            id=item["id"],
            title=item["title"],
            description=item["description"],
            expected_quality=item["expected_quality"],
            is_synthetic=item.get("is_synthetic", True),
            notes=item["notes"],
            image_url=f"/api/samples/{item['id']}/image",
        )
        for item in manifest
    ]
    return SampleListResponse(
        samples=items,
        notice=(
            "Built-in items are synthetic dermatology-style calibration phantoms designed "
            "to verify the OpenCV image quality gate (focus, lighting, glare, resolution) "
            "and test the inference pipeline without redistributing clinical patient imagery."
        ),
    )


@router.get("/{sample_id}/image")
def fetch_sample_image(sample_id: str) -> Response:
    data = get_sample_bytes(sample_id)
    return Response(content=data, media_type="image/png", headers={"Cache-Control": "public, max-age=3600"})
