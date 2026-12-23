"""Pydantic v2 request and response contracts for DermaLens AI."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str
    version: str
    model_ready: bool
    architecture: Optional[str] = None
    model_reason: Optional[str] = None
    classes: List[str]


class QualityIssue(BaseModel):
    code: str
    severity: Literal["warn", "poor"]
    message: str


class QualityReport(BaseModel):
    status: Literal["pass", "warn", "poor"]
    width: int
    height: int
    mime_type: str
    original_mode: str
    file_size_bytes: int
    blur_score: float = Field(description="Laplacian variance on normalized grayscale frame")
    brightness_mean: float = Field(description="Mean pixel luminance (0–255)")
    contrast_std: float = Field(description="Luminance standard deviation")
    dark_pixel_ratio: float
    overexposed_pixel_ratio: float
    exif_stripped: bool = True
    issues: List[QualityIssue]
    recommendations: List[str]


class QualityCheckResponse(BaseModel):
    quality: QualityReport
    preview_data_url: str
    model_ready: bool
    disclaimer: str


class ClassProbability(BaseModel):
    code: str
    name: str
    short_name: str
    probability: float
    risk_tier: str
    category: str
    color: str


class GradCamPayload(BaseModel):
    target_class: str
    method: str = "exact_gap_cam_onnx"
    peak_activation_x: float
    peak_activation_y: float
    high_focus_ratio: float
    original_data_url: str
    heatmap_data_url: str
    overlay_data_url: str


class AbcdeItem(BaseModel):
    letter: str
    title: str
    prompt: str


class AnalysisResponse(BaseModel):
    analysis_id: str
    source: str
    top_class: ClassProbability
    probabilities: List[ClassProbability]
    high_attention_probability: float
    confidence_temperature: float
    uncertainty_threshold: float
    is_uncertain: bool
    uncertainty_reason: Optional[str] = None
    educational_description: str
    guidance: List[str]
    abcde_checklist: List[AbcdeItem]
    quality: QualityReport
    gradcam: GradCamPayload
    architecture: str
    disclaimer: str


class SampleItem(BaseModel):
    id: str
    title: str
    description: str
    expected_quality: Literal["pass", "warn", "poor"]
    is_synthetic: bool = True
    notes: str
    image_url: str


class SampleListResponse(BaseModel):
    samples: List[SampleItem]
    notice: str


class ModelInfoResponse(BaseModel):
    model_ready: bool
    model_reason: Optional[str] = None
    card: Dict[str, Any]
    classes: List[Dict[str, Any]]
    abcde_checklist: List[AbcdeItem]
    disclaimer: str
