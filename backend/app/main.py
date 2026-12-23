"""DermaLens AI FastAPI application entrypoint."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import settings
from app.constants import CLASS_CODES
from app.routers import analyze, model_info, samples
from app.schemas import HealthResponse
from app.services.inference import engine


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.api_title,
        version=settings.api_version,
        description=(
            "Privacy-first, in-memory dermatology screening research API with "
            "OpenCV image quality gating, calibrated 7-class HAM10000 ONNX inference, "
            "and exact Grad-CAM attribution."
        ),
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.get("/api/health", response_model=HealthResponse, tags=["health"])
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok" if engine.model_ready else "degraded",
            service="DermaLens AI",
            version=settings.api_version,
            model_ready=engine.model_ready,
            architecture=engine.architecture,
            model_reason=engine.load_error,
            classes=CLASS_CODES,
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error while processing request."},
        )

    app.include_router(analyze.router)
    app.include_router(samples.router)
    app.include_router(model_info.router)
    return app


app = create_app()
