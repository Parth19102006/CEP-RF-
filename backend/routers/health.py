"""Health check router."""

from fastapi import APIRouter, Request

from backend.schemas import HealthResponse
from backend.services.model_service import model_service
from backend.services.shap_service import shap_service

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check(request: Request) -> HealthResponse:
    startup_error = getattr(request.app.state, "startup_error", None)
    return HealthResponse(
        status="ok" if model_service.is_loaded else "degraded",
        model_loaded=model_service.is_loaded,
        explainer_loaded=shap_service.explainer is not None,
        model_name="Optimized Random Forest (Top-10)",
        feature_count=len(model_service.features),
        startup_error=startup_error,
    )
