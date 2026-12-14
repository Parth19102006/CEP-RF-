"""SHAP global and local explainability endpoints."""

from fastapi import APIRouter, HTTPException, Query

from backend.schemas import LocalExplainRequest, LocalExplainResponse
from backend.services.shap_service import shap_service

router = APIRouter(prefix="/api/explain", tags=["explainability"])


@router.get("/global")
def explain_global(sample_size: int = Query(default=200, ge=20, le=500)):
    try:
        return shap_service.get_global_explanations(sample_size=sample_size)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/local", response_model=LocalExplainResponse)
def explain_local(payload: LocalExplainRequest):
    try:
        return shap_service.explain_local(payload.features)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
