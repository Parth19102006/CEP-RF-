"""Model metadata, evaluation metrics, and feature importance routers."""

from fastapi import APIRouter, HTTPException

from backend.services import reports_service

router = APIRouter(prefix="/api/model", tags=["model"])


@router.get("/info")
def model_info():
    try:
        return reports_service.get_model_info()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/metrics")
def model_metrics():
    try:
        return reports_service.get_model_metrics()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/feature-importance")
def model_feature_importance():
    try:
        return reports_service.get_feature_importance()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
