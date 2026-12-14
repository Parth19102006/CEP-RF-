"""Prediction endpoints for single flow and batch CSV upload."""

from __future__ import annotations

import io
import pandas as pd
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from backend.config import MAX_CSV_ROWS, MAX_CSV_UPLOAD_BYTES
from backend.schemas import BatchPredictionResponse, SinglePredictionRequest
from backend.services.model_service import model_service

router = APIRouter(prefix="/api/predict", tags=["predict"])


@router.post("/single")
def predict_single(payload: SinglePredictionRequest):
    try:
        return model_service.predict_single(payload.features)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/csv", response_model=BatchPredictionResponse)
async def predict_csv(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400, detail="Only .csv files are accepted for Traffic Analysis."
        )

    raw = await file.read()
    if len(raw) == 0:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")
    if len(raw) > MAX_CSV_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"CSV exceeds maximum allowed size ({MAX_CSV_UPLOAD_BYTES // (1024 * 1024)} MB).",
        )

    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=400, detail=f"Unable to parse CSV file: {exc}"
        ) from exc

    if len(df) == 0:
        raise HTTPException(status_code=400, detail="CSV contains headers but zero rows.")
    if len(df) > MAX_CSV_ROWS:
        raise HTTPException(
            status_code=413,
            detail=f"CSV has {len(df)} rows; maximum supported per upload is {MAX_CSV_ROWS}.",
        )

    result = model_service.predict_dataframe(df, max_display_rows=1000)
    return result


@router.post("/csv/export")
async def export_csv_predictions(file: UploadFile = File(...)):
    """Run batch prediction on uploaded CSV and stream full results as downloadable CSV."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are accepted.")

    raw = await file.read()
    if len(raw) > MAX_CSV_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="CSV exceeds maximum allowed size.")

    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Unable to parse CSV: {exc}") from exc

    validation = model_service.validate_columns(list(df.columns))
    if not validation["valid"]:
        raise HTTPException(status_code=400, detail=validation["message"])

    x_clean, _ = model_service.preprocess_features(df)
    preds = model_service.model.predict(x_clean)
    probas = model_service.model.predict_proba(x_clean)

    out_df = x_clean.copy()
    out_df.insert(0, "row_index", range(len(out_df)))
    out_df["predicted_class"] = preds.astype(int)
    out_df["predicted_label"] = [
        "Benign" if int(p) == 0 else "Malicious (DDoS)" for p in preds
    ]
    out_df["probability_benign"] = probas[:, 0]
    out_df["probability_malicious"] = probas[:, 1]

    if "Label" in df.columns:
        out_df["ground_truth_label"] = df["Label"].astype(str)

    buf = io.StringIO()
    out_df.to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=cep_predictions.csv"},
    )
