"""Dataset summary, distribution, and sample CSV router."""

import io
import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse

from backend.config import TEST_PARQUET_PATH
from backend.services import reports_service
from backend.services.model_service import model_service

router = APIRouter(prefix="/api/dataset", tags=["dataset"])


@router.get("/summary")
def dataset_summary():
    try:
        return reports_service.get_dataset_summary()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/distribution")
def dataset_distribution():
    try:
        return reports_service.get_dataset_distribution()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/sample-csv")
def download_sample_csv(rows: int = Query(default=40, ge=5, le=200)):
    """Provide a sample CSV from the held-out test set for immediate testing."""
    if not TEST_PARQUET_PATH.exists():
        raise HTTPException(status_code=404, detail="Sample dataset not available.")
    model_service.ensure_loaded()
    cols = model_service.features + ["Label", "Label_binary"]
    df = pd.read_parquet(TEST_PARQUET_PATH, columns=cols)
    benign = df[df["Label_binary"] == 0].sample(
        n=min(rows // 2, (df["Label_binary"] == 0).sum()), random_state=42
    )
    attack = df[df["Label_binary"] == 1].sample(
        n=min(rows - len(benign), (df["Label_binary"] == 1).sum()), random_state=42
    )
    sample_df = (
        pd.concat([benign, attack])
        .sample(frac=1.0, random_state=42)
        .reset_index(drop=True)
    )
    buf = io.StringIO()
    sample_df.to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={
            "Content-Disposition": "attachment; filename=cicddos2019_top10_sample.csv"
        },
    )
