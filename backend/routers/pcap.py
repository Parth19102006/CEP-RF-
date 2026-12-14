"""PCAP / PCAPNG upload, background parsing, status polling, and CSV export endpoints."""

from __future__ import annotations

import io
from pathlib import Path
import pandas as pd
from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from backend.config import MAX_PCAP_UPLOAD_BYTES
from backend.services.pcap_service import pcap_service

router = APIRouter(prefix="/api/pcap", tags=["pcap"])


@router.post("/upload")
async def upload_pcap(
    background_tasks: BackgroundTasks, file: UploadFile = File(...)
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")
    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".pcap", ".pcapng"}:
        raise HTTPException(
            status_code=400,
            detail="Only .pcap and .pcapng capture files are supported.",
        )

    raw_bytes = await file.read()
    if len(raw_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded capture file is empty.")
    if len(raw_bytes) > MAX_PCAP_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"PCAP exceeds maximum allowed size ({MAX_PCAP_UPLOAD_BYTES // (1024 * 1024)} MB).",
        )

    job_id = pcap_service.create_job(file.filename, len(raw_bytes))
    background_tasks.add_task(pcap_service.process_pcap_file, job_id, raw_bytes, suffix)
    return {
        "job_id": job_id,
        "status": "queued",
        "filename": file.filename,
        "file_size_bytes": len(raw_bytes),
    }


@router.get("/status/{job_id}")
def pcap_status(job_id: str):
    job = pcap_service.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"PCAP job {job_id} not found.")
    return job


@router.get("/export/{job_id}")
def pcap_export_csv(job_id: str):
    job = pcap_service.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"PCAP job {job_id} not found.")
    if job["status"] != "completed":
        raise HTTPException(status_code=400, detail="PCAP job is not completed yet.")

    rows: list[dict] = []
    if job["predictions_allowed"] and job["predictions"]:
        for rec in job["predictions"]:
            flat = {
                "row_index": rec["row_index"],
                "flow_id": rec.get("flow_id", ""),
                "protocol": rec.get("protocol", ""),
                "duration_seconds": rec.get("duration_seconds", ""),
                "predicted_class": rec["predicted_class"],
                "predicted_label": rec["predicted_label"],
                "probability_benign": rec["probability_benign"],
                "probability_malicious": rec["probability_malicious"],
            }
            flat.update(rec["features"])
            rows.append(flat)
    elif job["preview_features"]:
        rows = job["preview_features"]
    else:
        raise HTTPException(status_code=400, detail="No extracted flows to export.")

    df = pd.DataFrame(rows)
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={
            "Content-Disposition": f"attachment; filename=pcap_flows_{job_id[:8]}.csv"
        },
    )
