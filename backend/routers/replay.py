"""Dataset replay simulation endpoints."""

from fastapi import APIRouter

from backend.schemas import ReplayStartRequest
from backend.services.replay_service import replay_service

router = APIRouter(prefix="/api/replay", tags=["replay"])


@router.post("/start")
def start_replay(payload: ReplayStartRequest | None = None):
    req = payload or ReplayStartRequest()
    return replay_service.start(
        speed_flows_per_sec=req.speed_flows_per_sec,
        batch_size=req.batch_size,
        start_offset=req.start_offset,
        max_flows=req.max_flows,
    )


@router.post("/pause")
def pause_replay():
    return replay_service.pause()


@router.post("/resume")
def resume_replay():
    return replay_service.resume()


@router.post("/stop")
def stop_replay():
    return replay_service.stop()


@router.get("/status")
def replay_status():
    return replay_service.get_status()
