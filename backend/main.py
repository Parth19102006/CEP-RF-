"""FastAPI application entrypoint for CEP Network Intrusion Detection Dashboard."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import CORS_ORIGINS
from backend.routers import dataset, explain, health, model, pcap, predict, replay
from backend.services.model_service import model_service
from backend.services.replay_service import replay_service
from backend.services.shap_service import shap_service

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("cep.main")


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    app_instance.state.startup_error = None
    logger.info("Loading Top-10 Random Forest model and SHAP TreeExplainer...")
    try:
        model_service.load()
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to load Top-10 Random Forest model: %s", exc)
        app_instance.state.startup_error = f"Model load failed: {exc}"

    if model_service.is_loaded:
        try:
            shap_service.load()
        except Exception as exc:  # noqa: BLE001
            logger.exception("Failed to initialize SHAP TreeExplainer: %s", exc)
            app_instance.state.startup_error = f"SHAP init failed: {exc}"
    yield
    replay_service.stop()
    logger.info("CEP backend shutdown complete.")


app = FastAPI(
    title="CEP — Cybersecurity Event Prediction API",
    description=(
        "REST API for CIC-DDoS2019 Optimized Top-10 Random Forest inference, "
        "SHAP explainability, PCAP/PCAPNG flow extraction, and dataset replay."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(model.router)
app.include_router(dataset.router)
app.include_router(predict.router)
app.include_router(explain.router)
app.include_router(pcap.router)
app.include_router(replay.router)
