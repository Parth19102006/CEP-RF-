"""Progressive dataset replay simulation service using real CIC-DDoS2019 test records."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

import pandas as pd

from backend.config import CLASS_LABELS, TEST_PARQUET_PATH
from backend.services.model_service import model_service

logger = logging.getLogger("cep.replay_service")


class ReplayService:
    """Streams real held-out test records progressively for simulation."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._dataset_df: pd.DataFrame | None = None

        self.status: str = "idle"  # idle | running | paused | stopped | completed
        self.speed_flows_per_sec: float = 15.0
        self.batch_size: int = 5
        self.max_flows: int = 500
        self.cursor: int = 0
        self.processed_count: int = 0
        self.benign_count: int = 0
        self.malicious_count: int = 0
        self.timeline: list[dict[str, Any]] = []
        self.recent_predictions: list[dict[str, Any]] = []

    def _ensure_dataset(self) -> pd.DataFrame:
        if self._dataset_df is None:
            model_service.ensure_loaded()
            if not TEST_PARQUET_PATH.exists():
                raise FileNotFoundError(
                    f"Replay dataset not found: {TEST_PARQUET_PATH}"
                )
            cols = model_service.features + ["Label", "Label_binary"]
            df = pd.read_parquet(TEST_PARQUET_PATH, columns=cols)
            # Interleave benign and attack samples deterministically for informative replay
            benign = df[df["Label_binary"] == 0].sample(
                n=min(2500, (df["Label_binary"] == 0).sum()), random_state=42
            )
            attack = df[df["Label_binary"] == 1].sample(
                n=min(2500, (df["Label_binary"] == 1).sum()), random_state=42
            )
            mixed = (
                pd.concat([benign, attack])
                .sample(frac=1.0, random_state=42)
                .reset_index(drop=True)
            )
            self._dataset_df = mixed
        return self._dataset_df

    def start(
        self,
        speed_flows_per_sec: float = 15.0,
        batch_size: int = 5,
        start_offset: int = 0,
        max_flows: int = 500,
    ) -> dict[str, Any]:
        self.stop()
        df = self._ensure_dataset()

        with self._lock:
            self.speed_flows_per_sec = speed_flows_per_sec
            self.batch_size = batch_size
            self.max_flows = min(max_flows, len(df))
            self.cursor = min(start_offset, max(len(df) - 1, 0))
            self.processed_count = 0
            self.benign_count = 0
            self.malicious_count = 0
            self.timeline = []
            self.recent_predictions = []
            self.status = "running"

        self._stop_event.clear()
        self._pause_event.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        return self.get_status()

    def pause(self) -> dict[str, Any]:
        with self._lock:
            if self.status == "running":
                self._pause_event.set()
                self.status = "paused"
        return self.get_status()

    def resume(self) -> dict[str, Any]:
        with self._lock:
            if self.status == "paused":
                self._pause_event.clear()
                self.status = "running"
        return self.get_status()

    def stop(self) -> dict[str, Any]:
        self._stop_event.set()
        self._pause_event.clear()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        with self._lock:
            if self.status in {"running", "paused"}:
                self.status = "stopped"
        return self.get_status()

    def _run_loop(self) -> None:
        df = self._ensure_dataset()
        while not self._stop_event.is_set():
            if self._pause_event.is_set():
                time.sleep(0.1)
                continue

            with self._lock:
                if self.processed_count >= self.max_flows or self.cursor >= len(df):
                    self.status = "completed"
                    break
                take = min(
                    self.batch_size,
                    self.max_flows - self.processed_count,
                    len(df) - self.cursor,
                )
                batch_df = df.iloc[self.cursor : self.cursor + take]
                self.cursor += take
                speed = max(self.speed_flows_per_sec, 1.0)

            x_clean, _ = model_service.preprocess_features(batch_df)
            preds = model_service.model.predict(x_clean)
            probas = model_service.model.predict_proba(x_clean)

            batch_benign = int((preds == 0).sum())
            batch_malicious = int((preds == 1).sum())

            new_rows: list[dict[str, Any]] = []
            feat_dicts = x_clean.to_dict(orient="records")
            for i in range(len(preds)):
                cls = int(preds[i])
                new_rows.append(
                    {
                        "flow_seq": self.processed_count + i + 1,
                        "predicted_class": cls,
                        "predicted_label": CLASS_LABELS.get(cls, str(cls)),
                        "probability_malicious": float(probas[i, 1]),
                        "confidence": float(probas[i, cls]),
                        "ground_truth_label": str(batch_df.iloc[i]["Label"]),
                        "features": {k: float(v) for k, v in feat_dicts[i].items()},
                    }
                )

            with self._lock:
                self.processed_count += take
                self.benign_count += batch_benign
                self.malicious_count += batch_malicious
                self.timeline.append(
                    {
                        "step": len(self.timeline) + 1,
                        "processed_total": self.processed_count,
                        "batch_benign": batch_benign,
                        "batch_malicious": batch_malicious,
                        "cumulative_benign": self.benign_count,
                        "cumulative_malicious": self.malicious_count,
                    }
                )
                if len(self.timeline) > 100:
                    self.timeline = self.timeline[-100:]

                self.recent_predictions = (new_rows[::-1] + self.recent_predictions)[:50]

            time.sleep(take / speed)

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "mode": "SIMULATION / DATASET REPLAY",
                "source_dataset": "data/processed/phase3/test.parquet (CIC-DDoS2019 held-out split)",
                "status": self.status,
                "speed_flows_per_sec": self.speed_flows_per_sec,
                "batch_size": self.batch_size,
                "max_flows": self.max_flows,
                "processed_count": self.processed_count,
                "benign_count": self.benign_count,
                "malicious_count": self.malicious_count,
                "timeline": list(self.timeline),
                "recent_predictions": list(self.recent_predictions),
            }


replay_service = ReplayService()
