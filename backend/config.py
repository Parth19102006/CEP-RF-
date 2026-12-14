"""Environment-based configuration and repository artifact paths."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = Path(
    os.getenv("CEP_MODEL_PATH", PROJECT_ROOT / "models" / "rf_final_top_10.joblib")
)
PREPROCESSING_METADATA_PATH = Path(
    os.getenv(
        "CEP_PREPROCESSING_METADATA_PATH",
        PROJECT_ROOT / "reports" / "preprocessing" / "preprocessing_metadata.json",
    )
)
FINAL_TOP10_RESULTS_PATH = Path(
    os.getenv(
        "CEP_FINAL_TOP10_RESULTS_PATH",
        PROJECT_ROOT / "reports" / "final_evaluation" / "final_post_ht_top_10_results.json",
    )
)
FINAL_COMPARISON_PATH = Path(
    os.getenv(
        "CEP_FINAL_COMPARISON_PATH",
        PROJECT_ROOT / "reports" / "final_evaluation" / "final_post_ht_comparison.json",
    )
)
FEATURE_SELECTION_COMPARISON_PATH = Path(
    os.getenv(
        "CEP_FEATURE_SELECTION_COMPARISON_PATH",
        PROJECT_ROOT / "reports" / "feature_selection" / "model_comparison.csv",
    )
)
DATASET_CHARACTERIZATION_PATH = Path(
    os.getenv(
        "CEP_DATASET_CHARACTERIZATION_PATH",
        PROJECT_ROOT / "reports" / "dataset_audit" / "dataset_characterization.csv",
    )
)
TEST_PARQUET_PATH = Path(
    os.getenv(
        "CEP_TEST_PARQUET_PATH",
        PROJECT_ROOT / "data" / "processed" / "phase3" / "test.parquet",
    )
)

CORS_ORIGINS: list[str] = [
    origin.strip()
    for origin in os.getenv(
        "CEP_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
    ).split(",")
    if origin.strip()
]

MAX_CSV_UPLOAD_BYTES: int = int(os.getenv("CEP_MAX_CSV_BYTES", str(50 * 1024 * 1024)))
MAX_CSV_ROWS: int = int(os.getenv("CEP_MAX_CSV_ROWS", "50000"))
MAX_PCAP_UPLOAD_BYTES: int = int(os.getenv("CEP_MAX_PCAP_BYTES", str(25 * 1024 * 1024)))
MAX_PCAP_PACKETS: int = int(os.getenv("CEP_MAX_PCAP_PACKETS", "50000"))
MAX_SHAP_GLOBAL_SAMPLES: int = int(os.getenv("CEP_MAX_SHAP_GLOBAL_SAMPLES", "500"))

CLASS_LABELS: dict[int, str] = {
    0: "Benign",
    1: "Malicious (DDoS)",
}
