"""Loads verified ML evaluation, dataset audit, and tuning artifacts from reports/."""

from __future__ import annotations

import csv
import json
from typing import Any

from backend.config import (
    DATASET_CHARACTERIZATION_PATH,
    FEATURE_SELECTION_COMPARISON_PATH,
    FINAL_COMPARISON_PATH,
    FINAL_TOP10_RESULTS_PATH,
    PREPROCESSING_METADATA_PATH,
)
from backend.services.model_service import model_service


def _read_json(path) -> dict[str, Any] | list[Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required report artifact not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv_rows(path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Required CSV report not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def get_model_info() -> dict[str, Any]:
    model_service.ensure_loaded()
    top10_report = _read_json(FINAL_TOP10_RESULTS_PATH)
    model = model_service.model
    params = model.get_params()
    return {
        "model_name": "Optimized Random Forest (Top-10)",
        "artifact_path": str(model_service.model_path.name),
        "dataset": top10_report.get("dataset", "CIC-DDoS2019"),
        "feature_set_name": top10_report.get("feature_set_name", "Top-10"),
        "feature_count": len(model_service.features),
        "features": model_service.features,
        "training_medians": model_service.training_medians,
        "class_mapping": {"0": "Benign", "1": "Malicious (DDoS)"},
        "hyperparameters": {
            "n_estimators": params.get("n_estimators"),
            "max_depth": params.get("max_depth"),
            "min_samples_split": params.get("min_samples_split"),
            "min_samples_leaf": params.get("min_samples_leaf"),
            "max_features": params.get("max_features"),
            "criterion": params.get("criterion"),
            "bootstrap": params.get("bootstrap"),
            "random_state": params.get("random_state"),
        },
        "training_time_seconds": top10_report.get("training_time_seconds"),
        "train_sample_count": top10_report.get("train_sample_count"),
        "test_sample_count": top10_report.get("test_sample_count"),
    }


def get_model_metrics() -> dict[str, Any]:
    top10_report = _read_json(FINAL_TOP10_RESULTS_PATH)
    comparison = _read_json(FINAL_COMPARISON_PATH)
    fs_rows = _read_csv_rows(FEATURE_SELECTION_COMPARISON_PATH)
    feature_reduction_curve = [
        {
            "model": row["model"],
            "feature_count": int(row["feature_count"]),
            "feature_reduction_pct": round(float(row["feature_reduction_pct"]), 2),
            "accuracy": float(row["accuracy"]),
            "precision": float(row["precision"]),
            "recall": float(row["recall"]),
            "f1_score": float(row["f1_score"]),
            "roc_auc": float(row["roc_auc"]),
            "prediction_time_seconds": float(row["test_prediction_time_seconds"]),
        }
        for row in fs_rows
    ]
    return {
        "source_artifact": "reports/final_evaluation/final_post_ht_top_10_results.json",
        "is_historical_evaluation": True,
        "dataset": top10_report["dataset"],
        "evaluation_metrics": top10_report["evaluation_metrics"],
        "train_class_counts": top10_report["train_class_counts"],
        "test_class_counts": top10_report["test_class_counts"],
        "three_way_comparison": comparison.get("comparison_table", []),
        "feature_reduction_curve": feature_reduction_curve,
    }


def get_feature_importance() -> dict[str, Any]:
    model_service.ensure_loaded()
    model = model_service.model
    importances = model.feature_importances_
    items = [
        {
            "feature": name,
            "importance": float(imp),
            "percentage": round(float(imp) * 100.0, 2),
        }
        for name, imp in zip(model_service.features, importances)
    ]
    items.sort(key=lambda x: x["importance"], reverse=True)
    for idx, item in enumerate(items, start=1):
        item["rank"] = idx
    return {
        "method": "Random Forest Mean Decrease in Impurity (Gini)",
        "model_artifact": "models/rf_final_top_10.joblib",
        "features": items,
    }


def get_dataset_summary() -> dict[str, Any]:
    prep = _read_json(PREPROCESSING_METADATA_PATH)
    char_rows = _read_csv_rows(DATASET_CHARACTERIZATION_PATH)
    char_map = {r["metric"]: r["value"] for r in char_rows}
    return {
        "dataset": prep.get("dataset", "CIC-DDoS2019"),
        "total_flow_rows": int(char_map.get("total_flow_rows", 0)),
        "parquet_file_count": int(char_map.get("parquet_file_count", 0)),
        "original_column_count": prep.get("original_column_count"),
        "original_feature_count": prep.get("original_feature_count_excluding_target"),
        "removed_constant_feature_count": prep.get("removed_constant_feature_count"),
        "removed_constant_features": prep.get("removed_constant_features", []),
        "retained_feature_count": prep.get("final_feature_count"),
        "selected_top10_count": 10,
        "benign_row_count": int(char_map.get("benign_row_count", 0)),
        "attack_row_count": int(char_map.get("attack_row_count", 0)),
        "unique_label_count": int(char_map.get("unique_label_count", 0)),
        "majority_class": char_map.get("majority_class"),
        "minority_class": char_map.get("minority_class"),
        "rows_processed": prep.get("rows_processed", {}),
        "scaling_applied": prep.get("scaling_applied", False),
        "scaling_decision": prep.get("scaling_decision", ""),
        "missing_inf_decision": prep.get("missing_inf_handling", {}).get("decision", ""),
    }


def get_dataset_distribution() -> dict[str, Any]:
    prep = _read_json(PREPROCESSING_METADATA_PATH)
    dist = prep.get("label_distribution", [])
    training = [r for r in dist if r.get("split") == "training"]
    testing = [r for r in dist if r.get("split") == "testing"]

    combined_attacks: dict[str, int] = {}
    total_benign = 0
    total_attack = 0
    for row in dist:
        count = int(row["row_count"])
        if int(row["binary_target"]) == 0:
            total_benign += count
        else:
            total_attack += count
            lbl = row["label"]
            combined_attacks[lbl] = combined_attacks.get(lbl, 0) + count

    attack_categories = [
        {"category": k, "count": v}
        for k, v in sorted(combined_attacks.items(), key=lambda x: x[1], reverse=True)
    ]

    return {
        "binary_distribution": [
            {"name": "Attack / DDoS", "value": total_attack, "binary_target": 1},
            {"name": "Benign", "value": total_benign, "binary_target": 0},
        ],
        "attack_categories": attack_categories,
        "training_distribution": training,
        "testing_distribution": testing,
    }
