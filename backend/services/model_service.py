"""Centralized model loading, preprocessing, validation, and prediction service."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from backend.config import (
    CLASS_LABELS,
    MODEL_PATH,
    PREPROCESSING_METADATA_PATH,
)

logger = logging.getLogger("cep.model_service")


class ModelService:
    """Loads the frozen Top-10 Random Forest and applies Phase 3 preprocessing."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        metadata_path: Path = PREPROCESSING_METADATA_PATH,
    ) -> None:
        self.model_path = model_path
        self.metadata_path = metadata_path
        self.model: Any = None
        self.features: list[str] = []
        self.training_medians: dict[str, float] = {}
        self.preprocessing_metadata: dict[str, Any] = {}
        self.is_loaded: bool = False

    def load(self) -> None:
        """Load model artifact and saved training medians from disk."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model artifact not found: {self.model_path}")
        if not self.metadata_path.exists():
            raise FileNotFoundError(
                f"Preprocessing metadata not found: {self.metadata_path}"
            )

        self.model = joblib.load(self.model_path)
        self.preprocessing_metadata = json.loads(
            self.metadata_path.read_text(encoding="utf-8")
        )

        if hasattr(self.model, "feature_names_in_"):
            self.features = [str(f) for f in self.model.feature_names_in_]
        else:
            raise RuntimeError(
                "Loaded model does not expose feature_names_in_; cannot guarantee feature order."
            )

        all_medians: dict[str, float] = (
            self.preprocessing_metadata.get("missing_inf_handling", {}).get(
                "training_medians", {}
            )
        )
        missing_medians = [f for f in self.features if f not in all_medians]
        if missing_medians:
            raise KeyError(
                f"Saved training medians missing for features: {missing_medians}"
            )

        self.training_medians = {f: float(all_medians[f]) for f in self.features}
        self.is_loaded = True
        logger.info(
            "Loaded model %s with %d features: %s",
            self.model_path.name,
            len(self.features),
            self.features,
        )

    def ensure_loaded(self) -> None:
        if not self.is_loaded or self.model is None:
            self.load()

    def validate_columns(self, columns: list[str]) -> dict[str, Any]:
        """Validate that all exact Top-10 features are present without substitution."""
        self.ensure_loaded()
        col_set = set(columns)
        missing = [f for f in self.features if f not in col_set]
        extra = [c for c in columns if c not in self.features]
        has_gt = "Label_binary" in col_set or "Label" in col_set
        valid = len(missing) == 0
        if valid:
            msg = f"All {len(self.features)} required Top-10 features detected."
        else:
            msg = (
                f"Missing {len(missing)} required feature(s): {', '.join(missing)}. "
                "Predictions cannot proceed without exact feature columns."
            )
        return {
            "valid": valid,
            "missing_features": missing,
            "extra_columns": extra,
            "detected_columns": columns,
            "has_ground_truth_labels": has_gt,
            "message": msg,
        }

    def preprocess_features(self, df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        """Apply Phase 3 preprocessing using saved training-set medians only.

        1. Select exact 10 features in exact training order.
        2. Coerce non-numeric entries to NaN, replace +Inf/-Inf with NaN.
        3. Impute NaN with saved training medians (never computed from input data).
        4. Cast to float64.
        """
        self.ensure_loaded()
        subset = df[self.features].copy()
        for col in self.features:
            subset[col] = pd.to_numeric(subset[col], errors="coerce")
        subset = subset.replace([np.inf, -np.inf], np.nan)
        imputed_cells = int(subset.isna().sum().sum())
        subset = subset.fillna(value=self.training_medians).astype("float64")
        return subset, imputed_cells

    def _extract_ground_truth(
        self, df: pd.DataFrame
    ) -> tuple[list[str | None], list[int | None]]:
        """Extract optional ground-truth labels strictly for separate evaluation."""
        n = len(df)
        gt_labels: list[str | None] = [None] * n
        gt_binary: list[int | None] = [None] * n

        if "Label" in df.columns:
            raw_labels = df["Label"].astype(str).tolist()
            gt_labels = raw_labels
            if "Label_binary" not in df.columns:
                gt_binary = [
                    0 if lbl.strip().lower() == "benign" else 1 for lbl in raw_labels
                ]

        if "Label_binary" in df.columns:
            parsed = pd.to_numeric(df["Label_binary"], errors="coerce").tolist()
            gt_binary = [
                int(v) if pd.notna(v) and v in (0, 1) else None for v in parsed
            ]
            if "Label" not in df.columns:
                gt_labels = [
                    CLASS_LABELS.get(v, str(v)) if v is not None else None
                    for v in gt_binary
                ]

        return gt_labels, gt_binary

    def _compute_optional_evaluation(
        self, y_true: list[int | None], y_pred: np.ndarray
    ) -> dict[str, Any] | None:
        valid_pairs = [
            (t, int(p)) for t, p in zip(y_true, y_pred) if t is not None
        ]
        if not valid_pairs:
            return None
        yt = np.array([p[0] for p in valid_pairs], dtype=int)
        yp = np.array([p[1] for p in valid_pairs], dtype=int)
        cm = confusion_matrix(yt, yp, labels=[0, 1])
        tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
        return {
            "evaluated_rows": len(valid_pairs),
            "accuracy": float(accuracy_score(yt, yp)),
            "precision": float(precision_score(yt, yp, zero_division=0)),
            "recall": float(recall_score(yt, yp, zero_division=0)),
            "f1_score": float(f1_score(yt, yp, zero_division=0)),
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        }

    def predict_dataframe(
        self, df: pd.DataFrame, max_display_rows: int = 1000
    ) -> dict[str, Any]:
        """Validate, preprocess, and predict on a DataFrame."""
        self.ensure_loaded()
        validation = self.validate_columns(list(df.columns))
        preview_rows = df.head(10).replace({np.nan: None}).to_dict(orient="records")

        if not validation["valid"]:
            return {
                "validation": validation,
                "summary": None,
                "evaluation": None,
                "predictions": [],
                "preview_rows": preview_rows,
                "total_uploaded_rows": len(df),
                "truncated_for_display": False,
            }

        x_clean, imputed_cells = self.preprocess_features(df)
        preds = self.model.predict(x_clean)
        probas = (
            self.model.predict_proba(x_clean)
            if hasattr(self.model, "predict_proba")
            else None
        )

        gt_labels, gt_binary = self._extract_ground_truth(df)
        evaluation = self._compute_optional_evaluation(gt_binary, preds)

        total_flows = int(len(preds))
        malicious_flows = int((preds == 1).sum())
        benign_flows = int((preds == 0).sum())

        summary = {
            "total_flows": total_flows,
            "benign_flows": benign_flows,
            "malicious_flows": malicious_flows,
            "benign_percentage": round(
                (benign_flows / total_flows * 100.0) if total_flows else 0.0, 4
            ),
            "malicious_percentage": round(
                (malicious_flows / total_flows * 100.0) if total_flows else 0.0, 4
            ),
            "imputed_cells": imputed_cells,
        }

        display_limit = min(total_flows, max_display_rows)
        records: list[dict[str, Any]] = []
        feature_dicts = x_clean.iloc[:display_limit].to_dict(orient="records")

        for idx in range(display_limit):
            pred_cls = int(preds[idx])
            prob_benign = float(probas[idx, 0]) if probas is not None else None
            prob_malicious = float(probas[idx, 1]) if probas is not None else None
            confidence = (
                float(probas[idx, pred_cls]) if probas is not None else None
            )
            records.append(
                {
                    "row_index": idx,
                    "predicted_class": pred_cls,
                    "predicted_label": CLASS_LABELS.get(pred_cls, str(pred_cls)),
                    "probability_benign": prob_benign,
                    "probability_malicious": prob_malicious,
                    "confidence": confidence,
                    "features": {
                        k: float(v) for k, v in feature_dicts[idx].items()
                    },
                    "ground_truth_label": gt_labels[idx],
                    "ground_truth_binary": gt_binary[idx],
                }
            )

        return {
            "validation": validation,
            "summary": summary,
            "evaluation": evaluation,
            "predictions": records,
            "preview_rows": preview_rows,
            "total_uploaded_rows": total_flows,
            "truncated_for_display": total_flows > max_display_rows,
        }

    def predict_single(self, features: dict[str, Any]) -> dict[str, Any]:
        """Predict on a single flow dictionary."""
        self.ensure_loaded()
        validation = self.validate_columns(list(features.keys()))
        if not validation["valid"]:
            raise ValueError(validation["message"])
        df = pd.DataFrame([{f: features[f] for f in self.features}])
        result = self.predict_dataframe(df, max_display_rows=1)
        return {
            "validation": result["validation"],
            "imputed_cells": result["summary"]["imputed_cells"],
            "prediction": result["predictions"][0],
        }


model_service = ModelService()
