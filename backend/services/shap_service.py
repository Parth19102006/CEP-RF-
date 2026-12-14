"""Genuine SHAP TreeExplainer service for global and local Random Forest explanations."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
import shap

from backend.config import CLASS_LABELS, MAX_SHAP_GLOBAL_SAMPLES, TEST_PARQUET_PATH
from backend.services.model_service import model_service

logger = logging.getLogger("cep.shap_service")


class ShapService:
    """Computes global and local SHAP explanations using TreeExplainer."""

    def __init__(self) -> None:
        self.explainer: shap.TreeExplainer | None = None
        self._global_cache: dict[str, Any] | None = None
        self._local_cache: dict[tuple[float, ...], dict[str, Any]] = {}

    def load(self) -> None:
        model_service.ensure_loaded()
        self.explainer = shap.TreeExplainer(model_service.model)
        logger.info("Initialized SHAP TreeExplainer for Top-10 Random Forest.")

    def ensure_loaded(self) -> None:
        if self.explainer is None:
            self.load()

    def _extract_class1_shap(self, shap_values: Any) -> np.ndarray:
        """Normalize SHAP output across versions to (n_samples, n_features) for class 1."""
        if isinstance(shap_values, list):
            return np.asarray(shap_values[1], dtype=np.float64)
        arr = np.asarray(shap_values, dtype=np.float64)
        if arr.ndim == 3:
            return arr[:, :, 1]
        return arr

    def _base_value_class1(self) -> float:
        self.ensure_loaded()
        ev = self.explainer.expected_value
        if isinstance(ev, (list, tuple, np.ndarray)):
            return float(ev[1])
        return float(ev)

    def get_global_explanations(self, sample_size: int = 200) -> dict[str, Any]:
        """Compute global SHAP feature importance and summary points on a stratified sample."""
        self.ensure_loaded()
        sample_size = max(20, min(sample_size, MAX_SHAP_GLOBAL_SAMPLES))
        if self._global_cache is not None and self._global_cache.get("sample_size") == sample_size:
            return self._global_cache

        if not TEST_PARQUET_PATH.exists():
            raise FileNotFoundError(
                f"Test dataset not found for global SHAP sampling: {TEST_PARQUET_PATH}"
            )

        cols = model_service.features + ["Label_binary"]
        df = pd.read_parquet(TEST_PARQUET_PATH, columns=cols)

        # Stratified sample with fixed seed for reproducibility
        benign_df = df[df["Label_binary"] == 0]
        attack_df = df[df["Label_binary"] == 1]
        n_benign = min(len(benign_df), sample_size // 2)
        n_attack = min(len(attack_df), sample_size - n_benign)
        sampled = pd.concat(
            [
                benign_df.sample(n=n_benign, random_state=42),
                attack_df.sample(n=n_attack, random_state=42),
            ],
            ignore_index=True,
        )

        x_clean, _ = model_service.preprocess_features(sampled)
        raw_sv = self.explainer.shap_values(x_clean, check_additivity=False)
        sv = self._extract_class1_shap(raw_sv)
        base_val = self._base_value_class1()

        features = model_service.features
        importance_rows: list[dict[str, Any]] = []
        summary_plot: list[dict[str, Any]] = []

        for idx, feat in enumerate(features):
            col_sv = sv[:, idx]
            col_vals = x_clean[feat].to_numpy(dtype=np.float64)
            mean_abs = float(np.mean(np.abs(col_sv)))
            mean_signed = float(np.mean(col_sv))
            pos_vals = col_sv[col_sv > 0]
            neg_vals = col_sv[col_sv < 0]

            importance_rows.append(
                {
                    "feature": feat,
                    "mean_abs_shap": mean_abs,
                    "mean_shap": mean_signed,
                    "mean_positive_shap": float(np.mean(pos_vals)) if len(pos_vals) else 0.0,
                    "mean_negative_shap": float(np.mean(neg_vals)) if len(neg_vals) else 0.0,
                }
            )

            vmin = float(np.min(col_vals))
            vmax = float(np.max(col_vals))
            denom = (vmax - vmin) if vmax > vmin else 1.0
            points = [
                {
                    "feature_value": float(col_vals[r]),
                    "normalized_value": round(float((col_vals[r] - vmin) / denom), 4),
                    "shap_value": round(float(col_sv[r]), 6),
                }
                for r in range(len(col_vals))
            ]
            summary_plot.append(
                {
                    "feature": feat,
                    "mean_abs_shap": mean_abs,
                    "points": points,
                }
            )

        importance_rows.sort(key=lambda r: r["mean_abs_shap"], reverse=True)
        for rank, row in enumerate(importance_rows, start=1):
            row["rank"] = rank

        rank_order = {r["feature"]: r["rank"] for r in importance_rows}
        summary_plot.sort(key=lambda r: rank_order[r["feature"]])

        result = {
            "explainer_type": "TreeExplainer (RandomForestClassifier)",
            "target_explained": "Malicious (DDoS) probability (Class 1)",
            "sample_size": len(x_clean),
            "sample_composition": {"benign": n_benign, "malicious": n_attack},
            "base_value": base_val,
            "feature_importance": importance_rows,
            "summary_plot": summary_plot,
        }
        self._global_cache = result
        return result

    def explain_local(self, features: dict[str, Any]) -> dict[str, Any]:
        """Compute exact local SHAP explanation for a single flow."""
        self.ensure_loaded()
        validation = model_service.validate_columns(list(features.keys()))
        if not validation["valid"]:
            raise ValueError(validation["message"])

        df = pd.DataFrame([{f: features[f] for f in model_service.features}])
        x_clean, _ = model_service.preprocess_features(df)

        cache_key = tuple(round(float(x_clean.iloc[0][f]), 8) for f in model_service.features)
        if cache_key in self._local_cache:
            return self._local_cache[cache_key]

        pred_cls = int(model_service.model.predict(x_clean)[0])
        probas = model_service.model.predict_proba(x_clean)[0]
        prob_benign = float(probas[0])
        prob_malicious = float(probas[1])

        raw_sv = self.explainer.shap_values(x_clean, check_additivity=False)
        sv = self._extract_class1_shap(raw_sv)[0]
        base_val = self._base_value_class1()
        output_val = float(base_val + np.sum(sv))

        contributions: list[dict[str, Any]] = []
        for idx, feat in enumerate(model_service.features):
            s_val = float(sv[idx])
            f_val = float(x_clean.iloc[0][feat])
            if s_val > 1e-6:
                direction = "toward_malicious"
            elif s_val < -1e-6:
                direction = "toward_benign"
            else:
                direction = "neutral"
            contributions.append(
                {
                    "feature": feat,
                    "value": f_val,
                    "shap_value": s_val,
                    "abs_shap_value": abs(s_val),
                    "direction": direction,
                }
            )

        contributions.sort(key=lambda c: c["abs_shap_value"], reverse=True)

        # Natural-language narrative grounded strictly in actual SHAP values
        predicted_label = CLASS_LABELS.get(pred_cls, str(pred_cls))
        narrative: list[str] = [
            f"The model predicts {predicted_label} with {max(prob_benign, prob_malicious) * 100:.2f}% confidence (Malicious probability: {prob_malicious * 100:.2f}%, baseline prior: {base_val * 100:.2f}%)."
        ]
        for item in contributions[:4]:
            if item["abs_shap_value"] < 1e-4:
                continue
            strength = (
                "strongly"
                if item["abs_shap_value"] >= 0.08
                else "moderately"
                if item["abs_shap_value"] >= 0.02
                else "slightly"
            )
            target_dir = (
                "Malicious (DDoS)"
                if item["direction"] == "toward_malicious"
                else "Benign"
            )
            sign = "+" if item["shap_value"] >= 0 else ""
            narrative.append(
                f"{item['feature']} (= {item['value']:g}) contributed {strength} ({sign}{item['shap_value']:.4f}) toward {target_dir}."
            )

        result = {
            "predicted_class": pred_cls,
            "predicted_label": predicted_label,
            "probability_benign": prob_benign,
            "probability_malicious": prob_malicious,
            "base_value": base_val,
            "output_value": output_val,
            "contributions": contributions,
            "narrative": narrative,
        }

        if len(self._local_cache) > 500:
            self._local_cache.clear()
        self._local_cache[cache_key] = result
        return result


shap_service = ShapService()
