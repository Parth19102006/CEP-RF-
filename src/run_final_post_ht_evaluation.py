"""Phase 4: Final Post-KCV / Post-Hyperparameter-Tuning (HT) Three-Way Evaluation.

This script executes:
1. Training of all three feature sets under the finalized post-HT configuration on the complete training set:
   - Baseline (65 features)
   - Top-10 (10 features)
   - Random_12_07 (12 features)
2. One-time final evaluation on the held-out test set (test.parquet, 306,201 samples).
3. Consistent measurement of training time and prediction time (predict only, predict_proba only, and combined).
4. Generation of all requested post-HT artifacts, comparison tables, and pre-vs-post HT comparisons.
5. Preservation of all historical pre-KCV/pre-HT artifacts.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

import run_kfold_cv as cv


PROJECT_ROOT = cv.PROJECT_ROOT
DEFAULT_PHASE3_DIR = cv.DEFAULT_PHASE3_DIR
DEFAULT_PHASE3_METADATA = cv.DEFAULT_PHASE3_METADATA
DEFAULT_BASELINE_IMPORTANCE = cv.DEFAULT_BASELINE_IMPORTANCE
DEFAULT_HT_REPORT_DIR = PROJECT_ROOT / "reports" / "hyperparameter_tuning"
DEFAULT_EVAL_REPORT_DIR = PROJECT_ROOT / "reports" / "final_evaluation"
DEFAULT_BASELINE_REPORT_DIR = PROJECT_ROOT / "reports" / "baseline"
DEFAULT_FEATURE_SEL_REPORT_DIR = PROJECT_ROOT / "reports" / "feature_selection"
DEFAULT_RANDOM_SEL_REPORT_DIR = PROJECT_ROOT / "reports" / "random_feature_selection"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"

RANDOM_STATE = cv.RANDOM_STATE
TARGET_COLUMN = cv.TARGET_COLUMN
ORIGINAL_LABEL_COLUMN = cv.ORIGINAL_LABEL_COLUMN
CLASS_LABELS = [0, 1]
CLASS_NAMES = ["Benign (0)", "DDoS/Attack (1)"]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Final post-HT three-way evaluation on held-out test set."
    )
    parser.add_argument("--phase3-dir", type=Path, default=DEFAULT_PHASE3_DIR)
    parser.add_argument("--phase3-metadata", type=Path, default=DEFAULT_PHASE3_METADATA)
    parser.add_argument("--baseline-importance", type=Path, default=DEFAULT_BASELINE_IMPORTANCE)
    parser.add_argument("--ht-report-dir", type=Path, default=DEFAULT_HT_REPORT_DIR)
    parser.add_argument("--eval-report-dir", type=Path, default=DEFAULT_EVAL_REPORT_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    return parser.parse_args()


def load_random_12_07_features(feature_names: list[str]) -> list[str]:
    """Reproducibly extract the exact 12 features of Random_12_07."""
    rng = np.random.default_rng(RANDOM_STATE)
    all_subset_keys: set[tuple[str, ...]] = set()
    experiments: dict[str, list[str]] = {}

    for size in [5, 8, 10, 12, 15, 20, 30]:
        generated_for_size = 0
        attempts = 0
        while generated_for_size < 10:
            attempts += 1
            selected = rng.choice(feature_names, size=size, replace=False).tolist()
            subset_key = tuple(sorted(selected))
            if subset_key in all_subset_keys:
                continue
            all_subset_keys.add(subset_key)
            generated_for_size += 1
            name = f"Random_{size}_{generated_for_size:02d}"
            experiments[name] = selected

    return experiments["Random_12_07"]


def load_best_params(ht_report_dir: Path) -> dict[str, dict[str, Any]]:
    """Load tuned hyperparameters from hyperparameter tuning artifacts."""
    params_file = ht_report_dir / "tuning_best_params.json"
    if not params_file.exists():
        raise FileNotFoundError(f"Tuning best params file not found: {params_file}")
    return json.loads(params_file.read_text(encoding="utf-8"))


def evaluate_test_set(
    model: RandomForestClassifier,
    x_test: pd.DataFrame,
    y_test: np.ndarray,
) -> dict[str, Any]:
    """Perform one-time test set evaluation.

    Timing convention (consistent across baseline, feature selection, and random search):
      - test_prediction_time_seconds   : model.predict() only (primary/official metric)
      - test_predict_proba_time_seconds: model.predict_proba() only
      - test_inference_time_seconds    : predict() + predict_proba() combined (secondary)
    """
    n_samples = len(y_test)

    # 1. predict() only (official timing metric)
    predict_start = time.perf_counter()
    y_pred = model.predict(x_test)
    test_prediction_time_seconds = time.perf_counter() - predict_start

    # 2. predict_proba() only
    proba_start = time.perf_counter()
    y_proba = model.predict_proba(x_test)[:, 1]
    test_predict_proba_time_seconds = time.perf_counter() - proba_start

    # 3. Combined inference time
    test_inference_time_seconds = test_prediction_time_seconds + test_predict_proba_time_seconds

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    auc = float(roc_auc_score(y_test, y_proba))

    cm = confusion_matrix(y_test, y_pred, labels=CLASS_LABELS)
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    report_dict = classification_report(
        y_test, y_pred, target_names=CLASS_NAMES, output_dict=True, digits=6
    )

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "roc_auc": auc,
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "matrix_2x2": [[tn, fp], [fn, tp]],
        },
        "classification_report": report_dict,
        "test_prediction_time_seconds": float(test_prediction_time_seconds),
        "test_predict_proba_time_seconds": float(test_predict_proba_time_seconds),
        "test_inference_time_seconds": float(test_inference_time_seconds),
        "test_samples": n_samples,
        "test_samples_per_second": float(n_samples / test_prediction_time_seconds) if test_prediction_time_seconds > 0 else 0.0,
        "test_prediction_time_per_sample_us": float(test_prediction_time_seconds / n_samples * 1e6) if n_samples > 0 else 0.0,
    }


def load_pre_ht_results() -> dict[str, dict[str, Any]]:
    """Load historical pre-KCV/pre-HT evaluation results for comparison."""
    pre_ht: dict[str, dict[str, Any]] = {}

    # 1. Baseline Pre-HT
    base_meta_file = DEFAULT_BASELINE_REPORT_DIR / "baseline_metadata.json"
    base_metrics_file = DEFAULT_BASELINE_REPORT_DIR / "metrics.json"
    if base_metrics_file.exists() and base_meta_file.exists():
        base_metrics = json.loads(base_metrics_file.read_text(encoding="utf-8"))
        base_meta = json.loads(base_meta_file.read_text(encoding="utf-8"))
        pre_ht["Baseline"] = {
            "feature_count": base_meta.get("feature_count", 65),
            "accuracy": base_metrics["accuracy"],
            "precision": base_metrics["precision"],
            "recall": base_metrics["recall"],
            "f1_score": base_metrics["f1_score"],
            "roc_auc": base_metrics["roc_auc"],
            "training_time_seconds": base_meta["timings"]["training_time_seconds"],
            "test_prediction_time_seconds": base_meta["timings"]["test_prediction_time_seconds"],
            "tn": base_metrics["confusion_matrix"]["matrix"][0][0],
            "fp": base_metrics["confusion_matrix"]["matrix"][0][1],
            "fn": base_metrics["confusion_matrix"]["matrix"][1][0],
            "tp": base_metrics["confusion_matrix"]["matrix"][1][1],
        }

    # 2. Top-10 Pre-HT
    feat_sel_file = DEFAULT_FEATURE_SEL_REPORT_DIR / "model_comparison.csv"
    if feat_sel_file.exists():
        df_fs = pd.read_csv(feat_sel_file)
        top10_row = df_fs[df_fs["model"] == "Top_10"]
        if not top10_row.empty:
            r = top10_row.iloc[0]
            pre_ht["Top-10"] = {
                "feature_count": int(r["feature_count"]),
                "accuracy": float(r["accuracy"]),
                "precision": float(r["precision"]),
                "recall": float(r["recall"]),
                "f1_score": float(r["f1_score"]),
                "roc_auc": float(r["roc_auc"]),
                "training_time_seconds": float(r["training_time_seconds"]),
                "test_prediction_time_seconds": float(r["test_prediction_time_seconds"]),
                "tn": int(r["true_negatives"]),
                "fp": int(r["false_positives"]),
                "fn": int(r["false_negatives"]),
                "tp": int(r["true_positives"]),
            }

    # 3. Random_12_07 Pre-HT
    rand_sel_file = DEFAULT_RANDOM_SEL_REPORT_DIR / "comparison_with_existing.csv"
    if rand_sel_file.exists():
        df_rand = pd.read_csv(rand_sel_file)
        rand_row = df_rand[df_rand["model"] == "Random_12_07"]
        if not rand_row.empty:
            r = rand_row.iloc[0]
            pre_ht["Random_12_07"] = {
                "feature_count": int(r["feature_count"]),
                "accuracy": float(r["accuracy"]),
                "precision": float(r["precision"]),
                "recall": float(r["recall"]),
                "f1_score": float(r["f1_score"]),
                "roc_auc": float(r["roc_auc"]),
                "training_time_seconds": float(r["training_time_seconds"]),
                "test_prediction_time_seconds": float(r["test_prediction_time_seconds"]),
                "tn": int(r["true_negatives"]),
                "fp": int(r["false_positives"]),
                "fn": int(r["false_negatives"]),
                "tp": int(r["true_positives"]),
            }

    return pre_ht


def main() -> int:
    """Run final post-HT model training and three-way test evaluation."""
    args = parse_args()
    phase3_dir = cv.resolve_project_path(args.phase3_dir)
    phase3_metadata_path = cv.resolve_project_path(args.phase3_metadata)
    importance_path = cv.resolve_project_path(args.baseline_importance)
    ht_report_dir = cv.resolve_project_path(args.ht_report_dir)
    eval_report_dir = cv.resolve_project_path(args.eval_report_dir)
    model_dir = cv.resolve_project_path(args.model_dir)

    eval_report_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    print("=================================================================")
    print("  PHASE 4: FINAL POST-HT THREE-WAY EVALUATION")
    print("=================================================================\n")

    # 1. Load feature sets
    feature_names_65 = cv.load_feature_names(phase3_metadata_path)
    train_df = cv.load_training_frame(phase3_dir)
    cv.validate_training_frame(train_df, feature_names_65)

    top10_features = cv.load_top10_features(importance_path, feature_names_65)
    random1207_features = load_random_12_07_features(feature_names_65)

    best_params_all = load_best_params(ht_report_dir)
    final_hyperparameters = best_params_all.get("Top-10", best_params_all.get("Baseline-65"))

    print(f"Finalized Hyperparameters (used consistently for all 3 feature sets):")
    print(f"{json.dumps(final_hyperparameters, indent=2)}\n")

    feature_sets = [
        ("Baseline", feature_names_65, "rf_final_baseline.joblib"),
        ("Top-10", top10_features, "rf_final_top_10.joblib"),
        ("Random_12_07", random1207_features, "rf_final_random_12_07.joblib"),
    ]

    # 2. Training on full training set
    train_sample_count = len(train_df)
    train_class_counts = train_df[TARGET_COLUMN].value_counts().to_dict()
    y_train_full = train_df[TARGET_COLUMN].astype(int).to_numpy()

    print(f"Training Set: {train_sample_count:,} samples "
          f"({train_class_counts.get(1, 0):,} Attack, {train_class_counts.get(0, 0):,} Benign)")

    trained_models: dict[str, RandomForestClassifier] = {}
    training_times: dict[str, float] = {}

    for name, features, model_fname in feature_sets:
        print(f"\nTraining post-HT model for '{name}' ({len(features)} features)...")
        rf = RandomForestClassifier(
            **final_hyperparameters,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        t0 = time.perf_counter()
        rf.fit(train_df[features], y_train_full)
        t_fit = time.perf_counter() - t0
        training_times[name] = t_fit
        print(f"-> Fitted in {t_fit:.3f}s")

        model_path = model_dir / model_fname
        joblib.dump(rf, model_path)
        print(f"-> Saved model to: {cv.project_relative(model_path)}")
        trained_models[name] = rf

    # 3. Final one-time evaluation on held-out test set
    test_path = phase3_dir / "test.parquet"
    if not test_path.exists():
        raise FileNotFoundError(f"Missing test dataset: {test_path}")
    test_df = pd.read_parquet(test_path)
    test_sample_count = len(test_df)
    test_class_counts = test_df[TARGET_COLUMN].value_counts().to_dict()
    y_test_full = test_df[TARGET_COLUMN].astype(int).to_numpy()

    print(f"\nHeld-out Test Set: {test_sample_count:,} samples "
          f"({test_class_counts.get(1, 0):,} Attack, {test_class_counts.get(0, 0):,} Benign)")

    eval_results_by_set: dict[str, dict[str, Any]] = {}
    comparison_table_rows: list[dict[str, Any]] = []
    cm_rows: list[dict[str, Any]] = []

    for name, features, _ in feature_sets:
        print(f"\nEvaluating '{name}' on held-out test set...")
        rf = trained_models[name]
        metrics = evaluate_test_set(rf, test_df[features], y_test_full)
        eval_results_by_set[name] = metrics

        print(f"-> Accuracy:        {metrics['accuracy']:.6f}")
        print(f"-> Precision:       {metrics['precision']:.6f}")
        print(f"-> Recall:          {metrics['recall']:.6f}")
        print(f"-> F1-Score:        {metrics['f1_score']:.6f}")
        print(f"-> ROC-AUC:         {metrics['roc_auc']:.6f}")
        print(f"-> Prediction Time: {metrics['test_prediction_time_seconds']:.4f}s")
        cm = metrics["confusion_matrix"]
        print(f"-> Confusion Matrix: TN={cm['tn']:,}, FP={cm['fp']:,}, FN={cm['fn']:,}, TP={cm['tp']:,}")

        # Comparison row
        comparison_table_rows.append({
            "feature_set": name,
            "features": len(features),
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1_score"],
            "roc_auc": metrics["roc_auc"],
            "prediction_time_seconds": metrics["test_prediction_time_seconds"],
            "predict_proba_time_seconds": metrics["test_predict_proba_time_seconds"],
            "combined_inference_time_seconds": metrics["test_inference_time_seconds"],
            "training_time_seconds": training_times[name],
            "throughput_samples_per_sec": metrics["test_samples_per_second"],
            "prediction_time_per_sample_us": metrics["test_prediction_time_per_sample_us"],
            "true_negatives": cm["tn"],
            "false_positives": cm["fp"],
            "false_negatives": cm["fn"],
            "true_positives": cm["tp"],
            "random_seed": RANDOM_STATE,
        })

        cm_rows.append({
            "feature_set": name,
            "features": len(features),
            "true_negatives": cm["tn"],
            "false_positives": cm["fp"],
            "false_negatives": cm["fn"],
            "true_positives": cm["tp"],
            "total_test_samples": test_sample_count,
        })

    # 4. Generate Individual Artifacts
    for name, features, model_fname in feature_sets:
        safe_key = name.lower().replace("-", "_")
        single_payload = {
            "title": f"Final Post-HT Evaluation: {name}",
            "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "dataset": "CIC-DDoS2019",
            "feature_set_name": name,
            "feature_count": len(features),
            "features": features,
            "random_seed": RANDOM_STATE,
            "hyperparameters": final_hyperparameters,
            "train_sample_count": train_sample_count,
            "train_class_counts": {
                "0_Benign": int(train_class_counts.get(0, 0)),
                "1_Attack": int(train_class_counts.get(1, 0)),
            },
            "test_sample_count": test_sample_count,
            "test_class_counts": {
                "0_Benign": int(test_class_counts.get(0, 0)),
                "1_Attack": int(test_class_counts.get(1, 0)),
            },
            "training_time_seconds": training_times[name],
            "model_path": cv.project_relative(model_dir / model_fname),
            "evaluation_metrics": eval_results_by_set[name],
        }

        artifact_path = eval_report_dir / f"final_post_ht_{safe_key}_results.json"
        artifact_path.write_text(json.dumps(single_payload, indent=2), encoding="utf-8")
        print(f"Saved artifact: {cv.project_relative(artifact_path)}")

    # 5. Save Comparison CSV and JSON
    comparison_df = pd.DataFrame(comparison_table_rows)
    comp_csv_path = eval_report_dir / "final_post_ht_comparison.csv"
    comparison_df.to_csv(comp_csv_path, index=False)
    print(f"Saved comparison CSV: {cv.project_relative(comp_csv_path)}")

    comp_json_payload = {
        "title": "Final Post-KCV / Post-HT Three-Way Comparison",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": "CIC-DDoS2019",
        "random_seed": RANDOM_STATE,
        "final_hyperparameters": final_hyperparameters,
        "train_samples": train_sample_count,
        "test_samples": test_sample_count,
        "comparison_table": comparison_table_rows,
    }
    comp_json_path = eval_report_dir / "final_post_ht_comparison.json"
    comp_json_path.write_text(json.dumps(comp_json_payload, indent=2), encoding="utf-8")
    print(f"Saved comparison JSON: {cv.project_relative(comp_json_path)}")

    # 6. Save Confusion Matrices CSV
    cm_df = pd.DataFrame(cm_rows)
    cm_csv_path = eval_report_dir / "final_post_ht_confusion_matrices.csv"
    cm_df.to_csv(cm_csv_path, index=False)
    print(f"Saved confusion matrices CSV: {cv.project_relative(cm_csv_path)}")

    # 7. Pre- vs Post-KCV/HT Comparison
    pre_ht_data = load_pre_ht_results()
    pre_post_rows: list[dict[str, Any]] = []

    for name, features, _ in feature_sets:
        post = eval_results_by_set[name]
        pre = pre_ht_data.get(name)

        row: dict[str, Any] = {
            "feature_set": name,
            "features": len(features),
            "post_ht_accuracy": post["accuracy"],
            "post_ht_precision": post["precision"],
            "post_ht_recall": post["recall"],
            "post_ht_f1": post["f1_score"],
            "post_ht_roc_auc": post["roc_auc"],
            "post_ht_prediction_time_s": post["test_prediction_time_seconds"],
            "post_ht_training_time_s": training_times[name],
        }

        if pre:
            row["pre_ht_accuracy"] = pre["accuracy"]
            row["pre_ht_precision"] = pre["precision"]
            row["pre_ht_recall"] = pre["recall"]
            row["pre_ht_f1"] = pre["f1_score"]
            row["pre_ht_roc_auc"] = pre["roc_auc"]
            row["pre_ht_prediction_time_s"] = pre["test_prediction_time_seconds"]
            row["pre_ht_training_time_s"] = pre["training_time_seconds"]
            row["delta_f1"] = post["f1_score"] - pre["f1_score"]
            row["delta_accuracy"] = post["accuracy"] - pre["accuracy"]
            row["delta_prediction_time_s"] = post["test_prediction_time_seconds"] - pre["test_prediction_time_seconds"]
        else:
            row["pre_ht_accuracy"] = None
            row["pre_ht_precision"] = None
            row["pre_ht_recall"] = None
            row["pre_ht_f1"] = None
            row["pre_ht_roc_auc"] = None
            row["pre_ht_prediction_time_s"] = None
            row["pre_ht_training_time_s"] = None
            row["delta_f1"] = None
            row["delta_accuracy"] = None
            row["delta_prediction_time_s"] = None

        pre_post_rows.append(row)

    pre_post_df = pd.DataFrame(pre_post_rows)
    pre_post_csv_path = eval_report_dir / "final_post_ht_pre_vs_post_comparison.csv"
    pre_post_df.to_csv(pre_post_csv_path, index=False)
    print(f"Saved Pre- vs Post-HT comparison CSV: {cv.project_relative(pre_post_csv_path)}")

    # 8. Generate Final Evaluation Markdown Report
    report_md_path = eval_report_dir / "final_post_ht_evaluation_report.md"
    report_lines = [
        "# Phase 4: Final Post-KCV / Post-HT Evaluation Report",
        "",
        "## 1. Executive Summary & Evaluation Protocol",
        "",
        "This report documents the finalized post-Stratified 5-Fold Cross-Validation (KCV) and post-Hyperparameter-Tuning (HT) evaluation for all three feature sets:",
        "1. **Baseline** (65 features) — The complete Phase 3 feature pool.",
        "2. **Top-10** (10 features) — Selected via Random Forest Gini feature importance ranking.",
        "3. **Random_12_07** (12 features) — Discovered during random feature subset exploration (#1 rank across 70 trials).",
        "",
        "### Protocol Safeguards & Integrity",
        "- **Training-Only Optimization:** Feature selection, KCV, and HT operated strictly on the training partition (`train.parquet`, 125,170 samples).",
        "- **Zero Test Leakage:** The held-out test partition (`test.parquet`, 306,201 samples) remained completely untouched until all hyperparameters and feature definitions were frozen.",
        "- **Consistent Model Configuration:** All three models were fitted using the identical finalized Random Forest hyperparameters obtained from hyperparameter tuning.",
        "- **Consistent Measurement:** Prediction time is measured strictly on `model.predict(X_test)` excluding I/O and preprocessing.",
        "",
        "---",
        "",
        "## 2. Frozen Hyperparameter Configuration",
        "",
        "All three models share the exact finalized Random Forest configuration:",
        "```json",
        json.dumps(final_hyperparameters, indent=2),
        "```",
        "- **Random Seed:** `42`",
        "- **Parallel Jobs (`n_jobs`):** `-1`",
        "",
        "---",
        "",
        "## 3. Evaluated Feature Lists",
        "",
        "### A. Top-10 Features (10)",
    ]

    for idx, f in enumerate(top10_features, 1):
        report_lines.append(f"{idx}. `{f}`")

    report_lines.extend([
        "",
        "### B. Random_12_07 Features (12)",
    ])

    for idx, f in enumerate(random1207_features, 1):
        report_lines.append(f"{idx}. `{f}`")

    report_lines.extend([
        "",
        "### C. Baseline Features (65)",
    ])

    for idx, f in enumerate(feature_names_65, 1):
        report_lines.append(f"{idx}. `{f}`")

    report_lines.extend([
        "",
        "---",
        "",
        "## 4. Final Three-Way Comparison Table",
        "",
        "| Feature Set | Features | Accuracy | Precision | Recall | F1 | ROC-AUC | Prediction Time (s) | Training Time (s) | Throughput (samples/s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    for r in comparison_table_rows:
        report_lines.append(
            f"| **{r['feature_set']}** | {r['features']} | **{r['accuracy']:.6f}** | **{r['precision']:.6f}** | **{r['recall']:.6f}** | **{r['f1']:.6f}** | **{r['roc_auc']:.6f}** | **{r['prediction_time_seconds']:.4f}s** | {r['training_time_seconds']:.2f}s | {r['throughput_samples_per_sec']:,.0f} |"
        )

    report_lines.extend([
        "",
        "### Confusion Matrices",
        "",
        "| Feature Set | Features | True Negatives (TN) | False Positives (FP) | False Negatives (FN) | True Positives (TP) | Total Test Samples |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    for r in cm_rows:
        report_lines.append(
            f"| **{r['feature_set']}** | {r['features']} | {r['true_negatives']:,} | {r['false_positives']:,} | {r['false_negatives']:,} | {r['true_positives']:,} | {r['total_test_samples']:,} |"
        )

    report_lines.extend([
        "",
        "---",
        "",
        "## 5. Pre- vs Post-KCV/HT Comparison",
        "",
        "| Feature Set | Stage | Features | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Prediction Time (s) | Training Time (s) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])

    for r in pre_post_rows:
        name = r["feature_set"]
        if r["pre_ht_f1"] is not None:
            report_lines.append(
                f"| **{name}** | Pre-HT (Default 100 Trees) | {r['features']} | {r['pre_ht_accuracy']:.6f} | {r['pre_ht_precision']:.6f} | {r['pre_ht_recall']:.6f} | {r['pre_ht_f1']:.6f} | {r['pre_ht_roc_auc']:.6f} | {r['pre_ht_prediction_time_s']:.4f}s | {r['pre_ht_training_time_s']:.2f}s |"
            )
            report_lines.append(
                f"| **{name}** | Post-HT (Tuned 300 Trees) | {r['features']} | {r['post_ht_accuracy']:.6f} | {r['post_ht_precision']:.6f} | {r['post_ht_recall']:.6f} | {r['post_ht_f1']:.6f} | {r['post_ht_roc_auc']:.6f} | {r['post_ht_prediction_time_s']:.4f}s | {r['post_ht_training_time_s']:.2f}s |"
            )
            report_lines.append(
                f"| *Delta ({name})* | *Post - Pre* | - | *{r['delta_accuracy']:+.6f}* | *{r['post_ht_precision'] - r['pre_ht_precision']:+.6f}* | *{r['post_ht_recall'] - r['pre_ht_recall']:+.6f}* | *{r['delta_f1']:+.6f}* | *{r['post_ht_roc_auc'] - r['pre_ht_roc_auc']:+.6f}* | *{r['delta_prediction_time_s']:+.4f}s* | *{r['post_ht_training_time_s'] - r['pre_ht_training_time_s']:+.2f}s* |"
            )

    report_lines.extend([
        "",
        "---",
        "",
        "## 6. Artifact Index",
        "",
        "- Baseline Results: `reports/final_evaluation/final_post_ht_baseline_results.json`",
        "- Top-10 Results: `reports/final_evaluation/final_post_ht_top10_results.json`",
        "- Random_12_07 Results: `reports/final_evaluation/final_post_ht_random_12_07_results.json`",
        "- Three-Way Comparison CSV: `reports/final_evaluation/final_post_ht_comparison.csv`",
        "- Three-Way Comparison JSON: `reports/final_evaluation/final_post_ht_comparison.json`",
        "- Confusion Matrices CSV: `reports/final_evaluation/final_post_ht_confusion_matrices.csv`",
        "- Pre- vs Post-HT Comparison CSV: `reports/final_evaluation/final_post_ht_pre_vs_post_comparison.csv`",
        "- Evaluation Report: `reports/final_evaluation/final_post_ht_evaluation_report.md`",
    ])

    report_md_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Saved final evaluation report: {cv.project_relative(report_md_path)}")

    print("\nFinal post-HT evaluation completed successfully!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
