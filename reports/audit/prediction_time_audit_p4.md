# Prediction-Time Audit (P4 Branch — HT + KF)

**Date:** September 12, 2026  
**Scope:** Read-only inspection of timing code and artifacts. No code was modified.

---

## Objective

Verify whether the prediction/inference time reported by the final HT + KF experiment is calculated correctly and is directly comparable with the earlier baseline and 10/12-feature experiments.

---

## Executive Summary

The HT+KF final "Inference Time" is **not directly comparable** to baseline / 10-feature / 12-feature "Prediction Time" because it measures a **different operation on a heavier model**. Fix the timer split and field naming before drawing conclusions about latency regression. After that, expect post-HT `predict()`-only time to remain **higher than pre-HT** (~2–3×) due to **300 trees**, which is legitimate.

**Bottom line:** The ~5× headline increase (0.25 s → 1.25 s for Top-10) is roughly:
- **~2×** from timing `predict_proba()` in the final metric
- **~2.5×** from heavier tuned model (300 trees, etc.)

---

## 1. Prediction Timing Code Location

| Stage | File | Function | Lines |
|---|---|---|---|
| **Baseline** | `src/train_rf_baseline.py` | `run_baseline()` | 289–302 |
| **10-feature (pre-HT)** | `src/feature_selection_rf.py` | `train_and_evaluate_subset()` | 286–296 |
| **12-feature (pre-HT)** | `src/random_feature_rf.py` | `train_and_evaluate()` | 253–263 |
| **HT + KF final eval** | `src/train_and_evaluate_final.py` | `evaluate_test_set()` | 104–144 |
| **K-Fold CV** | `src/run_kfold_cv.py` | `run_cv_for_subset()` | 254–262 — **no timing** |
| **Hyperparameter tuning** | `src/run_hyperparameter_tuning.py` | `run_search()` | 200–222 — **no inference timing exported** |

### Recorded Artifacts

| Experiment | Output Field | Artifact |
|---|---|---|
| Baseline | `test_prediction_time_seconds` | `reports/baseline/baseline_metadata.json` |
| Top-10 pre-HT | `test_prediction_time_seconds` | `reports/feature_selection/model_comparison.json` |
| Random_12_07 pre-HT | `test_prediction_time_seconds` | `reports/random_feature_selection/comparison_with_existing.json` |
| HT + KF final | `test_inference_time_seconds` → `inference_time_seconds` | `reports/final_evaluation/final_evaluation_results.json`, `final_test_metrics.csv`, `final_evaluation_report.md` |

---

## 2. Timer Start / Stop

### Baseline, 10-feature, 12-feature (pre-HT) — `predict()` only

```python
predict_start = time.perf_counter()
y_pred = model.predict(x_test)
test_prediction_time_seconds = time.perf_counter() - predict_start
```

`predict_proba()` is timed **separately** (when present).

**Location:** `src/train_rf_baseline.py`, lines 293–295

### HT + KF final eval — `predict()` AND `predict_proba()` in one block

```python
start_time = time.perf_counter()
y_pred = model.predict(x_test)
y_proba = model.predict_proba(x_test)[:, 1]
inference_time = time.perf_counter() - start_time
```

**Location:** `src/train_and_evaluate_final.py`, lines 110–113

Metric computation (`accuracy_score`, `roc_auc_score`, etc.) runs **after** the timer in all scripts.

---

## 3. What Is Included / Excluded

### Included in final HT+KF "Inference Time"

| Operation | Included? |
|---|---|
| `model.predict(X_test)` | Yes |
| `model.predict_proba(X_test)` | **Yes** |
| Feature column subsetting (`test_df[features]`) | No (outside function) |
| Training | No |
| HT / K-Fold | No |
| Model save/load | No (in-memory model) |
| Metric / report generation | No |

### Included in earlier "Prediction Time"

| Operation | Included? |
|---|---|
| `model.predict(X_test)` | Yes |
| `model.predict_proba(X_test)` | **No** (separate field) |
| Feature column subsetting | No |
| Training | No |
| HT / K-Fold | No |
| Model save/load | No |
| Metric / report generation | No |

---

## 4. Cross-Experiment Comparison

| Experiment | Reported Time (s) | Field Name | Timed Operation | Model Config | Test Samples |
|---|---:|---|---|---|---:|
| Baseline (65 feat) | **0.458** | `test_prediction_time_seconds` | `predict()` only | 100 trees, `max_depth=None`, `bootstrap=True` | 306,201 |
| Top-10 pre-HT | **0.250** | `test_prediction_time_seconds` | `predict()` only | 100 trees, default RF | 306,201 |
| Random_12_07 pre-HT | **0.322** | `test_prediction_time_seconds` | `predict()` only | 100 trees, default RF | 306,201 |
| Top-10 post-HT+KF | **1.255** | `inference_time_seconds` | `predict()` + `predict_proba()` | **300 trees**, `max_depth=40`, `bootstrap=False` | 306,201 |
| Random_12_07 post-HT+KF | **1.185** | `inference_time_seconds` | `predict()` + `predict_proba()` | **300 trees**, `max_depth=40`, `bootstrap=False` | 306,201 |

### Test Set Consistency

All experiments use `data/processed/phase3/test.parquet` with **306,201** samples (confirmed in `baseline_metadata.json` and `final_evaluation_results.json`).

### Measurement Pattern

- Single `perf_counter()` call per model
- No warmup run
- No averaging across multiple runs
- No per-fold inference timing on the test set

---

## 5. Timing by Stage

| Stage | Training Time Measured? | CV Time Measured? | HT Time Measured? | Test Prediction Time Measured? |
|---|---|---|---|---|
| Baseline | Yes | N/A | N/A | Yes (`predict` only) |
| Feature selection (Top-10) | Yes | N/A | N/A | Yes (`predict` only) |
| Random feature (Random_12_07) | Yes | N/A | N/A | Yes (`predict` only) |
| K-Fold CV | No | No | N/A | No (test set never loaded) |
| Hyperparameter tuning | No (internal sklearn only) | Internal to search | No wall-clock export | No (test set never loaded) |
| Final HT+KF eval | Yes | N/A | N/A | Yes (`predict` + `predict_proba`) |

---

## 6. Is HT + KF Prediction Timing Valid?

**Partially.**

The timer is clean in the sense that it does **not** include training, HT, K-Fold, I/O, or metric computation. However, it is **not** a pure `predict()` measurement, and it uses a **different field name** (`inference_time_seconds` vs `test_prediction_time_seconds`).

The reported **1.255 s / 1.185 s values are valid** as "predict + proba on full test set once," but **not valid as direct replacements** for the earlier **0.250 s / 0.322 s** predict-only numbers.

---

## 7. Are Earlier and Final Timings Directly Comparable?

**No — not as currently reported.**

Two independent differences:

### A. Methodology Issue

Final eval bundles `predict()` + `predict_proba()`; earlier experiments report `predict()` only.

For Top-10 pre-HT, predict + proba ≈ 0.250 + 0.245 = **0.495 s** at 100 trees — roughly **2×** the reported predict-only value.

### B. Model Complexity Change (Legitimate)

HT selected:
- `n_estimators`: 100 → **300**
- `max_depth`: None → **40**
- `bootstrap`: True → **False**

More trees directly increases inference cost.

### Normalized Estimate

Rough normalization for Top-10 (predict-only at 300 trees, using pre-HT predict/proba ratio):

- Pre-HT predict share: 0.250 / (0.250 + 0.245) ≈ **50%**
- Estimated post-HT predict-only: 1.255 × 0.50 ≈ **0.63 s** (~2.5× pre-HT 0.250 s, consistent with 3× trees)

---

## 8. Reason for Observed Increase

| Factor | Type | Impact |
|---|---|---|
| `predict_proba()` included in final timer | **Methodology issue (B)** | ~2× inflation vs pre-HT headline numbers |
| `n_estimators`: 100 → 300 | **Legitimate (A)** | ~3× tree evaluations |
| `bootstrap`: True → False | **Legitimate (A)** | All trees use full sample set |
| Same test size (306,201) | Neutral | Comparable sample count |
| Single-shot timing, no warmup | Minor | Small run-to-run noise possible |

**Verdict:** The increase is **both** a timing methodology issue **and** a real consequence of tuned hyperparameters. It should not be attributed entirely to model complexity without fixing the measurement first.

---

## 9. Bugs / Methodological Issues Found

### Primary Issue

`evaluate_test_set()` in `src/train_and_evaluate_final.py` (lines 110–113) times `predict()` + `predict_proba()` together but reports it as "Inference Time" alongside earlier `test_prediction_time_seconds` values that measured `predict()` only.

### Naming Inconsistency

`test_prediction_time_seconds` (Phases 3–4 baseline/FS) vs `test_inference_time_seconds` / `inference_time_seconds` (final eval) — easy to compare unlike quantities.

### Minor Inconsistency

Within random-feature code: `run_random_feature_selection.py` times only `predict()` and runs `predict_proba()` untimed; `random_feature_rf.py` times both separately. Random_12_07 artifacts use the latter.

### Confirmed OK (Not Bugs)

- K-Fold and HT do not pollute test inference timing
- Metric calculation is outside the timer
- Feature subsetting and model init are outside the timer
- Same test set and sample count across experiments
- Not timing fold averages against single-run totals
- Not comparing total time against per-sample time incorrectly

---

## 10. Trace: Final Reported Value → Code

```
reports/final_evaluation/final_evaluation_results.json
  └─ final_untouched_test_evaluation.Top-10.test_inference_time_seconds = 1.255214...
       ↑ written by train_and_evaluate_final.py main() line 361
       ↑ from evaluate_test_set() line 142
       ↑ timer lines 110–113 (predict + predict_proba)
```

Same path for `final_test_metrics.csv` column `inference_time_seconds` (line 313).

---

## 11. Recommended Correction (Pending Approval)

**In `src/train_and_evaluate_final.py`, function `evaluate_test_set()` (lines 104–144):**

1. Split timing to match baseline/FS pattern:

```python
predict_start = time.perf_counter()
y_pred = model.predict(x_test)
test_prediction_time_seconds = time.perf_counter() - predict_start

proba_start = time.perf_counter()
y_proba = model.predict_proba(x_test)[:, 1]
test_predict_proba_time_seconds = time.perf_counter() - proba_start
```

2. Store both fields in JSON/CSV; use **`test_prediction_time_seconds`** for apples-to-apples comparison with pre-HT experiments.

3. Optionally add **`test_predict_proba_time_seconds`** and/or **`test_inference_time_seconds`** (= sum) with explicit labels in the report.

4. Update `final_evaluation_report.md` / `p4_final_report.md` tables to distinguish **Prediction Time (`predict`)** vs **Inference Time (`predict` + `predict_proba`)**.

5. When comparing pre- vs post-HT, also note the **model config change** (100 → 300 trees); a fair comparison requires either the same hyperparameters or separate reporting of both.

---

## 12. Audit Checklist Summary

| Check | Result |
|---|---|
| Locate timing code | Done — see Section 1 |
| Timer start/stop scope | Final eval includes `predict_proba`; earlier does not |
| Compare baseline vs 10 vs 12 vs post-HT | Not directly comparable — see Section 4 |
| Same test set / sample count | Yes — 306,201 samples |
| Single vs averaged timing | Single shot, no averaging |
| HT increase: legitimate vs bug | Both — methodology + model complexity |
| Common timing mistakes | Primary: predict+proba bundled; naming mismatch |
| Trace artifact to code | Done — see Section 10 |

---

*Generated from read-only repository audit. No experiments were rerun.*
