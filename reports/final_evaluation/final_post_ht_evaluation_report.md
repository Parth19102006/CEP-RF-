# Phase 4: Final Post-KCV / Post-HT Evaluation Report

## 1. Executive Summary & Evaluation Protocol

This report documents the finalized post-Stratified 5-Fold Cross-Validation (KCV) and post-Hyperparameter-Tuning (HT) evaluation for all three feature sets:
1. **Baseline** (65 features) — The complete Phase 3 feature pool.
2. **Top-10** (10 features) — Selected via Random Forest Gini feature importance ranking.
3. **Random_12_07** (12 features) — Discovered during random feature subset exploration (#1 rank across 70 trials).

### Protocol Safeguards & Integrity
- **Training-Only Optimization:** Feature selection, KCV, and HT operated strictly on the training partition (`train.parquet`, 125,170 samples).
- **Zero Test Leakage:** The held-out test partition (`test.parquet`, 306,201 samples) remained completely untouched until all hyperparameters and feature definitions were frozen.
- **Consistent Model Configuration:** All three models were fitted using the identical finalized Random Forest hyperparameters obtained from hyperparameter tuning.
- **Consistent Measurement:** Prediction time is measured strictly on `model.predict(X_test)` excluding I/O and preprocessing.

---

## 2. Frozen Hyperparameter Configuration

All three models share the exact finalized Random Forest configuration:
```json
{
  "n_estimators": 300,
  "min_samples_split": 2,
  "min_samples_leaf": 1,
  "max_features": "sqrt",
  "max_depth": 40,
  "criterion": "gini",
  "bootstrap": false
}
```
- **Random Seed:** `42`
- **Parallel Jobs (`n_jobs`):** `-1`

---

## 3. Evaluated Feature Lists

### A. Top-10 Features (10)
1. `URG Flag Count`
2. `Bwd Packets/s`
3. `Packet Length Min`
4. `Bwd Packet Length Max`
5. `Bwd Packet Length Mean`
6. `Avg Bwd Segment Size`
7. `Bwd Packets Length Total`
8. `Init Bwd Win Bytes`
9. `Fwd Packet Length Min`
10. `Subflow Bwd Bytes`

### B. Random_12_07 Features (12)
1. `Total Fwd Packets`
2. `Idle Max`
3. `Init Fwd Win Bytes`
4. `Fwd IAT Std`
5. `Active Mean`
6. `Flow IAT Mean`
7. `Protocol`
8. `Fwd IAT Max`
9. `Bwd Packets/s`
10. `Fwd Packet Length Max`
11. `Bwd Header Length`
12. `Fwd Header Length`

### C. Baseline Features (65)
1. `Protocol`
2. `Flow Duration`
3. `Total Fwd Packets`
4. `Total Backward Packets`
5. `Fwd Packets Length Total`
6. `Bwd Packets Length Total`
7. `Fwd Packet Length Max`
8. `Fwd Packet Length Min`
9. `Fwd Packet Length Mean`
10. `Fwd Packet Length Std`
11. `Bwd Packet Length Max`
12. `Bwd Packet Length Min`
13. `Bwd Packet Length Mean`
14. `Bwd Packet Length Std`
15. `Flow Bytes/s`
16. `Flow Packets/s`
17. `Flow IAT Mean`
18. `Flow IAT Std`
19. `Flow IAT Max`
20. `Flow IAT Min`
21. `Fwd IAT Total`
22. `Fwd IAT Mean`
23. `Fwd IAT Std`
24. `Fwd IAT Max`
25. `Fwd IAT Min`
26. `Bwd IAT Total`
27. `Bwd IAT Mean`
28. `Bwd IAT Std`
29. `Bwd IAT Max`
30. `Bwd IAT Min`
31. `Fwd PSH Flags`
32. `Fwd Header Length`
33. `Bwd Header Length`
34. `Fwd Packets/s`
35. `Bwd Packets/s`
36. `Packet Length Min`
37. `Packet Length Max`
38. `Packet Length Mean`
39. `Packet Length Std`
40. `Packet Length Variance`
41. `SYN Flag Count`
42. `RST Flag Count`
43. `ACK Flag Count`
44. `URG Flag Count`
45. `CWE Flag Count`
46. `Down/Up Ratio`
47. `Avg Packet Size`
48. `Avg Fwd Segment Size`
49. `Avg Bwd Segment Size`
50. `Subflow Fwd Packets`
51. `Subflow Fwd Bytes`
52. `Subflow Bwd Packets`
53. `Subflow Bwd Bytes`
54. `Init Fwd Win Bytes`
55. `Init Bwd Win Bytes`
56. `Fwd Act Data Packets`
57. `Fwd Seg Size Min`
58. `Active Mean`
59. `Active Std`
60. `Active Max`
61. `Active Min`
62. `Idle Mean`
63. `Idle Std`
64. `Idle Max`
65. `Idle Min`

---

## 4. Final Three-Way Comparison Table

| Feature Set | Features | Accuracy | Precision | Recall | F1 | ROC-AUC | Prediction Time (s) | Training Time (s) | Throughput (samples/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | 65 | **0.972773** | **0.999676** | **0.967594** | **0.983373** | **0.996181** | **0.9322s** | 12.07s | 328,484 |
| **Top-10** | 10 | **0.977048** | **0.999661** | **0.972747** | **0.986020** | **0.995224** | **0.6333s** | 2.67s | 483,536 |
| **Random_12_07** | 12 | **0.977107** | **0.999738** | **0.972743** | **0.986056** | **0.998620** | **0.7028s** | 6.28s | 435,691 |

### Confusion Matrices

| Feature Set | Features | True Negatives (TN) | False Positives (FP) | False Negatives (FN) | True Positives (TP) | Total Test Samples |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | 65 | 51,324 | 80 | 8,257 | 246,540 | 306,201 |
| **Top-10** | 10 | 51,320 | 84 | 6,944 | 247,853 | 306,201 |
| **Random_12_07** | 12 | 51,339 | 65 | 6,945 | 247,852 | 306,201 |

---

## 5. Pre- vs Post-KCV/HT Comparison

| Feature Set | Stage | Features | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Prediction Time (s) | Training Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | Pre-HT (Default 100 Trees) | 65 | 0.972845 | 0.999728 | 0.967629 | 0.983417 | 0.994541 | 0.4581s | 4.53s |
| **Baseline** | Post-HT (Tuned 300 Trees) | 65 | 0.972773 | 0.999676 | 0.967594 | 0.983373 | 0.996181 | 0.9322s | 12.07s |
| *Delta (Baseline)* | *Post - Pre* | - | *-0.000072* | *-0.000053* | *-0.000035* | *-0.000044* | *+0.001640* | *+0.4741s* | *+7.54s* |
| **Top-10** | Pre-HT (Default 100 Trees) | 10 | 0.977031 | 0.999734 | 0.972657 | 0.986009 | 0.995142 | 0.2496s | 0.88s |
| **Top-10** | Post-HT (Tuned 300 Trees) | 10 | 0.977048 | 0.999661 | 0.972747 | 0.986020 | 0.995224 | 0.6333s | 2.67s |
| *Delta (Top-10)* | *Post - Pre* | - | *+0.000016* | *-0.000073* | *+0.000090* | *+0.000011* | *+0.000083* | *+0.3836s* | *+1.79s* |
| **Random_12_07** | Pre-HT (Default 100 Trees) | 12 | 0.977041 | 0.999806 | 0.972598 | 0.986014 | 0.999189 | 0.3217s | 1.81s |
| **Random_12_07** | Post-HT (Tuned 300 Trees) | 12 | 0.977107 | 0.999738 | 0.972743 | 0.986056 | 0.998620 | 0.7028s | 6.28s |
| *Delta (Random_12_07)* | *Post - Pre* | - | *+0.000065* | *-0.000069* | *+0.000145* | *+0.000041* | *-0.000570* | *+0.3811s* | *+4.48s* |

---

## 6. Artifact Index

- Baseline Results: `reports/final_evaluation/final_post_ht_baseline_results.json`
- Top-10 Results: `reports/final_evaluation/final_post_ht_top10_results.json`
- Random_12_07 Results: `reports/final_evaluation/final_post_ht_random_12_07_results.json`
- Three-Way Comparison CSV: `reports/final_evaluation/final_post_ht_comparison.csv`
- Three-Way Comparison JSON: `reports/final_evaluation/final_post_ht_comparison.json`
- Confusion Matrices CSV: `reports/final_evaluation/final_post_ht_confusion_matrices.csv`
- Pre- vs Post-HT Comparison CSV: `reports/final_evaluation/final_post_ht_pre_vs_post_comparison.csv`
- Evaluation Report: `reports/final_evaluation/final_post_ht_evaluation_report.md`