# Final Machine Learning Evaluation & Insights Report (Phase 4)

**Source Artifacts Reused (No Unnecessary Retraining):** Saved `.joblib` pipelines in `models/`, `models/model_manifest.json`, `outputs/reports/model_comparison.csv`, and `outputs/reports/ml_report.md`.

---

## 1. Metric Definitions & Evaluation Framework
- **MAE (Mean Absolute Error):** Average absolute difference $|y - \hat{y}|$ in grade points (0–20 scale); directly interpretable in grade units.
- **RMSE (Root Mean Squared Error):** $\sqrt{\frac{1}{n}\sum(y - \hat{y})^2}$; penalizes large errors (such as `G3 = 0` misses) more heavily than MAE.
- **$R^2$ (Coefficient of Determination):** Proportion of variance in `G3` explained relative to predicting the mean ($R^2 = 1$ is perfect; $R^2 \le 0$ is no better than predicting the mean).
- **Accuracy:** Fraction of all predictions that are correct; misleading under class imbalance.
- **Precision (Pass = 1):** Of students predicted to pass, the fraction who actually passed: $TP / (TP + FP)$.
- **Recall / Sensitivity (Pass = 1):** Of students who actually passed, the fraction identified: $TP / (TP + FN)$.
- **F1-Score (Pass = 1):** Harmonic mean of Precision and Recall.
- **Fail-Class Specificity ($TNR$):** Of students who actually failed (`G3 < 10`), the fraction correctly flagged as Fail: $TN / (TN + FP)$.
- **Fail-Miss Rate ($FPR$):** Actual Fail students wrongly predicted as Pass: $FP / (TN + FP) = 1 - \text{Specificity}$.

---

## 2. Model Comparison (CV Winners vs Test-Set Performers)

### Regression Comparison (Mathematics & Portuguese Separately)
| Subject | Scenario | Model | CV_RMSE | CV_RMSE_SD | CV_R2 | Test_MAE | Test_MSE | Test_RMSE | Test_R2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mathematics | Model A (Early: No G1/G2) | Linear Regression | 4.607 | 0.3271 | -0.0924 | 3.3953 | 17.6037 | 4.1957 | 0.1415 |
| Mathematics | Model A (Early: No G1/G2) | Decision Tree Regressor | 4.1056 | 0.2154 | 0.1279 | 3.5409 | 19.3099 | 4.3943 | 0.0583 |
| Mathematics | Model A (Early: No G1/G2) | Random Forest Regressor | 3.936 | 0.2963 | 0.2071 | 3.0197 | 14.4442 | 3.8006 | 0.2956 |
| Mathematics | Model A (Early: No G1/G2) | Gradient Boosting Regressor | 3.9318 | 0.3486 | 0.216 | 3.2852 | 16.1977 | 4.0246 | 0.2101 |
| Mathematics | Model B (Mid-Year: With G1/G2) | Linear Regression | 1.9869 | 0.3611 | 0.8039 | 1.6467 | 5.6566 | 2.3784 | 0.7241 |
| Mathematics | Model B (Mid-Year: With G1/G2) | Decision Tree Regressor | 1.5706 | 0.2828 | 0.8773 | 1.4634 | 7.2839 | 2.6989 | 0.6448 |
| Mathematics | Model B (Mid-Year: With G1/G2) | Random Forest Regressor | 1.5007 | 0.4464 | 0.8898 | 1.1948 | 4.0129 | 2.0032 | 0.8043 |
| Mathematics | Model B (Mid-Year: With G1/G2) | Gradient Boosting Regressor | 1.5415 | 0.4458 | 0.8826 | 1.1365 | 3.7953 | 1.9481 | 0.8149 |
| Portuguese | Model A (Early: No G1/G2) | Linear Regression | 2.7897 | 0.3034 | 0.2256 | 2.1564 | 8.1898 | 2.8618 | 0.1602 |
| Portuguese | Model A (Early: No G1/G2) | Decision Tree Regressor | 2.7698 | 0.2036 | 0.2335 | 2.2802 | 8.8054 | 2.9674 | 0.097 |
| Portuguese | Model A (Early: No G1/G2) | Random Forest Regressor | 2.6567 | 0.3256 | 0.3064 | 2.0318 | 7.7105 | 2.7768 | 0.2093 |
| Portuguese | Model A (Early: No G1/G2) | Gradient Boosting Regressor | 2.7461 | 0.2907 | 0.2575 | 2.0805 | 7.8956 | 2.8099 | 0.1903 |
| Portuguese | Model B (Mid-Year: With G1/G2) | Linear Regression | 1.3322 | 0.2626 | 0.8261 | 0.7651 | 1.4759 | 1.2149 | 0.8487 |
| Portuguese | Model B (Mid-Year: With G1/G2) | Decision Tree Regressor | 1.4159 | 0.2148 | 0.802 | 0.7912 | 1.9283 | 1.3886 | 0.8023 |
| Portuguese | Model B (Mid-Year: With G1/G2) | Random Forest Regressor | 1.2976 | 0.2277 | 0.8322 | 0.7093 | 1.4448 | 1.202 | 0.8518 |
| Portuguese | Model B (Mid-Year: With G1/G2) | Gradient Boosting Regressor | 1.2653 | 0.2684 | 0.8414 | 0.7262 | 1.5194 | 1.2326 | 0.8442 |

### CV Winner vs Test-Set Top Performer Divergences
- **Mathematics Early Regression:** Training CV selected `Gradient Boosting Regressor` (`CV_RMSE = 3.9318` vs `Random Forest 3.9360`), whereas on the 79-row test set `Random Forest` scored `Test_RMSE = 3.8006` (`R² = 0.2956`) vs `Gradient Boosting 4.0246` (`R² = 0.2101`).
- **Mathematics Mid-Year Regression:** Training CV selected `Random Forest` (`CV_RMSE = 1.5007` vs `Gradient Boosting 1.5415`), whereas on the test set `Gradient Boosting` achieved `Test_RMSE = 1.9481` (`R² = 0.8149`) vs `Random Forest 2.0032` (`R² = 0.8043`).
- **Portuguese Mid-Year Regression:** Training CV selected `Gradient Boosting` (`CV_RMSE = 1.2653` vs `Random Forest 1.2976`), whereas on the 130-row test set `Random Forest` achieved `Test_RMSE = 1.2020` (`R² = 0.8518`) vs `Gradient Boosting 1.2326` (`R² = 0.8442`).
- **Portuguese Early & Mid-Year Classification:** Training CV selected `Decision Tree` (Early, `CV_F1 = 0.9259`) and `Random Forest` (Mid-Year, `CV_F1 = 0.9621`), whereas `Random Forest` (Early `Test_F1 = 0.8957`) and `Decision Tree` (Mid-Year `Test_F1 = 0.9596`) topped the single 130-row test split.
- **Methodological Takeaway:** Small test sets (`n = 79` and `n = 130`) introduce natural sampling fluctuation. Model selection strictly stays anchored to 5-fold training CV to prevent overfitting to test-set noise.

---

## 3. Regression Error & Residual Analysis (Convention: Residual = Actual − Predicted)

### Overall Residual Summary & `G3 = 0` Impact
| subject | scenario_label | cv_winner | n_test | n_g3_zero | mean_residual | median_residual | std_residual | min_residual_overpred | max_residual_underpred | pct_overpredicted | pct_underpredicted | mae_all | mae_excl_g3_zero | rmse_all | rmse_excl_g3_zero |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mathematics | Model A (Early: No G1/G2) | Gradient Boosting Regressor | 79 | 5 | -0.025 | 0.327 | 4.05 | -10.16 | 7.371 | 48.1 | 51.9 | 3.285 | 2.94 | 4.025 | 3.503 |
| Mathematics | Model B (Mid-Year: With G1/G2) | Random Forest Regressor | 79 | 5 | 0.012 | -0.016 | 2.016 | -7.446 | 6.71 | 50.6 | 49.4 | 1.195 | 0.974 | 2.003 | 1.521 |
| Portuguese | Model A (Early: No G1/G2) | Random Forest Regressor | 130 | 2 | 0.268 | 0.279 | 2.774 | -13.358 | 6.769 | 42.3 | 57.7 | 2.032 | 1.91 | 2.777 | 2.475 |
| Portuguese | Model B (Mid-Year: With G1/G2) | Gradient Boosting Regressor | 130 | 2 | 0.023 | -0.069 | 1.237 | -10.041 | 3.526 | 53.1 | 46.9 | 0.726 | 0.656 | 1.233 | 0.869 |

### Residual Breakdown by Actual Grade Band
| subject | scenario_label | band | n | mean_actual | mean_pred | mean_bias | mae | rmse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mathematics | Model A (Early: No G1/G2) | Fail (1-9) | 22 | 7.091 | 10.476 | -3.385 | 3.415 | 3.902 |
| Mathematics | Model A (Early: No G1/G2) | High (15-20) | 20 | 16.05 | 11.799 | 4.251 | 4.251 | 4.658 |
| Mathematics | Model A (Early: No G1/G2) | Pass (10-14) | 32 | 11.688 | 10.769 | 0.919 | 1.795 | 2.084 |
| Mathematics | Model A (Early: No G1/G2) | Zero (0) | 5 | 0.0 | 8.388 | -8.388 | 8.388 | 8.623 |
| Mathematics | Model B (Mid-Year: With G1/G2) | Fail (1-9) | 22 | 7.091 | 6.891 | 0.2 | 1.285 | 2.228 |
| Mathematics | Model B (Mid-Year: With G1/G2) | High (15-20) | 20 | 16.05 | 15.924 | 0.126 | 0.678 | 0.758 |
| Mathematics | Model B (Mid-Year: With G1/G2) | Pass (10-14) | 32 | 11.688 | 11.176 | 0.511 | 0.944 | 1.257 |
| Mathematics | Model B (Mid-Year: With G1/G2) | Zero (0) | 5 | 0.0 | 4.468 | -4.468 | 4.468 | 5.402 |
| Portuguese | Model A (Early: No G1/G2) | Fail (1-9) | 13 | 8.308 | 10.245 | -1.938 | 2.175 | 2.837 |
| Portuguese | Model A (Early: No G1/G2) | High (15-20) | 32 | 16.375 | 12.93 | 3.445 | 3.445 | 3.821 |
| Portuguese | Model A (Early: No G1/G2) | Pass (10-14) | 83 | 11.735 | 12.103 | -0.368 | 1.276 | 1.597 |
| Portuguese | Model A (Early: No G1/G2) | Zero (0) | 2 | 0.0 | 9.84 | -9.84 | 9.84 | 10.451 |
| Portuguese | Model B (Mid-Year: With G1/G2) | Fail (1-9) | 13 | 8.308 | 8.067 | 0.241 | 0.933 | 1.311 |
| Portuguese | Model B (Mid-Year: With G1/G2) | High (15-20) | 32 | 16.375 | 16.066 | 0.309 | 0.581 | 0.742 |
| Portuguese | Model B (Mid-Year: With G1/G2) | Pass (10-14) | 83 | 11.735 | 11.731 | 0.004 | 0.642 | 0.826 |
| Portuguese | Model B (Mid-Year: With G1/G2) | Zero (0) | 2 | 0.0 | 5.2 | -5.2 | 5.2 | 7.104 |

### Largest Individual Test Errors (Top 3 per Subject & Scenario)
| subject | scenario_label | model | G1 | G2 | failures | absences | actual_G3 | predicted_G3 | residual |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Portuguese | Model A (Early: No G1/G2) | Random Forest Regressor | 5 | 0 | 0 | 0 | 0 | 13.36 | -13.36 |
| Mathematics | Model A (Early: No G1/G2) | Gradient Boosting Regressor | 8 | 8 | 0 | 0 | 0 | 10.16 | -10.16 |
| Portuguese | Model B (Mid-Year: With G1/G2) | Gradient Boosting Regressor | 11 | 9 | 2 | 0 | 0 | 10.04 | -10.04 |
| Mathematics | Model A (Early: No G1/G2) | Gradient Boosting Regressor | 7 | 9 | 0 | 0 | 0 | 10.01 | -10.01 |
| Mathematics | Model A (Early: No G1/G2) | Gradient Boosting Regressor | 6 | 7 | 0 | 0 | 0 | 9.09 | -9.09 |
| Mathematics | Model B (Mid-Year: With G1/G2) | Random Forest Regressor | 7 | 9 | 0 | 0 | 0 | 7.45 | -7.45 |
| Portuguese | Model A (Early: No G1/G2) | Random Forest Regressor | 17 | 18 | 0 | 4 | 19 | 12.23 | 6.77 |
| Mathematics | Model B (Mid-Year: With G1/G2) | Random Forest Regressor | 8 | 7 | 0 | 0 | 8 | 1.29 | 6.71 |
| Mathematics | Model B (Mid-Year: With G1/G2) | Random Forest Regressor | 10 | 9 | 0 | 0 | 0 | 6.7 | -6.7 |
| Portuguese | Model A (Early: No G1/G2) | Random Forest Regressor | 17 | 18 | 0 | 0 | 18 | 11.57 | 6.43 |
| Portuguese | Model B (Mid-Year: With G1/G2) | Gradient Boosting Regressor | 6 | 9 | 0 | 0 | 11 | 7.47 | 3.53 |
| Portuguese | Model B (Mid-Year: With G1/G2) | Gradient Boosting Regressor | 8 | 5 | 1 | 8 | 8 | 5.13 | 2.87 |

### Key Error Analysis Findings
- **Systematic Overprediction at `G3 = 0` (`Negative Residuals`):** Mathematics early (n=5, mean bias=-8.39, MAE=8.39); Mathematics midyear (n=5, mean bias=-4.47, MAE=4.47); Portuguese early (n=2, mean bias=-9.84, MAE=9.84); Portuguese midyear (n=2, mean bias=-5.20, MAE=5.20). Excluding `G3 = 0` test cases changes test RMSE as follows: Mathematics early (4.025 -> 3.503); Mathematics midyear (2.003 -> 1.521); Portuguese early (2.777 -> 2.475); Portuguese midyear (1.233 -> 0.869).
- **Systematic Underprediction of High Performers (`G3 >= 15`):** Mathematics early (n=20, mean bias=+4.25, MAE=4.25); Mathematics midyear (n=20, mean bias=+0.13, MAE=0.68); Portuguese early (n=32, mean bias=+3.44, MAE=3.44); Portuguese midyear (n=32, mean bias=+0.31, MAE=0.58). Model A shrinks predictions toward the mean, whereas adding `G1`/`G2` in Model B sharply reduces high-performer bias.
- **Impact of Small Test-Set Sizes (`n = 79` Math, `n = 130` Por):** A handful of unexpected `G3 = 0` scores (despite non-zero `G1`/`G2`) disproportionately inflate squared-error metrics (`RMSE`) and widen CV fold standard deviations (`CV_RMSE_SD` up to `0.45` in Math).

---

## 4. Classification Analysis (Confusion Matrices, Specificity & Class Imbalance)

| subject | scenario_label | model | cv_acc | cv_f1 | test_acc | majority_baseline | acc_vs_baseline | pass_precision | pass_recall | pass_f1 | fail_specificity | fail_miss_rate_fpr | pass_fnr | fail_f1 | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mathematics | Model A (Early: No G1/G2) | Logistic Regression | 0.6838 | 0.7805 | 0.6582 | 0.6709 | -0.0127 | 0.7167 | 0.8113 | 0.7611 | 0.3462 | 0.6538 | 0.1887 | 0.4 | 9 | 17 | 10 | 43 |
| Mathematics | Model A (Early: No G1/G2) | Decision Tree Classifier | 0.6994 | 0.7946 | 0.6582 | 0.6709 | -0.0127 | 0.6857 | 0.9057 | 0.7805 | 0.1538 | 0.8462 | 0.0943 | 0.2286 | 4 | 22 | 5 | 48 |
| Mathematics | Model A (Early: No G1/G2) | Random Forest Classifier | 0.7089 | 0.8159 | 0.6582 | 0.6709 | -0.0127 | 0.6806 | 0.9245 | 0.784 | 0.1154 | 0.8846 | 0.0755 | 0.1818 | 3 | 23 | 4 | 49 |
| Mathematics | Model B (Mid-Year: With G1/G2) | Logistic Regression | 0.9177 | 0.9387 | 0.8734 | 0.6709 | 0.2025 | 0.9574 | 0.8491 | 0.9 | 0.9231 | 0.0769 | 0.1509 | 0.8276 | 24 | 2 | 8 | 45 |
| Mathematics | Model B (Mid-Year: With G1/G2) | Decision Tree Classifier | 0.9335 | 0.9506 | 0.8861 | 0.6709 | 0.2152 | 0.94 | 0.8868 | 0.9126 | 0.8846 | 0.1154 | 0.1132 | 0.8364 | 23 | 3 | 6 | 47 |
| Mathematics | Model B (Mid-Year: With G1/G2) | Random Forest Classifier | 0.924 | 0.9435 | 0.8734 | 0.6709 | 0.2025 | 0.9574 | 0.8491 | 0.9 | 0.9231 | 0.0769 | 0.1509 | 0.8276 | 24 | 2 | 8 | 45 |
| Portuguese | Model A (Early: No G1/G2) | Logistic Regression | 0.8613 | 0.9204 | 0.7923 | 0.8462 | -0.0539 | 0.8673 | 0.8909 | 0.8789 | 0.25 | 0.75 | 0.1091 | 0.2703 | 5 | 15 | 12 | 98 |
| Portuguese | Model A (Early: No G1/G2) | Decision Tree Classifier | 0.8728 | 0.9259 | 0.7769 | 0.8462 | -0.0693 | 0.8584 | 0.8818 | 0.87 | 0.2 | 0.8 | 0.1182 | 0.2162 | 4 | 16 | 13 | 97 |
| Portuguese | Model A (Early: No G1/G2) | Random Forest Classifier | 0.8594 | 0.9221 | 0.8154 | 0.8462 | -0.0308 | 0.8583 | 0.9364 | 0.8957 | 0.15 | 0.85 | 0.0636 | 0.2 | 3 | 17 | 7 | 103 |
| Portuguese | Model B (Mid-Year: With G1/G2) | Logistic Regression | 0.9345 | 0.9618 | 0.9077 | 0.8462 | 0.0615 | 0.9455 | 0.9455 | 0.9455 | 0.7 | 0.3 | 0.0545 | 0.7 | 14 | 6 | 6 | 104 |
| Portuguese | Model B (Mid-Year: With G1/G2) | Decision Tree Classifier | 0.9171 | 0.9513 | 0.9308 | 0.8462 | 0.0846 | 0.9469 | 0.9727 | 0.9596 | 0.7 | 0.3 | 0.0273 | 0.7568 | 14 | 6 | 3 | 107 |
| Portuguese | Model B (Mid-Year: With G1/G2) | Random Forest Classifier | 0.9345 | 0.9621 | 0.9077 | 0.8462 | 0.0615 | 0.9375 | 0.9545 | 0.9459 | 0.65 | 0.35 | 0.0455 | 0.6842 | 13 | 7 | 5 | 105 |

### Interpretation & Why Accuracy Alone Is Insufficient
- **Class Imbalance:** On the stratified test sets, `Pass` (`G3 >= 10`) accounts for `53/79 = 67.09%` in Mathematics and `110/130 = 84.62%` in Portuguese.
- **Early Classification Fails Behind the Majority Baseline:** Without `G1`/`G2`, all three Math models score `Test Accuracy = 0.6582` (below the `67.09%` majority-class baseline!) and Portuguese models score `0.7769–0.8154` (below the `84.62%` majority-class baseline!).
- **Severe Minority-Class (`Fail`) Blindness in Early Models:** Because `Pass` dominates training data, early models achieve high `Pass Recall` (`0.8113–0.9364`) but very poor `Fail Specificity`: Math `0.1154–0.3462` (failing to catch `65%–88%` of actual Fail students, `Fail-Miss Rate FPR = 0.6538–0.8846`) and Portuguese `0.1500–0.2500` (`FPR = 0.7500–0.8500`).
- **Mid-Year (`Model B`) Fixes Specificity:** Incorporating `G1` and `G2` lifts `Fail Specificity` to `0.8846–0.9231` in Mathematics and `0.6500–0.7000` in Portuguese while raising overall Accuracy to `0.8734–0.9308`.

---

## 5. Feature Importance Comparison & Causal Distinction

### Mid-Year Importance Shift (`G1` & `G2` Dominance in Random Forest)
| subject | g2_importance | g1_importance | prior_grades_combined | all_other_features |
| --- | --- | --- | --- | --- |
| Mathematics | 0.8045 | 0.0049 | 0.8094 | 0.1906 |
| Portuguese | 0.8913 | 0.0145 | 0.9057 | 0.0943 |

- **Why `G2` Dominates Model B:** `G2` alone captures `80.45%` (Mathematics) and `89.13%` (Portuguese) of Random Forest split importance (`81.0%` and `90.6%` combined with `G1`), because second-period exam performance directly reflects current-year subject mastery shortly before `G3`.
- **Cross-Subject Early Drivers (`Model A`):**
  - **Mathematics:** `absences` (`0.205` RF / `0.313` GB) and `failures` (`0.158` RF / `0.275` GB) lead, followed by `health`, `Mjob`, `goout`, and `age`.
  - **Portuguese:** `failures` (`0.325` RF / `0.406` GB) dominates, followed by `absences` (`0.070` RF), `school` (`0.068` RF / `0.106` GB), `Fedu`, `Dalc`, and `higher` (`0.084` GB).
- **Predictive Importance $\neq$ Causal Influence:** High feature importance (such as `school`, `absences`, or `schoolsup`) reflects statistical predictive usefulness within observational school records—possibly capturing unmeasured socioeconomic, grading, or selection factors—not causal proof that altering one variable guarantees a grade change.

---

## 6. Final Selected Models (Selected Strictly via Training-Only 5-Fold CV)

| subject | task | scenario | selected_model | selection_criterion | cv_primary_mean | test_rmse | test_r2 | test_accuracy | test_f1 | fail_specificity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mathematics | Regression | Model A (Early: No G1/G2) | Gradient Boosting Regressor | lowest_cv_rmse | 3.9318 | 4.0246 | 0.2101 | nan | nan | nan |
| Mathematics | Regression | Model B (Mid-Year: With G1/G2) | Random Forest Regressor | lowest_cv_rmse | 1.5007 | 2.0032 | 0.8043 | nan | nan | nan |
| Mathematics | Classification | Model A (Early: No G1/G2) | Random Forest Classifier | highest_cv_f1 | 0.7089 | nan | nan | 0.6582 | 0.784 | 0.1154 |
| Mathematics | Classification | Model B (Mid-Year: With G1/G2) | Decision Tree Classifier | highest_cv_f1 | 0.9335 | nan | nan | 0.8861 | 0.9126 | 0.8846 |
| Portuguese | Regression | Model A (Early: No G1/G2) | Random Forest Regressor | lowest_cv_rmse | 2.6567 | 2.7768 | 0.2093 | nan | nan | nan |
| Portuguese | Regression | Model B (Mid-Year: With G1/G2) | Gradient Boosting Regressor | lowest_cv_rmse | 1.2653 | 1.2326 | 0.8442 | nan | nan | nan |
| Portuguese | Classification | Model A (Early: No G1/G2) | Decision Tree Classifier | highest_cv_f1 | 0.8728 | nan | nan | 0.7769 | 0.87 | 0.2 |
| Portuguese | Classification | Model B (Mid-Year: With G1/G2) | Random Forest Classifier | highest_cv_f1 | 0.9345 | nan | nan | 0.9077 | 0.9459 | 0.65 |

Full details and rationales are saved in [outputs/reports/final_model_summary.csv](file:///C:/Users/Student/Desktop/Student-Performance-Analysis/outputs/reports/final_model_summary.csv).

---

## 7. Generated Evaluation Visualizations
- `outputs/graphs/19_cv_vs_test_generalization.png`
- `outputs/graphs/20_error_analysis_by_performance_band.png`
- `outputs/graphs/21_classification_specificity_vs_accuracy.png`
- `outputs/graphs/22_cross_subject_early_feature_comparison.png`

*(Complementing Phase 3 visualizations `12_regression_model_comparison.png` through `18_feature_importance_early_vs_midyear.png`.)*