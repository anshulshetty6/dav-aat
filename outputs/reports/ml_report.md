# Machine Learning Modeling & Evaluation Report (Phase 3)

**Project:** Student Performance Analysis and Academic Insights Using Data Analytics and Machine Learning  
**Evaluation Protocol:** 80% Train / 20% Test (`random_state=42`; stratified for classification), 5-Fold Cross-Validation strictly on training data, zero test-set leakage.

---

## 1. Leakage Prevention & Preprocessing Pipeline
- Mathematics (`n = 395`: `316` train / `79` test) and Portuguese (`n = 649`: `519` train / `130` test) are modeled strictly separately.
- All preprocessing (`StandardScaler` on numeric/ordinal columns, `OneHotEncoder(handle_unknown='ignore')` on 17 categorical columns) is encapsulated inside scikit-learn `ColumnTransformer` + `Pipeline`, fitted exclusively on training folds.
- `G3` and Pass/Fail targets never enter the feature matrix `X`.
- `G1` and `G2` are excluded from **Model A (Early Prediction)** and included only in **Model B (Mid-Year Prediction)**.
- Hyperparameter tuning (`GridSearchCV`) and winner selection use only 5-fold CV on the 80% training partition; the 20% test set is touched once for final reporting.

---

## 2. Regression Results (`G3` Prediction)

| Subject | Scenario | Model | n_train | n_test | CV_RMSE | CV_RMSE_SD | CV_R2 | Test_MAE | Test_MSE | Test_RMSE | Test_R2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mathematics | Model A (Early: No G1/G2) | Linear Regression | 316 | 79 | 4.607 | 0.3271 | -0.0924 | 3.3953 | 17.6037 | 4.1957 | 0.1415 |
| Mathematics | Model A (Early: No G1/G2) | Decision Tree Regressor | 316 | 79 | 4.1056 | 0.2154 | 0.1279 | 3.5409 | 19.3099 | 4.3943 | 0.0583 |
| Mathematics | Model A (Early: No G1/G2) | Random Forest Regressor | 316 | 79 | 3.936 | 0.2963 | 0.2071 | 3.0197 | 14.4442 | 3.8006 | 0.2956 |
| Mathematics | Model A (Early: No G1/G2) | Gradient Boosting Regressor | 316 | 79 | 3.9318 | 0.3486 | 0.216 | 3.2852 | 16.1977 | 4.0246 | 0.2101 |
| Mathematics | Model B (Mid-Year: With G1/G2) | Linear Regression | 316 | 79 | 1.9869 | 0.3611 | 0.8039 | 1.6467 | 5.6566 | 2.3784 | 0.7241 |
| Mathematics | Model B (Mid-Year: With G1/G2) | Decision Tree Regressor | 316 | 79 | 1.5706 | 0.2828 | 0.8773 | 1.4634 | 7.2839 | 2.6989 | 0.6448 |
| Mathematics | Model B (Mid-Year: With G1/G2) | Random Forest Regressor | 316 | 79 | 1.5007 | 0.4464 | 0.8898 | 1.1948 | 4.0129 | 2.0032 | 0.8043 |
| Mathematics | Model B (Mid-Year: With G1/G2) | Gradient Boosting Regressor | 316 | 79 | 1.5415 | 0.4458 | 0.8826 | 1.1365 | 3.7953 | 1.9481 | 0.8149 |
| Portuguese | Model A (Early: No G1/G2) | Linear Regression | 519 | 130 | 2.7897 | 0.3034 | 0.2256 | 2.1564 | 8.1898 | 2.8618 | 0.1602 |
| Portuguese | Model A (Early: No G1/G2) | Decision Tree Regressor | 519 | 130 | 2.7698 | 0.2036 | 0.2335 | 2.2802 | 8.8054 | 2.9674 | 0.097 |
| Portuguese | Model A (Early: No G1/G2) | Random Forest Regressor | 519 | 130 | 2.6567 | 0.3256 | 0.3064 | 2.0318 | 7.7105 | 2.7768 | 0.2093 |
| Portuguese | Model A (Early: No G1/G2) | Gradient Boosting Regressor | 519 | 130 | 2.7461 | 0.2907 | 0.2575 | 2.0805 | 7.8956 | 2.8099 | 0.1903 |
| Portuguese | Model B (Mid-Year: With G1/G2) | Linear Regression | 519 | 130 | 1.3322 | 0.2626 | 0.8261 | 0.7651 | 1.4759 | 1.2149 | 0.8487 |
| Portuguese | Model B (Mid-Year: With G1/G2) | Decision Tree Regressor | 519 | 130 | 1.4159 | 0.2148 | 0.802 | 0.7912 | 1.9283 | 1.3886 | 0.8023 |
| Portuguese | Model B (Mid-Year: With G1/G2) | Random Forest Regressor | 519 | 130 | 1.2976 | 0.2277 | 0.8322 | 0.7093 | 1.4448 | 1.202 | 0.8518 |
| Portuguese | Model B (Mid-Year: With G1/G2) | Gradient Boosting Regressor | 519 | 130 | 1.2653 | 0.2684 | 0.8414 | 0.7262 | 1.5194 | 1.2326 | 0.8442 |

### Regression Summary Observations
- **Mathematics — Model A (Early: No G1/G2) (CV Winner: `Gradient Boosting Regressor`):** CV RMSE = `3.9318` ± `0.3486`, Test MAE = `3.2852`, Test RMSE = `4.0246`, Test R² = `0.2101`.
- **Mathematics — Model B (Mid-Year: With G1/G2) (CV Winner: `Random Forest Regressor`):** CV RMSE = `1.5007` ± `0.4464`, Test MAE = `1.1948`, Test RMSE = `2.0032`, Test R² = `0.8043`.
- **Portuguese — Model A (Early: No G1/G2) (CV Winner: `Random Forest Regressor`):** CV RMSE = `2.6567` ± `0.3256`, Test MAE = `2.0318`, Test RMSE = `2.7768`, Test R² = `0.2093`.
- **Portuguese — Model B (Mid-Year: With G1/G2) (CV Winner: `Gradient Boosting Regressor`):** CV RMSE = `1.2653` ± `0.2684`, Test MAE = `0.7262`, Test RMSE = `1.2326`, Test R² = `0.8442`.

---

## 3. Classification Results (`Pass: G3 >= 10` vs `Fail: G3 < 10`)

| Subject | Scenario | Model | n_train | n_test | CV_Acc | CV_F1 | Test_Acc | Test_Prec | Test_Rec | Test_F1 | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mathematics | Model A (Early: No G1/G2) | Logistic Regression | 316 | 79 | 0.6838 | 0.7805 | 0.6582 | 0.7167 | 0.8113 | 0.7611 | 9.0 | 17.0 | 10.0 | 43.0 |
| Mathematics | Model A (Early: No G1/G2) | Decision Tree Classifier | 316 | 79 | 0.6994 | 0.7946 | 0.6582 | 0.6857 | 0.9057 | 0.7805 | 4.0 | 22.0 | 5.0 | 48.0 |
| Mathematics | Model A (Early: No G1/G2) | Random Forest Classifier | 316 | 79 | 0.7089 | 0.8159 | 0.6582 | 0.6806 | 0.9245 | 0.784 | 3.0 | 23.0 | 4.0 | 49.0 |
| Mathematics | Model B (Mid-Year: With G1/G2) | Logistic Regression | 316 | 79 | 0.9177 | 0.9387 | 0.8734 | 0.9574 | 0.8491 | 0.9 | 24.0 | 2.0 | 8.0 | 45.0 |
| Mathematics | Model B (Mid-Year: With G1/G2) | Decision Tree Classifier | 316 | 79 | 0.9335 | 0.9506 | 0.8861 | 0.94 | 0.8868 | 0.9126 | 23.0 | 3.0 | 6.0 | 47.0 |
| Mathematics | Model B (Mid-Year: With G1/G2) | Random Forest Classifier | 316 | 79 | 0.924 | 0.9435 | 0.8734 | 0.9574 | 0.8491 | 0.9 | 24.0 | 2.0 | 8.0 | 45.0 |
| Portuguese | Model A (Early: No G1/G2) | Logistic Regression | 519 | 130 | 0.8613 | 0.9204 | 0.7923 | 0.8673 | 0.8909 | 0.8789 | 5.0 | 15.0 | 12.0 | 98.0 |
| Portuguese | Model A (Early: No G1/G2) | Decision Tree Classifier | 519 | 130 | 0.8728 | 0.9259 | 0.7769 | 0.8584 | 0.8818 | 0.87 | 4.0 | 16.0 | 13.0 | 97.0 |
| Portuguese | Model A (Early: No G1/G2) | Random Forest Classifier | 519 | 130 | 0.8594 | 0.9221 | 0.8154 | 0.8583 | 0.9364 | 0.8957 | 3.0 | 17.0 | 7.0 | 103.0 |
| Portuguese | Model B (Mid-Year: With G1/G2) | Logistic Regression | 519 | 130 | 0.9345 | 0.9618 | 0.9077 | 0.9455 | 0.9455 | 0.9455 | 14.0 | 6.0 | 6.0 | 104.0 |
| Portuguese | Model B (Mid-Year: With G1/G2) | Decision Tree Classifier | 519 | 130 | 0.9171 | 0.9513 | 0.9308 | 0.9469 | 0.9727 | 0.9596 | 14.0 | 6.0 | 3.0 | 107.0 |
| Portuguese | Model B (Mid-Year: With G1/G2) | Random Forest Classifier | 519 | 130 | 0.9345 | 0.9621 | 0.9077 | 0.9375 | 0.9545 | 0.9459 | 13.0 | 7.0 | 5.0 | 105.0 |

### Classification Summary Observations
- **Mathematics — Model A (Early: No G1/G2) (CV Winner: `Random Forest Classifier`):** CV F1 = `0.8159`, Test Accuracy = `0.6582`, Test Precision = `0.6806`, Test Recall = `0.9245`, Test F1 = `0.784` (TN=3, FP=23, FN=4, TP=49).
- **Mathematics — Model B (Mid-Year: With G1/G2) (CV Winner: `Decision Tree Classifier`):** CV F1 = `0.9506`, Test Accuracy = `0.8861`, Test Precision = `0.94`, Test Recall = `0.8868`, Test F1 = `0.9126` (TN=23, FP=3, FN=6, TP=47).
- **Portuguese — Model A (Early: No G1/G2) (CV Winner: `Decision Tree Classifier`):** CV F1 = `0.9259`, Test Accuracy = `0.7769`, Test Precision = `0.8584`, Test Recall = `0.8818`, Test F1 = `0.87` (TN=4, FP=16, FN=13, TP=97).
- **Portuguese — Model B (Mid-Year: With G1/G2) (CV Winner: `Random Forest Classifier`):** CV F1 = `0.9621`, Test Accuracy = `0.9077`, Test Precision = `0.9375`, Test Recall = `0.9545`, Test F1 = `0.9459` (TN=13, FP=7, FN=5, TP=105).

---

## 4. Feature Importance Analysis (Early vs Mid-Year & Cross-Subject)

Importances below are aggregated by summing one-hot encoded dummy importances back to the original input attribute.

### Top 8 Predictors — Random Forest Regressor

#### Mathematics — Model A (Early: No G1/G2)
| feature | importance |
| --- | --- |
| absences | 0.20495 |
| failures | 0.15757 |
| health | 0.05305 |
| Mjob | 0.0515 |
| goout | 0.04523 |
| age | 0.03629 |
| reason | 0.03287 |
| studytime | 0.03181 |

#### Mathematics — Model B (Mid-Year: With G1/G2)
| feature | importance |
| --- | --- |
| G2 | 0.8045 |
| absences | 0.11118 |
| reason | 0.0244 |
| age | 0.01017 |
| G1 | 0.0049 |
| health | 0.00433 |
| activities | 0.00408 |
| romantic | 0.004 |

#### Portuguese — Model A (Early: No G1/G2)
| feature | importance |
| --- | --- |
| failures | 0.32468 |
| absences | 0.06979 |
| school | 0.06848 |
| Fedu | 0.04662 |
| Dalc | 0.04303 |
| higher | 0.04141 |
| reason | 0.03977 |
| Walc | 0.03301 |

#### Portuguese — Model B (Mid-Year: With G1/G2)
| feature | importance |
| --- | --- |
| G2 | 0.89126 |
| absences | 0.03354 |
| G1 | 0.01448 |
| age | 0.00587 |
| Medu | 0.00556 |
| reason | 0.00516 |
| school | 0.00489 |
| famrel | 0.00427 |

### Top 5 Predictors — Gradient Boosting Regressor (Cross-Check)

#### Mathematics (Early vs Mid-Year)
| feature | importance |
| --- | --- |
| absences | 0.31328 |
| failures | 0.2745 |
| Mjob | 0.04335 |
| reason | 0.0397 |
| health | 0.03541 |

| feature | importance |
| --- | --- |
| G2 | 0.79878 |
| absences | 0.13465 |
| reason | 0.01726 |
| G1 | 0.0146 |
| age | 0.00738 |

#### Portuguese (Early vs Mid-Year)
| feature | importance |
| --- | --- |
| failures | 0.40579 |
| school | 0.10644 |
| higher | 0.08373 |
| Dalc | 0.06507 |
| absences | 0.04724 |

| feature | importance |
| --- | --- |
| G2 | 0.85924 |
| G1 | 0.09952 |
| absences | 0.01958 |
| reason | 0.00691 |
| failures | 0.00302 |

### Interpretation of Feature Importance & Why G1/G2 Improve Prediction
- **Why G1 and G2 Dramatically Improve Model B:** `G1` and `G2` measure cumulative academic mastery within the same course and school year. In Model B, prior grades absorb most split importance (Mathematics top 3: `G2` (0.804), `absences` (0.111), `reason` (0.024); Portuguese top 3: `G2` (0.891), `absences` (0.034), `G1` (0.014)), sharply lowering prediction error compared to Model A.
- **Early-Prediction Drivers (Math vs Portuguese):** Excluding `G1` and `G2`, the top 5 Random Forest predictors are — **Mathematics:** `absences` (0.205), `failures` (0.158), `health` (0.053), `Mjob` (0.051), `goout` (0.045); **Portuguese:** `failures` (0.325), `absences` (0.070), `school` (0.068), `Fedu` (0.047), `Dalc` (0.043).
- **Predictive Importance Is Not Causation:** High importance indicates predictive utility within these observational records, not that changing a single feature in isolation will causally shift grades by that magnitude.

---

## 5. Limitations & Dataset Size Considerations
- **Small Test Set Sample Sizes:** An 80/20 split yields `79` test observations in Mathematics and `130` in Portuguese, meaning a few borderline or `G3 = 0` students noticeably influence test RMSE, $R^2$, and classification recall/precision.
- **Early Prediction Ceiling:** Without `G1`/`G2`, student background and self-reported habits carry substantial unmeasured variance (motivation, teacher effects, exam difficulty), limiting Model A $R^2$.
- **Class Imbalance in Classification:** Particularly in Portuguese (`~84.6%` Pass), accuracy can look high even when minority-class (`Fail`) recall is modest; confusion matrices and `TN`/`FP`/`FN`/`TP` counts must be inspected alongside Accuracy.

---

## 6. Generated Visualizations
- `outputs/graphs/12_regression_model_comparison.png`
- `outputs/graphs/13_actual_vs_predicted_grades.png`
- `outputs/graphs/14_regression_residuals.png`
- `outputs/graphs/15_classification_model_comparison.png`
- `outputs/graphs/16_classification_confusion_matrices_early.png`
- `outputs/graphs/17_classification_confusion_matrices_midyear.png`
- `outputs/graphs/18_feature_importance_early_vs_midyear.png`