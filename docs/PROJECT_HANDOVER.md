# Project Handover Document

**Project Title:** Student Performance Analysis and Academic Insights Using Data Analytics and Machine Learning  
**Team:** 2-Student Academic DAV Capstone  
**Workspace Root:** `Student-Performance-Analysis/`  
**Last Updated:** Phase 4 Completed (Ready for Phase 5: Streamlit Dashboard)

---

## 1. Completed Phases Overview

| Phase | Scope | Status | Key Outputs |
| :--- | :--- | :--- | :--- |
| **Phase 1** | Project initialization, directory structure, `README.md`, `requirements.txt`, `.gitignore` | **Completed** | Repo layout, `requirements.txt`, `.gitignore` |
| **Phase 2** | Environment setup (`.venv`, Python `3.14.10`), read-only ingestion, cleaning, data dictionary, EDA, 11 charts | **Completed** | `data/processed/*.csv`, `docs/data_dictionary.md`, `outputs/reports/eda_report.md`, Charts `01–11` |
| **Phase 3** | Leakage-free `ColumnTransformer` + `Pipeline` feature engineering, 5-fold training CV, 28 saved models, Charts `12–18` | **Completed** | `models/*.joblib` (28 models), `models/model_manifest.json`, `outputs/reports/ml_report.md`, `model_comparison.csv` |
| **Phase 4** | Comprehensive evaluation on saved models (no unnecessary retraining): error/residual analysis, classification specificity, CV-selected final models, Charts `19–22` | **Completed** | `outputs/reports/final_ml_evaluation.md`, `outputs/reports/final_model_summary.csv`, Charts `19–22`, `docs/PROJECT_HANDOVER.md` |
| **Phase 5** | Streamlit interactive web application (`dashboard/`) | **Remaining** | Multi-page SaaS-style Streamlit app |
| **Phase 6** | Tableau export datasets, workbook, and final project packaging (`tableau/`) | **Remaining** | Tableau-ready CSVs, `.twb`/`.twbx`, final documentation |

---

## 2. Current Project Structure

```text
Student-Performance-Analysis/
├── .venv/                                  # Project-local Python 3.14.10 virtual environment
├── .gitignore
├── README.md
├── requirements.txt
├── data/
│   ├── raw/                                # UNMODIFIED original UCI CSVs
│   │   ├── student-mat.csv                 # 395 rows x 33 cols (71,609 bytes)
│   │   ├── student-por.csv                 # 649 rows x 33 cols (117,234 bytes)
│   │   └── README.md
│   └── processed/                          # Cleaned UTF-8 comma-delimited CSVs
│       ├── student_mat_clean.csv           # 395 rows x 33 cols
│       ├── student_por_clean.csv           # 649 rows x 33 cols
│       └── README.md
├── src/
│   ├── __init__.py
│   ├── config.py                           # Paths, schemas, domain constraints, palette
│   ├── data_loader.py                      # Read-only parser for outer-quoted UCI CSVs
│   ├── preprocessing.py                    # Audits, IQR/Z-score diagnostics, cleaning
│   ├── eda.py                              # Phase 2 stats & Charts 01–11 + eda_report.md
│   ├── run_phase2.py                       # Phase 2 pipeline runner
│   ├── feature_engineering.py              # Leakage guards, splits (seed=42), ColumnTransformer
│   ├── model_training.py                   # 5-fold CV training + joblib persistence
│   ├── model_evaluation.py                 # Phase 3 test eval, Charts 12–18 + ml_report.md
│   ├── run_phase3.py                       # Phase 3 pipeline runner
│   └── phase4_evaluation.py                # Phase 4 evaluation on saved models + Charts 19–22
├── models/                                 # 28 trained sklearn Pipelines + manifest
│   ├── model_manifest.json
│   └── *.joblib                            # Listed in full in Section 3
├── outputs/
│   ├── graphs/                             # 22 PNG visualizations (01 through 22)
│   └── reports/
│       ├── eda_report.md
│       ├── eda_summary.json
│       ├── ml_report.md
│       ├── model_comparison.csv
│       ├── final_ml_evaluation.md
│       └── final_model_summary.csv
├── dashboard/                              # Phase 5 target (currently README.md only)
├── tableau/                                # Phase 6 target (currently README.md only)
├── docs/
│   ├── data_dictionary.md                  # All 33 UCI attributes documented
│   ├── PROJECT_HANDOVER.md                 # This document
│   └── README.md
└── notebooks/                              # README.md
```

---

## 3. All 28 Trained Model Artifacts (`models/`)

All 28 files are fitted `sklearn.pipeline.Pipeline` objects (`preprocessor` + `model`) accepting raw feature DataFrames from `data/processed/` (`30` columns for `early`, `32` columns including `G1`/`G2` for `midyear`).

### Mathematics (14 Pipelines)
**Regression (`G3` target, `n_train=316`, `n_test=79`, `random_state=42`):**
1. `models/math_reg_early_linear_regression.joblib`
2. `models/math_reg_early_decision_tree_regressor.joblib`
3. `models/math_reg_early_random_forest_regressor.joblib`
4. `models/math_reg_early_gradient_boosting_regressor.joblib` *(CV Winner — Early)*
5. `models/math_reg_midyear_linear_regression.joblib`
6. `models/math_reg_midyear_decision_tree_regressor.joblib`
7. `models/math_reg_midyear_random_forest_regressor.joblib` *(CV Winner — Mid-Year)*
8. `models/math_reg_midyear_gradient_boosting_regressor.joblib`

**Classification (`Pass: G3 >= 10`, stratified `n_train=316`, `n_test=79`, `random_state=42`):**
9. `models/math_cls_early_logistic_regression.joblib`
10. `models/math_cls_early_decision_tree_classifier.joblib`
11. `models/math_cls_early_random_forest_classifier.joblib` *(CV Winner — Early)*
12. `models/math_cls_midyear_logistic_regression.joblib`
13. `models/math_cls_midyear_decision_tree_classifier.joblib` *(CV Winner — Mid-Year)*
14. `models/math_cls_midyear_random_forest_classifier.joblib`

### Portuguese (14 Pipelines)
**Regression (`G3` target, `n_train=519`, `n_test=130`, `random_state=42`):**
15. `models/por_reg_early_linear_regression.joblib`
16. `models/por_reg_early_decision_tree_regressor.joblib`
17. `models/por_reg_early_random_forest_regressor.joblib` *(CV Winner — Early)*
18. `models/por_reg_early_gradient_boosting_regressor.joblib`
19. `models/por_reg_midyear_linear_regression.joblib`
20. `models/por_reg_midyear_decision_tree_regressor.joblib`
21. `models/por_reg_midyear_random_forest_regressor.joblib`
22. `models/por_reg_midyear_gradient_boosting_regressor.joblib` *(CV Winner — Mid-Year)*

**Classification (`Pass: G3 >= 10`, stratified `n_train=519`, `n_test=130`, `random_state=42`):**
23. `models/por_cls_early_logistic_regression.joblib`
24. `models/por_cls_early_decision_tree_classifier.joblib` *(CV Winner — Early)*
25. `models/por_cls_early_random_forest_classifier.joblib`
26. `models/por_cls_midyear_logistic_regression.joblib`
27. `models/por_cls_midyear_decision_tree_classifier.joblib`
28. `models/por_cls_midyear_random_forest_classifier.joblib` *(CV Winner — Mid-Year)*

Index metadata and CV-selected winners are tracked in `models/model_manifest.json`.

---

## 4. Key Model Results Summary (CV-Selected Final Models)

| Subject | Task | Scenario | CV-Selected Winner | CV Score | Test Score(s) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Mathematics | Regression | Model A (Early) | `Gradient Boosting Regressor` | RMSE `3.9318` | MAE `3.2852`, RMSE `4.0246`, R² `0.2101` |
| Mathematics | Regression | Model B (Mid-Year) | `Random Forest Regressor` | RMSE `1.5007` | MAE `1.1948`, RMSE `2.0032`, R² `0.8043` |
| Mathematics | Classification | Model A (Early) | `Random Forest Classifier` | F1 `0.8159` | Acc `0.6582`, F1 `0.7840`, Fail Spec `0.1154` |
| Mathematics | Classification | Model B (Mid-Year) | `Decision Tree Classifier` | F1 `0.9506` | Acc `0.8861`, F1 `0.9126`, Fail Spec `0.8846` |
| Portuguese | Regression | Model A (Early) | `Random Forest Regressor` | RMSE `2.6567` | MAE `2.0318`, RMSE `2.7768`, R² `0.2093` |
| Portuguese | Regression | Model B (Mid-Year) | `Gradient Boosting Regressor` | RMSE `1.2653` | MAE `0.7262`, RMSE `1.2326`, R² `0.8442` |
| Portuguese | Classification | Model A (Early) | `Decision Tree Classifier` | F1 `0.9259` | Acc `0.7769`, F1 `0.8700`, Fail Spec `0.2000` |
| Portuguese | Classification | Model B (Mid-Year) | `Random Forest Classifier` | F1 `0.9621` | Acc `0.9077`, F1 `0.9459`, Fail Spec `0.6500` |

Full metrics for all 28 runs are in `outputs/reports/model_comparison.csv`, `outputs/reports/final_model_summary.csv`, and `outputs/reports/final_ml_evaluation.md`.

---

## 5. Remaining Phases

### Phase 5 — Streamlit Interactive Web Application (`dashboard/`)
- Build a premium SaaS-style interface with a **dark navy and blue accent palette**, clean typography, KPI cards, responsive layouts, interactive Plotly charts, and modern sidebar navigation.
- Separate pages required:
  1. **Overview** (dataset KPIs, Mathematics vs Portuguese comparison, key takeaways)
  2. **EDA** (interactive distributions, correlations, demographic & lifestyle filters)
  3. **Performance Analysis** (failures, absences, study time, parental education, alcohol/support insights)
  4. **ML Predictions** (live inference loading saved `.joblib` pipelines from `models/` via `model_manifest.json`, supporting both Model A Early and Model B Mid-Year without retraining, plus feature-importance context and uncertainty/limitation caveats)
  5. **Insights** (consolidated findings, `G3 = 0` caveat, correlation vs causation notes, academic risk takeaways)

### Phase 6 — Tableau Integration (`tableau/`)
- Generate clean, denormalized, Tableau-ready CSV exports in `data/processed/` (e.g., decoded ordinal labels alongside numeric codes, subject tag column for Tableau cross-filtering while keeping clear subject attribution).
- Build Tableau dashboard(s) and document workbook structure and calculated fields in `tableau/`.

---

## 6. Instructions for Another Antigravity Account to Continue

1. **Workspace & Environment:**
   - Open `c:\Users\Student\Desktop\Student-Performance-Analysis`.
   - Always use the existing virtual environment interpreter: `.\.venv\Scripts\python.exe` (Python `3.14.10`; all dependencies from `requirements.txt` are already installed).
2. **Data Integrity Rules (Mandatory):**
   - **Never modify** `data/raw/student-mat.csv` or `data/raw/student-por.csv`.
   - Keep Mathematics and Portuguese datasets separate in analyses and model inference (never merge blindly).
   - Never fabricate metrics; read verified numbers from `outputs/reports/` or compute directly from `data/processed/` and `models/`.
   - Preserve the `G3 = 0` caveat: zero-grade records also have `0` recorded absences, and the reason is **unknown** (do not label as confirmed dropout or non-attendance).
   - Distinguish correlation/predictive importance from causation.
3. **Useful Verification Commands:**
   - Re-run Phase 4 evaluation (no retraining): `.\.venv\Scripts\python.exe -m src.phase4_evaluation`
   - Only if retraining is explicitly requested: `.\.venv\Scripts\python.exe -m src.run_phase3`
   - Run Streamlit (in Phase 5): `.\.venv\Scripts\streamlit.exe run dashboard/app.py` (or `.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py`).
4. **Next Action:**
   - Wait for user approval, then begin **Phase 5 (Streamlit Web Application)** inside `dashboard/`, loading the already-trained `.joblib` models listed in `models/model_manifest.json`.
