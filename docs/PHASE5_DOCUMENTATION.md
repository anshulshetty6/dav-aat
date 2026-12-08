# Phase 5 Documentation — Streamlit Web Application (`dashboard/`)

**Project:** Student Performance Analysis and Academic Insights Using Data Analytics and Machine Learning  
**Phase Status:** Phase 5 Complete (Phase 6 Tableau integration not yet started)  
**App Entry Point:** `dashboard/app.py`

---

## 1. Architecture Overview

The Streamlit application is built inside `dashboard/` using a clean separation between UI rendering (`pages/`, `ui_components.py`, `charts.py`, `assets/styles.css`) and data/ML business logic (`utils/data_service.py`, `utils/model_service.py`). All paths resolve dynamically relative to `PROJECT_ROOT` (`src.config.PROJECT_ROOT`) without any hardcoded user-specific Windows paths.

```text
dashboard/
├── app.py                          # Page config, dark-navy CSS injection, sidebar status & st.navigation
├── assets/
│   └── styles.css                  # SaaS dark-navy & blue-accent styling (aligned with src.config.PALETTE)
├── utils/
│   ├── __init__.py                 # Ensures PROJECT_ROOT is available on sys.path
│   ├── data_service.py             # @st.cache_data loaders for clean CSVs/reports & SciPy statistical tests
│   ├── model_service.py            # @st.cache_resource loader for 28 .joblib models & strict schema validation
│   ├── charts.py                   # Reusable dark-themed Plotly figure builders
│   └── ui_components.py            # Hero banners, KPI cards, section headers & caveat callouts
└── pages/
    ├── 1_Overview.py               # Page 1: Course KPIs, G3 distributions & term progression
    ├── 2_EDA.py                    # Page 2: Cohort filters, distributions & correlation heatmaps
    ├── 3_Performance_Analysis.py   # Page 3: Study habits, absences, failures, family & lifestyle drivers
    ├── 4_ML_Predictions.py         # Page 4: Live regression & classification inference from saved .joblib files
    └── 5_Insights.py               # Page 5: Verified Phase 2–4 findings, benchmarks & safeguards
```

### Reused Project Assets (Unmodified)
- **`src/config.py`:** `PROJECT_ROOT`, `PALETTE` (`#0F172A`, `#2563EB`, `#0EA5E9`, `#0D9488`, `#D97706`, `#E11D48`, `#64748B`), `PASS_THRESHOLD` (`10`), `SUBJECT_LABELS`, `NUMERIC_COLUMNS`, `CATEGORICAL_COLUMNS`, `VALID_NUMERIC_RANGES`, and `VALID_CATEGORIES`.
- **`src/feature_engineering.py`:** `load_clean_datasets()`, `get_feature_lists()`, and `map_encoded_feature_to_original()`.
- **`data/processed/`:** `student_mat_clean.csv` (`395` rows) and `student_por_clean.csv` (`649` rows), kept strictly separate.
- **`models/`:** `model_manifest.json` and all **28** pre-trained scikit-learn `Pipeline` `.joblib` artifacts.
- **`outputs/reports/`:** `eda_summary.json`, `model_comparison.csv`, and `final_model_summary.csv`.

---

## 2. Page Breakdown

### Page 1 — Overview (`dashboard/pages/1_Overview.py`)
- Displays executive KPI cards for Mathematics (`n = 395`, mean `G3 = 10.42`, pass rate `67.09%`) and Portuguese (`n = 649`, mean `G3 = 11.91`, pass rate `84.59%`).
- Renders overlaid `G3` histograms, academic tier comparisons (`Zero (0)`, `Fail (1-9)`, `Pass (10-14)`, `High (15-20)`), period progression (`G1 -> G2 -> G3`), and a side-by-side summary table with the `G3 = 0` caveat.

### Page 2 — Exploratory Data Analysis (`dashboard/pages/2_EDA.py`)
- Provides a subject selector (Mathematics vs. Portuguese) and interactive cohort filters (`school`, `sex`, `address`, `age`, `studytime`, and an `Exclude G3 = 0` toggle).
- Displays live-filtered grade distributions (`G1`, `G2`, `G3`), demographic box plots, study time / absences / failures plots, and an interactive correlation heatmap supporting **Pearson vs. Spearman** and **13 Independent Numeric Features (excluding `G1`/`G2`) vs. All 16 Numeric Features**.

### Page 3 — Performance Analysis (`dashboard/pages/3_Performance_Analysis.py`)
- Analyzes Mathematics and Portuguese separately across five dedicated tabs:
  1. **Study Habits & Support:** `studytime`, `schoolsup`, `famsup`, `paid`, and `higher` (highlighting intervention selection bias on `schoolsup`).
  2. **Absences vs. Grades:** Scatter analysis separating `G3 = 0` (`0` absences) from `G3 > 0`, comparing all-row vs. `G3 > 0` correlations.
  3. **Past Failures:** Grade and pass-rate degradation across `failures = 0..3`.
  4. **Parental Education & Family:** `Medu`, `Fedu`, `Mjob`, `Fjob`, `guardian`, and `famrel`.
  5. **Lifestyle & Academic Factors:** `Dalc`, `Walc`, `goout`, `freetime`, `traveltime`, `health`, `internet`, `activities`, and `romantic`.
- Computes live `Mann-Whitney U` / `Kruskal-Wallis H` significance tests alongside grouped statistics tables.

### Page 4 — ML Predictions (`dashboard/pages/4_ML_Predictions.py`)
- Supports **Subject Selection** (`Mathematics` or `Portuguese`), **Scenario Selection** (`Model A — Early: No G1/G2` with 30 features or `Model B — Mid-Year: With G1/G2` with 32 features), and **Pipeline Selection** (any of the 28 saved models in `models/model_manifest.json`, defaulting to the 5-fold CV-selected winners marked `★`).
- Includes one-click sample student presets (`High-Performing`, `Borderline`, `At-Risk`) alongside a validated 30/32-attribute input form.
- Outputs predicted `G3` (`0–20`), Pass/Fail classification and class probabilities, verified CV & held-out test metrics (`Test RMSE`, `Test R²`, `Test Accuracy`, `Test F1`, `Fail Specificity`), aggregated feature importance charts, and scenario-specific uncertainty warnings.

### Page 5 — Insights & Caveats (`dashboard/pages/5_Insights.py`)
- Summarizes verified Phase 2–4 findings with interactive Plotly comparisons:
  - Early (`R² ~ 0.21`) vs. Mid-Year (`R² = 0.80–0.84`) performance gap.
  - Dominance of `G2` (`80.45%` Math / `89.13%` Portuguese RF split importance) and why `G1`/`G2` are separated during behavioral analysis.
  - Classification `Fail Specificity` limitations in Early models (`0.1154` Math / `0.2000` Portuguese) and majority-baseline comparison.
  - Explicit non-causation warning (including `schoolsup` intervention bias and `age`/retention confounding).
  - Explicit `G3 = 0` caveat (`38` Math and `15` Portuguese zero-grade records have `0` recorded absences and `G1 > 0` for unknown reasons).

---

## 3. Model Integration, Caching & Input Validation

1. **Zero Retraining / Manifest-Driven Loading:** `dashboard/utils/model_service.py` reads `models/model_manifest.json` and loads pre-fitted `sklearn.pipeline.Pipeline` objects via `joblib.load()` cached with `@st.cache_resource`.
2. **Dataset & Report Caching:** Clean CSVs and verified JSON/CSV reports are cached via `@st.cache_data` in `dashboard/utils/data_service.py`.
3. **Pre-Inference Validation:** Before calling `.predict()` or `.predict_proba()`, `validate_feature_payload()` verifies:
   - Exact column presence matching `get_feature_lists(include_prior_grades)` and `pipeline.feature_names_in_`.
   - Integer type and UCI domain bounds via `VALID_NUMERIC_RANGES`.
   - Allowed categorical strings via `VALID_CATEGORIES`.

---

## 4. Known Limitations

- **Early Prediction Ceiling (`Model A`):** Without `G1`/`G2`, background and self-reported attributes explain ~21% of test variance (`Test R²`), and early classifiers miss 65%–88% of failing students (`Fail Specificity = 0.1154–0.3462` Math, `0.1500–0.2500` Portuguese).
- **Modest Test Sample Sizes:** Held-out 20% test sets contain `79` Math and `130` Portuguese rows; small-sample variance is expected.
- **Unpredictable `G3 = 0` Cases:** Records with `G3 = 0`, `0` absences, and `G1 > 0` lack an underlying cause in the dataset and are systematically overpredicted by regression models.
- **Observational Scope:** All associations and feature importances are predictive, not causal, and reflect two Portuguese secondary schools (`GP` and `MS`).

---

## 5. Running the Application

From the repository root (`dav-aat/`):

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```
