# Student Performance Analysis and Academic Insights Using Data Analytics and Machine Learning

An academic Data Analytics and Visualization (DAV) project developed by a team of 2 students. This project investigates student academic performance using the UCI Student Performance dataset, combining exploratory data analysis (EDA), statistical visualization, predictive machine learning, an interactive Streamlit web application, and a final Tableau dashboard.

---

## Project Objectives

1. **Analyse Student Academic Performance:** Evaluate grade distributions (`G1`, `G2`, `G3`) across Mathematics and Portuguese courses.
2. **Identify Key Relationships:** Examine correlations between student demographics, family background, study habits, lifestyle factors, and examination scores.
3. **Perform Comprehensive EDA:** Conduct structured univariate, bivariate, and multivariate exploratory data analysis.
4. **Create Meaningful Visualizations:** Produce publication-ready static charts and interactive visual analytics.
5. **Develop Machine Learning Models:** Build, tune, and evaluate regression and/or classification models to predict final student grades (`G3`) and academic risk.
6. **Identify Predictive Features:** Extract and interpret feature importances to understand the strongest drivers of student success.
7. **Build an Interactive Web Application:** Deliver a modern, SaaS-style Streamlit application for live exploration and grade prediction.
8. **Prepare Tableau Integration:** Export clean, analysis-ready datasets and visual assets for an interactive Tableau dashboard.

---

## Dataset Overview

This project uses the **UCI Student Performance Dataset**, consisting of two CSV files (to be placed in `data/raw/`):

- `student-mat.csv` — Mathematics course performance
- `student-por.csv` — Portuguese language course performance

Each dataset contains **33 attributes** covering:
- **Demographics:** School, sex, age, address type, family size, parental cohabitation status
- **Family Background:** Mother's and father's education and jobs, guardian, family support
- **Academic Habits & Support:** Study time, past class failures, extra educational support, paid classes, extracurricular activities, nursery attendance, higher education aspirations, internet access
- **Lifestyle & Social Factors:** Travel time, free time, going out, workday/weekend alcohol consumption, health status, absences, romantic relationships
- **Examination Grades:** First period (`G1`), second period (`G2`), and final grade (`G3`)

> **Note:** Raw datasets are not bundled in the repository during Phase 1 initialization and must be placed in `data/raw/` before Phase 2 analysis.

---

## Technology Stack

- **Language:** Python
- **Data Manipulation & Numerics:** Pandas, NumPy, SciPy
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Machine Learning:** Scikit-learn, Joblib
- **Web Application:** Streamlit
- **Business Intelligence:** Tableau (interactive final dashboard fed by processed CSV exports)
- **Interactive Development:** Jupyter Notebooks

---

## Project Directory Structure

```text
Student-Performance-Analysis/
├── data/
│   ├── raw/                 # Original UCI CSV datasets (student-mat.csv, student-por.csv)
│   └── processed/           # Cleaned, feature-engineered, and Tableau-ready datasets
├── notebooks/               # Jupyter notebooks for EDA, experimentation, and prototyping
├── src/                     # Modular Python source code (data loading, preprocessing, EDA, ML)
├── models/                  # Serialized trained ML models and evaluation metadata
├── outputs/
│   ├── graphs/              # Exported high-resolution static & interactive figures
│   └── reports/             # Model metrics, statistical summaries, and analysis reports
├── dashboard/               # Streamlit web application (multi-page SaaS-style UI)
├── tableau/                 # Tableau workbooks (.twb/.twbx), data schemas, and export notes
├── docs/                    # Project documentation, data dictionary, and architecture notes
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Planned Modules & Roadmap

### Phase 1: Project Initialization *(Current)*
- Repository structure, documentation placeholders, `.gitignore`, and Python environment specification.

### Phase 2: Data Ingestion & Exploratory Data Analysis
- `src/data_loader.py` & `src/preprocessing.py`: Schema validation, cleaning, missing-value/duplicate checks, and feature engineering.
- `notebooks/`: EDA notebooks exploring grade distributions, study habits, attendance, and demographic patterns.
- `outputs/graphs/`: Generated exploratory plots.

### Phase 3: Feature Engineering & Machine Learning
- `src/features.py` & `src/train.py` / `src/evaluate.py`: Train/test splitting, preprocessing pipelines, model training, cross-validation, hyperparameter tuning, and feature importance extraction.
- `models/`: Saved best-performing models and encoders/scalers.
- `outputs/reports/`: Comparative model evaluation tables.

### Phase 4: Streamlit Web Application (`dashboard/`)
Planned SaaS-style dark navy and blue-accent interface featuring:
- Modern sidebar navigation, clean typography, KPI cards, and responsive layouts
- **Overview:** Executive summary, dataset KPIs, and course comparisons
- **EDA:** Interactive distributions, correlation heatmaps, and demographic breakdowns
- **Performance Analysis:** Deep-dive analytics on study time, absences, failures, and family factors
- **ML Predictions:** Interactive grade prediction interface with feature explanations
- **Insights:** Key findings, academic risk indicators, and actionable recommendations

### Phase 5: Tableau Integration (`tableau/`)
- Export consolidated, cleanly typed datasets to `data/processed/` optimized for Tableau ingestion.
- Build interactive Tableau dashboards and document calculated fields and workbook structure in `tableau/`.

---

## Environment Setup

Create a virtual environment and install dependencies:

```bash
# 1. Create virtual environment
python -m venv .venv

# 2. Activate virtual environment
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Windows (Command Prompt):
.\.venv\Scripts\activate.bat
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Team & License

Developed as an academic Data Analytics and Visualization (DAV) capstone project by a team of 2 students.
