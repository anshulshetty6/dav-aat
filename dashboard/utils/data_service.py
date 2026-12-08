"""Data loading, verified report ingestion, and statistical helpers for Streamlit."""

from __future__ import annotations

import json
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats
import streamlit as st

import dashboard.utils  # noqa: F401 - ensures PROJECT_ROOT is on sys.path
from src.config import (
    NUMERIC_COLUMNS,
    PASS_THRESHOLD,
    PROJECT_ROOT,
    REPORTS_DIR,
    SUBJECT_LABELS,
)
from src.feature_engineering import load_clean_datasets

GRADE_BAND_ORDER: List[str] = ["Zero (0)", "Fail (1-9)", "Pass (10-14)", "High (15-20)"]

ORDINAL_VALUE_LABELS: Dict[str, Dict[int, str]] = {
    "Medu": {
        0: "0 - None",
        1: "1 - Primary (4th grade)",
        2: "2 - 5th to 9th grade",
        3: "3 - Secondary education",
        4: "4 - Higher education",
    },
    "Fedu": {
        0: "0 - None",
        1: "1 - Primary (4th grade)",
        2: "2 - 5th to 9th grade",
        3: "3 - Secondary education",
        4: "4 - Higher education",
    },
    "traveltime": {
        1: "1 - < 15 min",
        2: "2 - 15 to 30 min",
        3: "3 - 30 min to 1 hour",
        4: "4 - > 1 hour",
    },
    "studytime": {
        1: "1 - < 2 hours/week",
        2: "2 - 2 to 5 hours/week",
        3: "3 - 5 to 10 hours/week",
        4: "4 - > 10 hours/week",
    },
    "famrel": {
        1: "1 - Very bad",
        2: "2 - Bad",
        3: "3 - Moderate",
        4: "4 - Good",
        5: "5 - Excellent",
    },
    "freetime": {
        1: "1 - Very low",
        2: "2 - Low",
        3: "3 - Moderate",
        4: "4 - High",
        5: "5 - Very high",
    },
    "goout": {
        1: "1 - Very low",
        2: "2 - Low",
        3: "3 - Moderate",
        4: "4 - High",
        5: "5 - Very high",
    },
    "Dalc": {
        1: "1 - Very low",
        2: "2 - Low",
        3: "3 - Moderate",
        4: "4 - High",
        5: "5 - Very high",
    },
    "Walc": {
        1: "1 - Very low",
        2: "2 - Low",
        3: "3 - Moderate",
        4: "4 - High",
        5: "5 - Very high",
    },
    "health": {
        1: "1 - Very bad",
        2: "2 - Bad",
        3: "3 - Moderate",
        4: "4 - Good",
        5: "5 - Very good",
    },
}

CATEGORICAL_VALUE_LABELS: Dict[str, Dict[str, str]] = {
    "school": {"GP": "GP (Gabriel Pereira)", "MS": "MS (Mousinho da Silveira)"},
    "sex": {"F": "F (Female)", "M": "M (Male)"},
    "address": {"U": "U (Urban)", "R": "R (Rural)"},
    "famsize": {"LE3": "LE3 (<= 3 members)", "GT3": "GT3 (> 3 members)"},
    "Pstatus": {"T": "T (Living together)", "A": "A (Living apart)"},
    "Mjob": {
        "teacher": "teacher",
        "health": "health",
        "services": "services",
        "at_home": "at_home",
        "other": "other",
    },
    "Fjob": {
        "teacher": "teacher",
        "health": "health",
        "services": "services",
        "at_home": "at_home",
        "other": "other",
    },
    "reason": {
        "home": "home (Close to home)",
        "reputation": "reputation (School reputation)",
        "course": "course (Course preference)",
        "other": "other",
    },
    "guardian": {"mother": "mother", "father": "father", "other": "other"},
    "schoolsup": {"yes": "yes", "no": "no"},
    "famsup": {"yes": "yes", "no": "no"},
    "paid": {"yes": "yes", "no": "no"},
    "activities": {"yes": "yes", "no": "no"},
    "nursery": {"yes": "yes", "no": "no"},
    "higher": {"yes": "yes", "no": "no"},
    "internet": {"yes": "yes", "no": "no"},
    "romantic": {"yes": "yes", "no": "no"},
}

FEATURE_DESCRIPTIONS: Dict[str, str] = {
    "school": "Student's school (GP or MS)",
    "sex": "Student's sex (F or M)",
    "age": "Student's age in years (15-22)",
    "address": "Home address type (Urban or Rural)",
    "famsize": "Family size (LE3 or GT3)",
    "Pstatus": "Parent cohabitation status (Together or Apart)",
    "Medu": "Mother's education level (0-4)",
    "Fedu": "Father's education level (0-4)",
    "Mjob": "Mother's occupation",
    "Fjob": "Father's occupation",
    "reason": "Reason for choosing this school",
    "guardian": "Student's primary guardian",
    "traveltime": "Home-to-school travel time (1-4)",
    "studytime": "Weekly study time (1-4)",
    "failures": "Number of past class failures (0-3)",
    "schoolsup": "Extra educational support from school",
    "famsup": "Family educational support",
    "paid": "Extra paid classes within the course",
    "activities": "Extra-curricular activities",
    "nursery": "Attended nursery school",
    "higher": "Wants to pursue higher education",
    "internet": "Internet access at home",
    "romantic": "In a romantic relationship",
    "famrel": "Quality of family relationships (1-5)",
    "freetime": "Free time after school (1-5)",
    "goout": "Going out with friends (1-5)",
    "Dalc": "Workday alcohol consumption (1-5)",
    "Walc": "Weekend alcohol consumption (1-5)",
    "health": "Current health status (1-5)",
    "absences": "Number of school absences",
    "G1": "First period grade (0-20)",
    "G2": "Second period grade (0-20)",
    "G3": "Final grade (0-20)",
}


def assign_grade_band(g3: int) -> str:
    """Map numeric G3 grade onto standard academic bands."""
    if g3 == 0:
        return "Zero (0)"
    if g3 < PASS_THRESHOLD:
        return "Fail (1-9)"
    if g3 <= 14:
        return "Pass (10-14)"
    return "High (15-20)"


@st.cache_data(show_spinner="Loading cleaned Mathematics and Portuguese datasets...")
def get_datasets() -> Dict[str, pd.DataFrame]:
    """Load and enrich cleaned Mathematics and Portuguese datasets separately."""
    raw_clean = load_clean_datasets()
    enriched: Dict[str, pd.DataFrame] = {}
    for subj, df in raw_clean.items():
        copy_df = df.copy()
        copy_df["passed"] = copy_df["G3"] >= PASS_THRESHOLD
        copy_df["outcome"] = np.where(copy_df["passed"], "Pass (>=10)", "Fail (<10)")
        copy_df["grade_band"] = copy_df["G3"].apply(assign_grade_band)
        enriched[subj] = copy_df
    return enriched


@st.cache_data(show_spinner=False)
def get_eda_summary() -> Dict[str, Any]:
    """Load verified Phase 2 EDA summary JSON."""
    path = REPORTS_DIR / "eda_summary.json"
    if not path.exists():
        raise FileNotFoundError(f"Verified EDA summary not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def get_model_comparison_df() -> pd.DataFrame:
    """Load verified Phase 3 model comparison CSV."""
    path = REPORTS_DIR / "model_comparison.csv"
    if not path.exists():
        raise FileNotFoundError(f"Model comparison report not found: {path}")
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def get_final_model_summary_df() -> pd.DataFrame:
    """Load verified Phase 4 CV-selected final model summary CSV."""
    path = REPORTS_DIR / "final_model_summary.csv"
    if not path.exists():
        raise FileNotFoundError(f"Final ML summary report not found: {path}")
    return pd.read_csv(path)


def compute_subject_kpis(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute core KPI metrics for a subject DataFrame."""
    if df.empty:
        return {
            "n": 0,
            "mean_g3": 0.0,
            "std_g3": 0.0,
            "median_g3": 0.0,
            "pass_rate": 0.0,
            "pass_count": 0,
            "fail_count": 0,
            "g3_zero_count": 0,
            "g3_zero_pct": 0.0,
            "mean_g1": 0.0,
            "mean_g2": 0.0,
            "mean_absences": 0.0,
        }
    g3 = df["G3"]
    passed_mask = g3 >= PASS_THRESHOLD
    zero_mask = g3 == 0
    return {
        "n": int(len(df)),
        "mean_g3": round(float(g3.mean()), 2),
        "std_g3": round(float(g3.std(ddof=1)), 2) if len(df) > 1 else 0.0,
        "median_g3": round(float(g3.median()), 1),
        "pass_rate": round(float(passed_mask.mean() * 100), 2),
        "pass_count": int(passed_mask.sum()),
        "fail_count": int((~passed_mask).sum()),
        "g3_zero_count": int(zero_mask.sum()),
        "g3_zero_pct": round(float(zero_mask.mean() * 100), 2),
        "mean_g1": round(float(df["G1"].mean()), 2),
        "mean_g2": round(float(df["G2"].mean()), 2),
        "mean_absences": round(float(df["absences"].mean()), 2),
    }


def compute_group_stats(
    df: pd.DataFrame,
    group_col: str,
    target_col: str = "G3",
) -> pd.DataFrame:
    """Compute grouped mean, median, std, count, and pass rate for a feature."""
    grouped = (
        df.groupby(group_col, observed=False)[target_col]
        .agg(count="count", mean="mean", std="std", median="median")
        .reset_index()
    )
    pass_rates = (
        df.assign(_passed=df[target_col] >= PASS_THRESHOLD)
        .groupby(group_col, observed=False)["_passed"]
        .mean()
        .mul(100)
        .reset_index(name="pass_rate_pct")
    )
    merged = grouped.merge(pass_rates, on=group_col)
    for col in ("mean", "std", "median", "pass_rate_pct"):
        merged[col] = merged[col].fillna(0.0).round(2)
    return merged


def compute_correlation_matrix(
    df: pd.DataFrame,
    include_prior_grades: bool = True,
    method: str = "pearson",
) -> pd.DataFrame:
    """Compute numeric correlation matrix with or without G1/G2."""
    cols = [
        c
        for c in NUMERIC_COLUMNS
        if include_prior_grades or c not in ("G1", "G2")
    ]
    return df[cols].corr(method=method).round(3)


def compute_correlation_with_g3(df: pd.DataFrame, feature: str) -> Dict[str, Any]:
    """Compute Pearson and Spearman correlation between a numeric feature and G3."""
    if len(df) < 3 or df[feature].nunique() < 2 or df["G3"].nunique() < 2:
        return {"valid": False, "reason": "Insufficient variance in filtered subset."}
    pr, pp = stats.pearsonr(df[feature], df["G3"])
    sr, sp = stats.spearmanr(df[feature], df["G3"])
    return {
        "valid": True,
        "pearson_r": round(float(pr), 4),
        "pearson_p": float(pp),
        "spearman_rho": round(float(sr), 4),
        "spearman_p": float(sp),
    }


def compute_group_significance(df: pd.DataFrame, group_col: str) -> Dict[str, Any]:
    """Run Mann-Whitney U (2 groups) or Kruskal-Wallis (>=3 groups) on G3."""
    groups = [
        grp["G3"].to_numpy()
        for _, grp in df.groupby(group_col, observed=False)
        if len(grp) > 0
    ]
    if len(groups) < 2:
        return {"valid": False, "test_name": "N/A", "stat": None, "p_value": None}
    if len(groups) == 2:
        stat_val, p_val = stats.mannwhitneyu(groups[0], groups[1], alternative="two-sided")
        return {
            "valid": True,
            "test_name": "Mann-Whitney U",
            "stat": round(float(stat_val), 2),
            "p_value": float(p_val),
        }
    stat_val, p_val = stats.kruskal(*groups)
    return {
        "valid": True,
        "test_name": "Kruskal-Wallis H",
        "stat": round(float(stat_val), 2),
        "p_value": float(p_val),
    }


def get_project_relative_info() -> Dict[str, str]:
    """Return subject display names and project root metadata."""
    return {
        "project_root": str(PROJECT_ROOT),
        "math_label": SUBJECT_LABELS["math"],
        "por_label": SUBJECT_LABELS["por"],
    }
