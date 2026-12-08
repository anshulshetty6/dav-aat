"""Data quality auditing, IQR outlier diagnostics, and cleaning utilities."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.config import (
    CATEGORICAL_COLUMNS,
    CLEAN_FILES,
    NUMERIC_COLUMNS,
    PROCESSED_DATA_DIR,
    VALID_CATEGORIES,
    VALID_NUMERIC_RANGES,
)


def audit_dataset(df: pd.DataFrame, subject_label: str) -> Dict[str, Any]:
    """Run a comprehensive data quality and schema audit on a dataset."""
    missing_by_col = df.isna().sum()
    exact_duplicates = int(df.duplicated().sum())

    profile_cols = [c for c in df.columns if c not in ("absences", "G1", "G2", "G3")]
    near_duplicates = int(df.duplicated(subset=profile_cols).sum())

    invalid_categories: Dict[str, List[str]] = {}
    for col in CATEGORICAL_COLUMNS:
        observed = set(df[col].dropna().astype(str).unique())
        unexpected = sorted(observed - VALID_CATEGORIES[col])
        if unexpected:
            invalid_categories[col] = unexpected

    out_of_range_numeric: Dict[str, Dict[str, int]] = {}
    for col in NUMERIC_COLUMNS:
        low, high = VALID_NUMERIC_RANGES[col]
        below = int((df[col] < low).sum())
        above = int((df[col] > high).sum())
        if below or above:
            out_of_range_numeric[col] = {"below_min": below, "above_max": above}

    desc = df[NUMERIC_COLUMNS].describe().T
    desc["median"] = df[NUMERIC_COLUMNS].median()
    desc["skewness"] = df[NUMERIC_COLUMNS].skew()

    return {
        "subject": subject_label,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "total_missing": int(missing_by_col.sum()),
        "missing_by_col": missing_by_col[missing_by_col > 0].to_dict(),
        "exact_duplicates": exact_duplicates,
        "near_duplicates_29cols": near_duplicates,
        "invalid_categories": invalid_categories,
        "out_of_range_numeric": out_of_range_numeric,
        "numeric_summary": desc,
        "g3_zero_count": int((df["G3"] == 0).sum()),
        "g3_zero_pct": round(float((df["G3"] == 0).mean() * 100), 2),
    }


def analyze_outliers_iqr(df: pd.DataFrame) -> pd.DataFrame:
    """Compute IQR and |Z| > 3 outlier statistics for all numeric columns."""
    records = []
    n_rows = len(df)

    for col in NUMERIC_COLUMNS:
        series = df[col].astype(float)
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        low_mask = series < lower
        high_mask = series > upper
        iqr_mask = low_mask | high_mask

        std = float(series.std(ddof=1))
        if std > 0:
            z_scores = (series - float(series.mean())) / std
            z_outliers = int((z_scores.abs() > 3).sum())
        else:
            z_outliers = 0

        records.append(
            {
                "column": col,
                "min": int(series.min()),
                "q1": round(q1, 2),
                "median": round(float(series.median()), 2),
                "q3": round(q3, 2),
                "max": int(series.max()),
                "iqr": round(iqr, 2),
                "lower_bound": round(lower, 2),
                "upper_bound": round(upper, 2),
                "iqr_low_count": int(low_mask.sum()),
                "iqr_high_count": int(high_mask.sum()),
                "iqr_total_count": int(iqr_mask.sum()),
                "iqr_outlier_pct": round(float(iqr_mask.sum() / n_rows * 100), 2),
                "zscore_gt3_count": z_outliers,
            }
        )

    return pd.DataFrame(records)


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize types and whitespace without dropping genuine observations."""
    cleaned = df.copy()

    for col in CATEGORICAL_COLUMNS:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    for col in NUMERIC_COLUMNS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="raise").astype("int64")

    return cleaned


def save_cleaned_datasets(
    datasets: Dict[str, pd.DataFrame],
) -> Dict[str, pd.DataFrame]:
    """Clean and export separate Mathematics and Portuguese CSVs to data/processed/."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    cleaned_map: Dict[str, pd.DataFrame] = {}

    for subject, df in datasets.items():
        cleaned = clean_dataset(df)
        out_path = CLEAN_FILES[subject]
        cleaned.to_csv(out_path, index=False, encoding="utf-8")
        cleaned_map[subject] = cleaned

    return cleaned_map
