"""Feature engineering, leakage-safe preprocessing pipelines, and train/test splitting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_COLUMNS, CLEAN_FILES, PASS_THRESHOLD

# Explicit feature groups (excluding target G3 and prior-term grades G1, G2)
CONTINUOUS_NUMERIC_FEATURES: List[str] = ["age", "failures", "absences"]

ORDINAL_FEATURES: List[str] = [
    "Medu",
    "Fedu",
    "traveltime",
    "studytime",
    "famrel",
    "freetime",
    "goout",
    "Dalc",
    "Walc",
    "health",
]

NOMINAL_CATEGORICAL_FEATURES: List[str] = list(CATEGORICAL_COLUMNS)

PRIOR_GRADE_FEATURES: List[str] = ["G1", "G2"]

RANDOM_STATE = 42
TEST_SIZE = 0.20


@dataclass(frozen=True)
class SubjectSplits:
    """Identical train/test indices per task so models compare fairly."""

    subject: str
    df: pd.DataFrame
    reg_train_idx: pd.Index
    reg_test_idx: pd.Index
    cls_train_idx: pd.Index
    cls_test_idx: pd.Index


def load_clean_datasets() -> Dict[str, pd.DataFrame]:
    """Load processed Mathematics and Portuguese datasets separately."""
    datasets: Dict[str, pd.DataFrame] = {}
    for subject, path in CLEAN_FILES.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Cleaned dataset missing at {path}. Run Phase 2 pipeline first."
            )
        datasets[subject] = pd.read_csv(path)
    return datasets


def get_feature_lists(include_prior_grades: bool) -> Tuple[List[str], List[str], List[str]]:
    """Return (numeric_features, ordinal_features, categorical_features) for a scenario."""
    numeric_cols = list(CONTINUOUS_NUMERIC_FEATURES)
    if include_prior_grades:
        numeric_cols = numeric_cols + list(PRIOR_GRADE_FEATURES)
    return numeric_cols, list(ORDINAL_FEATURES), list(NOMINAL_CATEGORICAL_FEATURES)


def prepare_features_and_targets(
    df: pd.DataFrame,
    include_prior_grades: bool,
    task: str,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Extract leakage-free feature matrix X and target y.

    Never includes G3 (or Pass/Fail derived from G3) in X.
    Excludes G1 and G2 whenever ``include_prior_grades`` is False.
    """
    num_cols, ord_cols, cat_cols = get_feature_lists(include_prior_grades)
    feature_cols = num_cols + ord_cols + cat_cols

    # Defensive leakage guard
    forbidden = {"G3"} if include_prior_grades else {"G1", "G2", "G3"}
    overlap = forbidden.intersection(feature_cols)
    if overlap:
        raise ValueError(f"Data leakage detected in feature columns: {overlap}")

    X = df[feature_cols].copy()

    if task == "regression":
        y = df["G3"].astype("int64").copy()
    elif task == "classification":
        y = (df["G3"] >= PASS_THRESHOLD).astype("int64").copy()
    else:
        raise ValueError(f"Unsupported task '{task}'. Use 'regression' or 'classification'.")

    return X, y


def create_subject_splits(subject: str, df: pd.DataFrame) -> SubjectSplits:
    """Create fixed 80/20 splits (random_state=42) for regression and stratified classification."""
    reg_train_idx, reg_test_idx = train_test_split(
        df.index,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        shuffle=True,
    )

    y_cls = (df["G3"] >= PASS_THRESHOLD).astype("int64")
    cls_train_idx, cls_test_idx = train_test_split(
        df.index,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_cls,
    )

    return SubjectSplits(
        subject=subject,
        df=df,
        reg_train_idx=reg_train_idx,
        reg_test_idx=reg_test_idx,
        cls_train_idx=cls_train_idx,
        cls_test_idx=cls_test_idx,
    )


def build_preprocessor(include_prior_grades: bool) -> ColumnTransformer:
    """Build an unfitted ColumnTransformer for numeric, ordinal, and categorical features."""
    num_cols, ord_cols, cat_cols = get_feature_lists(include_prior_grades)
    scaled_cols = num_cols + ord_cols

    return ColumnTransformer(
        transformers=[
            ("num_ord", StandardScaler(), scaled_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def map_encoded_feature_to_original(encoded_name: str, known_features: List[str]) -> str:
    """Map a ColumnTransformer output feature name back to its original column name."""
    if encoded_name.startswith("num_ord__"):
        return encoded_name[len("num_ord__"):]
    if encoded_name.startswith("cat__"):
        remainder = encoded_name[len("cat__"):]
        # Match longest known categorical feature prefix followed by '_'
        for feat in sorted(known_features, key=len, reverse=True):
            if remainder == feat or remainder.startswith(f"{feat}_"):
                return feat
    return encoded_name
