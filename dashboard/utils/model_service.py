"""Manifest-driven .joblib model loading, validation, and inference service."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import dashboard.utils  # noqa: F401 - ensures PROJECT_ROOT is on sys.path
from dashboard.utils.data_service import (
    FEATURE_DESCRIPTIONS,
    assign_grade_band,
    get_datasets,
    get_final_model_summary_df,
    get_model_comparison_df,
)
from src.config import (
    PASS_THRESHOLD,
    PROJECT_ROOT,
    SUBJECT_LABELS,
    VALID_CATEGORIES,
    VALID_NUMERIC_RANGES,
)
from src.feature_engineering import (
    get_feature_lists,
    map_encoded_feature_to_original,
)

MODELS_DIR = PROJECT_ROOT / "models"
MANIFEST_PATH = MODELS_DIR / "model_manifest.json"


@st.cache_data(show_spinner=False)
def get_model_manifest() -> Dict[str, Any]:
    """Load the Phase 3 model manifest without modifying or retraining models."""
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Model manifest not found at {MANIFEST_PATH}")
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner="Loading pre-trained scikit-learn pipeline...")
def load_saved_pipeline(model_path: str) -> Any:
    """Load an existing fitted Pipeline from disk using a project-relative path."""
    full_path = PROJECT_ROOT / model_path
    if not full_path.exists():
        raise FileNotFoundError(f"Trained model artifact missing: {full_path}")
    return joblib.load(full_path)


def list_models_for_selection(
    subject: str,
    task: str,
    scenario: str,
) -> List[Dict[str, Any]]:
    """List saved models for (subject, task, scenario), marking the CV winner."""
    manifest = get_model_manifest()
    winner_key = f"{subject}_{task}_{scenario}"
    winner_slug = manifest["best_cv_selected"][winner_key]["model_slug"]

    entries: List[Dict[str, Any]] = []
    for item in manifest["models"]:
        if (
            item["subject"] == subject
            and item["task"] == task
            and item["scenario"] == scenario
        ):
            enriched = dict(item)
            enriched["is_cv_winner"] = item["model_slug"] == winner_slug
            entries.append(enriched)

    # Put CV-selected winner first
    entries.sort(key=lambda r: (not r["is_cv_winner"], r["model_name"]))
    return entries


def get_model_benchmark_row(
    subject: str,
    task: str,
    scenario: str,
    model_name: str,
) -> Dict[str, Any]:
    """Fetch verified CV & held-out test metrics from Phase 3/4 reports."""
    comp_df = get_model_comparison_df()
    task_title = "Regression" if task == "regression" else "Classification"
    match = comp_df[
        (comp_df["subject_key"] == subject)
        & (comp_df["task"] == task_title)
        & (comp_df["scenario"] == scenario)
        & (comp_df["model"] == model_name)
    ]
    if match.empty:
        return {}
    row = match.iloc[0].to_dict()

    if task == "classification":
        tn = float(row.get("tn", 0) or 0)
        fp = float(row.get("fp", 0) or 0)
        fail_total = tn + fp
        fail_spec = (tn / fail_total) if fail_total > 0 else np.nan
        row["fail_specificity"] = round(float(fail_spec), 4) if not np.isnan(fail_spec) else np.nan
        row["fail_miss_rate_fpr"] = (
            round(float(1.0 - fail_spec), 4) if not np.isnan(fail_spec) else np.nan
        )

    final_df = get_final_model_summary_df()
    final_match = final_df[
        (final_df["subject"] == SUBJECT_LABELS[subject])
        & (final_df["task"] == task_title)
        & (final_df["scenario"] == row["scenario_label"])
        & (final_df["selected_model"] == model_name)
    ]
    row["is_cv_winner"] = not final_match.empty
    if not final_match.empty:
        row["selection_rationale"] = str(final_match.iloc[0]["selection_rationale"])
    return row


def validate_feature_payload(
    payload: Dict[str, Any],
    include_prior_grades: bool,
    pipeline: Any | None = None,
) -> Tuple[bool, List[str], pd.DataFrame]:
    """Validate input features against domain schemas and saved pipeline expectations."""
    num_cols, ord_cols, cat_cols = get_feature_lists(include_prior_grades)
    expected_cols = num_cols + ord_cols + cat_cols
    errors: List[str] = []

    missing_cols = [c for c in expected_cols if c not in payload]
    if missing_cols:
        errors.append(f"Missing required input features: {missing_cols}")

    if pipeline is not None and hasattr(pipeline, "feature_names_in_"):
        pipeline_cols = list(pipeline.feature_names_in_)
        if pipeline_cols != expected_cols:
            errors.append(
                "Input feature schema does not match the saved pipeline's expected columns."
            )

    if errors:
        return False, errors, pd.DataFrame()

    validated_row: Dict[str, Any] = {}
    for col in num_cols + ord_cols:
        val = payload[col]
        if val is None or (isinstance(val, float) and np.isnan(val)):
            errors.append(f"'{col}' cannot be missing.")
            continue
        try:
            int_val = int(val)
            if float(val) != int_val:
                errors.append(f"'{col}' must be an integer value (received {val}).")
                continue
        except (TypeError, ValueError):
            errors.append(f"'{col}' must be a valid integer (received {val!r}).")
            continue

        low, high = VALID_NUMERIC_RANGES[col]
        if not (low <= int_val <= high):
            errors.append(f"'{col}'={int_val} is outside valid UCI range [{low}, {high}].")
            continue
        validated_row[col] = int_val

    for col in cat_cols:
        val = payload[col]
        if val is None:
            errors.append(f"'{col}' cannot be missing.")
            continue
        str_val = str(val).strip()
        allowed = VALID_CATEGORIES[col]
        if str_val not in allowed:
            errors.append(
                f"'{col}'={str_val!r} is invalid. Allowed values: {sorted(allowed)}."
            )
            continue
        validated_row[col] = str_val

    if errors:
        return False, errors, pd.DataFrame()

    input_df = pd.DataFrame([validated_row], columns=expected_cols)
    return True, [], input_df


def run_saved_inference(
    subject: str,
    scenario: str,
    reg_model_slug: str,
    cls_model_slug: str,
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    """Run regression and classification inference using existing saved .joblib pipelines."""
    include_prior = scenario == "midyear"
    reg_options = {
        m["model_slug"]: m for m in list_models_for_selection(subject, "regression", scenario)
    }
    cls_options = {
        m["model_slug"]: m for m in list_models_for_selection(subject, "classification", scenario)
    }

    if reg_model_slug not in reg_options:
        raise ValueError(f"Unknown regression model '{reg_model_slug}' for {subject}/{scenario}.")
    if cls_model_slug not in cls_options:
        raise ValueError(f"Unknown classification model '{cls_model_slug}' for {subject}/{scenario}.")

    reg_meta = reg_options[reg_model_slug]
    cls_meta = cls_options[cls_model_slug]

    reg_pipe = load_saved_pipeline(reg_meta["model_path"])
    cls_pipe = load_saved_pipeline(cls_meta["model_path"])

    ok_reg, errs_reg, X_reg = validate_feature_payload(payload, include_prior, reg_pipe)
    ok_cls, errs_cls, X_cls = validate_feature_payload(payload, include_prior, cls_pipe)
    all_errors = sorted(set(errs_reg + errs_cls))
    if not (ok_reg and ok_cls):
        return {"ok": False, "errors": all_errors}

    raw_g3 = float(reg_pipe.predict(X_reg)[0])
    clipped_g3 = float(np.clip(raw_g3, 0.0, 20.0))

    cls_pred = int(cls_pipe.predict(X_cls)[0])
    prob_pass = None
    prob_fail = None
    if hasattr(cls_pipe, "predict_proba"):
        probs = cls_pipe.predict_proba(X_cls)[0]
        classes = list(cls_pipe.classes_)
        if 1 in classes:
            prob_pass = float(probs[classes.index(1)])
        if 0 in classes:
            prob_fail = float(probs[classes.index(0)])

    reg_bench = get_model_benchmark_row(subject, "regression", scenario, reg_meta["model_name"])
    cls_bench = get_model_benchmark_row(subject, "classification", scenario, cls_meta["model_name"])

    return {
        "ok": True,
        "errors": [],
        "raw_predicted_g3": round(raw_g3, 2),
        "predicted_g3": round(clipped_g3, 2),
        "was_clipped": raw_g3 < 0.0 or raw_g3 > 20.0,
        "predicted_band": assign_grade_band(int(round(clipped_g3))),
        "predicted_pass_from_g3": clipped_g3 >= PASS_THRESHOLD,
        "cls_predicted_class": cls_pred,
        "cls_predicted_label": "Pass (G3 >= 10)" if cls_pred == 1 else "Fail (G3 < 10)",
        "prob_pass": round(prob_pass, 4) if prob_pass is not None else None,
        "prob_fail": round(prob_fail, 4) if prob_fail is not None else None,
        "reg_meta": reg_meta,
        "cls_meta": cls_meta,
        "reg_bench": reg_bench,
        "cls_bench": cls_bench,
    }


@st.cache_data(show_spinner=False)
def get_aggregated_feature_importances(
    subject: str,
    task: str,
    scenario: str,
    model_slug: str,
) -> pd.DataFrame:
    """Extract aggregated original-feature importances from a saved pipeline."""
    options = {m["model_slug"]: m for m in list_models_for_selection(subject, task, scenario)}
    if model_slug not in options:
        return pd.DataFrame()

    meta = options[model_slug]
    pipe = load_saved_pipeline(meta["model_path"])
    preprocessor = pipe.named_steps["preprocessor"]
    estimator = pipe.named_steps["model"]

    encoded_names = list(preprocessor.get_feature_names_out())
    num_cols, ord_cols, cat_cols = get_feature_lists(bool(meta["include_prior_grades"]))
    known_features = num_cols + ord_cols + cat_cols

    if hasattr(estimator, "feature_importances_"):
        raw_weights = np.asarray(estimator.feature_importances_, dtype=float)
        metric_kind = "Split Importance"
    elif hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_, dtype=float).ravel()
        abs_coef = np.abs(coef)
        total = abs_coef.sum()
        raw_weights = abs_coef / total if total > 0 else abs_coef
        metric_kind = "Normalized |Coefficient|"
    else:
        return pd.DataFrame()

    agg: Dict[str, float] = {}
    for enc_name, weight in zip(encoded_names, raw_weights):
        orig = map_encoded_feature_to_original(enc_name, known_features)
        agg[orig] = agg.get(orig, 0.0) + float(weight)

    df = pd.DataFrame(
        [
            {
                "feature": feat,
                "importance": round(val, 4),
                "importance_pct": round(val * 100, 2),
                "metric_kind": metric_kind,
                "description": FEATURE_DESCRIPTIONS.get(feat, feat),
            }
            for feat, val in agg.items()
        ]
    ).sort_values("importance", ascending=False)
    return df.reset_index(drop=True)


@st.cache_data(show_spinner=False)
def get_sample_student_profiles(subject: str) -> Dict[str, Dict[str, Any]]:
    """Select 3 real non-target profiles from processed data for quick interactive testing."""
    datasets = get_datasets()
    df = datasets[subject]
    num_cols, ord_cols, cat_cols = get_feature_lists(include_prior_grades=True)
    feature_cols = num_cols + ord_cols + cat_cols

    high_row = df[df["G3"] >= 16].iloc[0]
    border_row = df[(df["G3"] >= 9) & (df["G3"] <= 11)].iloc[0]
    risk_row = df[(df["G3"] > 0) & (df["G3"] <= 7) & (df["failures"] >= 1)].iloc[0]

    def _to_dict(row: pd.Series) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for c in feature_cols:
            val = row[c]
            out[c] = int(val) if c in num_cols + ord_cols else str(val)
        return out

    return {
        "High-Performing Student": _to_dict(high_row),
        "Borderline Student": _to_dict(border_row),
        "At-Risk Student (Prior Failures)": _to_dict(risk_row),
    }
