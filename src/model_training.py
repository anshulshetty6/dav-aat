"""Model training, training-only cross-validation, and model persistence."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from src.config import PROJECT_ROOT
from src.feature_engineering import (
    RANDOM_STATE,
    SubjectSplits,
    build_preprocessor,
    prepare_features_and_targets,
)

MODELS_DIR = PROJECT_ROOT / "models"

SCENARIOS = {
    "early": {"label": "Model A (Early: No G1/G2)", "include_prior_grades": False},
    "midyear": {"label": "Model B (Mid-Year: With G1/G2)", "include_prior_grades": True},
}


@dataclass
class TrainedModelRecord:
    """Container holding a fitted pipeline and training-only CV metadata."""

    subject: str
    task: str
    scenario: str
    scenario_label: str
    include_prior_grades: bool
    model_name: str
    model_slug: str
    pipeline: Pipeline
    best_params: Dict[str, Any]
    cv_primary_mean: float
    cv_primary_std: float
    cv_secondary_mean: float
    cv_secondary_std: float
    model_path: Path


def _regression_specs() -> List[Dict[str, Any]]:
    return [
        {
            "name": "Linear Regression",
            "slug": "linear_regression",
            "estimator": LinearRegression(),
            "param_grid": None,
        },
        {
            "name": "Decision Tree Regressor",
            "slug": "decision_tree_regressor",
            "estimator": DecisionTreeRegressor(random_state=RANDOM_STATE),
            "param_grid": {
                "model__max_depth": [3, 4, 5, 7, None],
                "model__min_samples_leaf": [2, 5, 10],
            },
        },
        {
            "name": "Random Forest Regressor",
            "slug": "random_forest_regressor",
            "estimator": RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            "param_grid": {
                "model__n_estimators": [100, 200],
                "model__max_depth": [5, 8, None],
                "model__min_samples_leaf": [2, 5],
            },
        },
        {
            "name": "Gradient Boosting Regressor",
            "slug": "gradient_boosting_regressor",
            "estimator": GradientBoostingRegressor(random_state=RANDOM_STATE),
            "param_grid": {
                "model__n_estimators": [50, 100, 150],
                "model__learning_rate": [0.05, 0.1],
                "model__max_depth": [2, 3],
            },
        },
    ]


def _classification_specs() -> List[Dict[str, Any]]:
    return [
        {
            "name": "Logistic Regression",
            "slug": "logistic_regression",
            "estimator": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            "param_grid": None,
        },
        {
            "name": "Decision Tree Classifier",
            "slug": "decision_tree_classifier",
            "estimator": DecisionTreeClassifier(random_state=RANDOM_STATE),
            "param_grid": {
                "model__max_depth": [3, 4, 5, 7, None],
                "model__min_samples_leaf": [2, 5, 10],
            },
        },
        {
            "name": "Random Forest Classifier",
            "slug": "random_forest_classifier",
            "estimator": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            "param_grid": {
                "model__n_estimators": [100, 200],
                "model__max_depth": [5, 8, None],
                "model__min_samples_leaf": [2, 5],
            },
        },
    ]


def train_subject_models(splits: SubjectSplits) -> List[TrainedModelRecord]:
    """Train all regression and classification pipelines for a single subject."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    records: List[TrainedModelRecord] = []

    reg_cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cls_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    for scenario_key, scenario_cfg in SCENARIOS.items():
        inc_grades = scenario_cfg["include_prior_grades"]
        scen_label = scenario_cfg["label"]

        # --- Regression Task ---
        X_reg, y_reg = prepare_features_and_targets(
            splits.df, include_prior_grades=inc_grades, task="regression"
        )
        X_reg_train = X_reg.loc[splits.reg_train_idx]
        y_reg_train = y_reg.loc[splits.reg_train_idx]

        for spec in _regression_specs():
            pipe = Pipeline(
                [
                    ("preprocessor", build_preprocessor(inc_grades)),
                    ("model", spec["estimator"]),
                ]
            )
            if spec["param_grid"]:
                search = GridSearchCV(
                    estimator=pipe,
                    param_grid=spec["param_grid"],
                    cv=reg_cv,
                    scoring="neg_root_mean_squared_error",
                    n_jobs=-1,
                    refit=True,
                )
                search.fit(X_reg_train, y_reg_train)
                fitted_pipe = search.best_estimator_
                best_params = search.best_params_
            else:
                fitted_pipe = pipe.fit(X_reg_train, y_reg_train)
                best_params = {}

            # Consistent 5-fold CV estimate strictly on training data
            cv_scores = cross_validate(
                Pipeline(
                    [
                        ("preprocessor", build_preprocessor(inc_grades)),
                        ("model", fitted_pipe.named_steps["model"].__class__(**fitted_pipe.named_steps["model"].get_params())),
                    ]
                ),
                X_reg_train,
                y_reg_train,
                cv=reg_cv,
                scoring={
                    "rmse": "neg_root_mean_squared_error",
                    "r2": "r2",
                },
                n_jobs=-1,
            )
            cv_rmse = -cv_scores["test_rmse"]
            cv_r2 = cv_scores["test_r2"]

            out_path = MODELS_DIR / f"{splits.subject}_reg_{scenario_key}_{spec['slug']}.joblib"
            joblib.dump(fitted_pipe, out_path)

            records.append(
                TrainedModelRecord(
                    subject=splits.subject,
                    task="regression",
                    scenario=scenario_key,
                    scenario_label=scen_label,
                    include_prior_grades=inc_grades,
                    model_name=spec["name"],
                    model_slug=spec["slug"],
                    pipeline=fitted_pipe,
                    best_params=best_params,
                    cv_primary_mean=round(float(np.mean(cv_rmse)), 4),
                    cv_primary_std=round(float(np.std(cv_rmse)), 4),
                    cv_secondary_mean=round(float(np.mean(cv_r2)), 4),
                    cv_secondary_std=round(float(np.std(cv_r2)), 4),
                    model_path=out_path,
                )
            )

        # --- Classification Task (Pass >= 10, Fail < 10) ---
        X_cls, y_cls = prepare_features_and_targets(
            splits.df, include_prior_grades=inc_grades, task="classification"
        )
        X_cls_train = X_cls.loc[splits.cls_train_idx]
        y_cls_train = y_cls.loc[splits.cls_train_idx]

        for spec in _classification_specs():
            pipe = Pipeline(
                [
                    ("preprocessor", build_preprocessor(inc_grades)),
                    ("model", spec["estimator"]),
                ]
            )
            if spec["param_grid"]:
                search = GridSearchCV(
                    estimator=pipe,
                    param_grid=spec["param_grid"],
                    cv=cls_cv,
                    scoring="f1",
                    n_jobs=-1,
                    refit=True,
                )
                search.fit(X_cls_train, y_cls_train)
                fitted_pipe = search.best_estimator_
                best_params = search.best_params_
            else:
                fitted_pipe = pipe.fit(X_cls_train, y_cls_train)
                best_params = {}

            cv_scores = cross_validate(
                Pipeline(
                    [
                        ("preprocessor", build_preprocessor(inc_grades)),
                        ("model", fitted_pipe.named_steps["model"].__class__(**fitted_pipe.named_steps["model"].get_params())),
                    ]
                ),
                X_cls_train,
                y_cls_train,
                cv=cls_cv,
                scoring={"accuracy": "accuracy", "f1": "f1"},
                n_jobs=-1,
            )

            out_path = MODELS_DIR / f"{splits.subject}_cls_{scenario_key}_{spec['slug']}.joblib"
            joblib.dump(fitted_pipe, out_path)

            records.append(
                TrainedModelRecord(
                    subject=splits.subject,
                    task="classification",
                    scenario=scenario_key,
                    scenario_label=scen_label,
                    include_prior_grades=inc_grades,
                    model_name=spec["name"],
                    model_slug=spec["slug"],
                    pipeline=fitted_pipe,
                    best_params=best_params,
                    cv_primary_mean=round(float(np.mean(cv_scores["test_accuracy"])), 4),
                    cv_primary_std=round(float(np.std(cv_scores["test_accuracy"])), 4),
                    cv_secondary_mean=round(float(np.mean(cv_scores["test_f1"])), 4),
                    cv_secondary_std=round(float(np.std(cv_scores["test_f1"])), 4),
                    model_path=out_path,
                )
            )

    return records


def save_model_manifest(records: List[TrainedModelRecord]) -> Path:
    """Save a JSON manifest of all trained models and CV-selected winners."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    manifest_items = []
    for rec in records:
        manifest_items.append(
            {
                "subject": rec.subject,
                "task": rec.task,
                "scenario": rec.scenario,
                "scenario_label": rec.scenario_label,
                "include_prior_grades": rec.include_prior_grades,
                "model_name": rec.model_name,
                "model_slug": rec.model_slug,
                "best_params": rec.best_params,
                "cv_primary_mean": rec.cv_primary_mean,
                "cv_primary_std": rec.cv_primary_std,
                "cv_secondary_mean": rec.cv_secondary_mean,
                "cv_secondary_std": rec.cv_secondary_std,
                "model_path": rec.model_path.relative_to(PROJECT_ROOT).as_posix(),
            }
        )

    # Identify best model strictly by training CV (never test set!)
    best_by_group: Dict[str, Any] = {}
    for subj in sorted({r.subject for r in records}):
        for task in ("regression", "classification"):
            for scen in ("early", "midyear"):
                group = [
                    r for r in records if r.subject == subj and r.task == task and r.scenario == scen
                ]
                if task == "regression":
                    winner = min(group, key=lambda r: r.cv_primary_mean)
                else:
                    winner = max(group, key=lambda r: r.cv_secondary_mean)
                best_by_group[f"{subj}_{task}_{scen}"] = {
                    "model_name": winner.model_name,
                    "model_slug": winner.model_slug,
                    "model_path": winner.model_path.relative_to(PROJECT_ROOT).as_posix(),
                    "selected_by": "lowest_cv_rmse" if task == "regression" else "highest_cv_f1",
                }

    manifest_path = MODELS_DIR / "model_manifest.json"
    manifest_path.write_text(
        json.dumps({"models": manifest_items, "best_cv_selected": best_by_group}, indent=2),
        encoding="utf-8",
    )
    return manifest_path
