"""Model evaluation, feature importance aggregation, visualizations, and ML report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)

from src.config import GRAPHS_DIR, PALETTE, REPORTS_DIR, SUBJECT_LABELS
from src.feature_engineering import (
    SubjectSplits,
    get_feature_lists,
    map_encoded_feature_to_original,
    prepare_features_and_targets,
)
from src.model_training import TrainedModelRecord

sns.set_theme(style="whitegrid", context="notebook")


def _save_fig(fig: plt.Figure, filename: str) -> Path:
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = GRAPHS_DIR / filename
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def _short_model_name(name: str) -> str:
    return (
        name.replace(" Regressor", "")
        .replace(" Classifier", "")
        .replace("Linear Regression", "Linear Reg.")
        .replace("Logistic Regression", "Logistic Reg.")
    )


def evaluate_all_models(
    splits_map: Dict[str, SubjectSplits],
    records: List[TrainedModelRecord],
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, Any]]]:
    """Evaluate all trained pipelines once on their respective held-out 20% test sets."""
    rows: List[Dict[str, Any]] = []
    predictions_store: Dict[str, Dict[str, Any]] = {}

    for rec in records:
        splits = splits_map[rec.subject]
        X, y = prepare_features_and_targets(
            splits.df, include_prior_grades=rec.include_prior_grades, task=rec.task
        )

        if rec.task == "regression":
            X_test = X.loc[splits.reg_test_idx]
            y_test = y.loc[splits.reg_test_idx]
            y_pred = rec.pipeline.predict(X_test)

            mae = float(mean_absolute_error(y_test, y_pred))
            mse = float(mean_squared_error(y_test, y_pred))
            rmse = float(np.sqrt(mse))
            r2 = float(r2_score(y_test, y_pred))

            rows.append(
                {
                    "subject": SUBJECT_LABELS[rec.subject],
                    "subject_key": rec.subject,
                    "task": "Regression",
                    "scenario": rec.scenario,
                    "scenario_label": rec.scenario_label,
                    "model": rec.model_name,
                    "n_train": int(len(splits.reg_train_idx)),
                    "n_test": int(len(splits.reg_test_idx)),
                    "cv_primary_metric": "CV_RMSE",
                    "cv_primary_mean": rec.cv_primary_mean,
                    "cv_primary_std": rec.cv_primary_std,
                    "cv_secondary_metric": "CV_R2",
                    "cv_secondary_mean": rec.cv_secondary_mean,
                    "cv_secondary_std": rec.cv_secondary_std,
                    "mae": round(mae, 4),
                    "mse": round(mse, 4),
                    "rmse": round(rmse, 4),
                    "r2": round(r2, 4),
                    "accuracy": np.nan,
                    "precision": np.nan,
                    "recall": np.nan,
                    "f1": np.nan,
                    "tn": np.nan,
                    "fp": np.nan,
                    "fn": np.nan,
                    "tp": np.nan,
                    "best_params": json.dumps(rec.best_params),
                }
            )
            key = f"{rec.subject}_reg_{rec.scenario}_{rec.model_slug}"
            predictions_store[key] = {
                "record": rec,
                "y_test": y_test.to_numpy(),
                "y_pred": np.asarray(y_pred),
                "mae": mae,
                "rmse": rmse,
                "r2": r2,
            }
        else:
            X_test = X.loc[splits.cls_test_idx]
            y_test = y.loc[splits.cls_test_idx]
            y_pred = rec.pipeline.predict(X_test)

            acc = float(accuracy_score(y_test, y_pred))
            prec = float(precision_score(y_test, y_pred, zero_division=0))
            rec_score = float(recall_score(y_test, y_pred, zero_division=0))
            f1 = float(f1_score(y_test, y_pred, zero_division=0))
            cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
            tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

            rows.append(
                {
                    "subject": SUBJECT_LABELS[rec.subject],
                    "subject_key": rec.subject,
                    "task": "Classification",
                    "scenario": rec.scenario,
                    "scenario_label": rec.scenario_label,
                    "model": rec.model_name,
                    "n_train": int(len(splits.cls_train_idx)),
                    "n_test": int(len(splits.cls_test_idx)),
                    "cv_primary_metric": "CV_Accuracy",
                    "cv_primary_mean": rec.cv_primary_mean,
                    "cv_primary_std": rec.cv_primary_std,
                    "cv_secondary_metric": "CV_F1",
                    "cv_secondary_mean": rec.cv_secondary_mean,
                    "cv_secondary_std": rec.cv_secondary_std,
                    "mae": np.nan,
                    "mse": np.nan,
                    "rmse": np.nan,
                    "r2": np.nan,
                    "accuracy": round(acc, 4),
                    "precision": round(prec, 4),
                    "recall": round(rec_score, 4),
                    "f1": round(f1, 4),
                    "tn": tn,
                    "fp": fp,
                    "fn": fn,
                    "tp": tp,
                    "best_params": json.dumps(rec.best_params),
                }
            )
            key = f"{rec.subject}_cls_{rec.scenario}_{rec.model_slug}"
            predictions_store[key] = {
                "record": rec,
                "y_test": y_test.to_numpy(),
                "y_pred": np.asarray(y_pred),
                "cm": cm,
                "accuracy": acc,
                "f1": f1,
            }

    comparison_df = pd.DataFrame(rows)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False, encoding="utf-8")
    return comparison_df, predictions_store


def compute_aggregated_feature_importances(
    records: List[TrainedModelRecord],
    model_slug: str = "random_forest_regressor",
) -> Dict[str, pd.DataFrame]:
    """Aggregate tree feature importances back to original 30/32 input column names."""
    importances_map: Dict[str, pd.DataFrame] = {}

    for rec in records:
        if rec.model_slug != model_slug:
            continue
        pre = rec.pipeline.named_steps["preprocessor"]
        model = rec.pipeline.named_steps["model"]
        encoded_names = list(pre.get_feature_names_out())

        num_cols, ord_cols, cat_cols = get_feature_lists(rec.include_prior_grades)
        known_features = num_cols + ord_cols + cat_cols

        agg: Dict[str, float] = {}
        for enc_name, imp in zip(encoded_names, model.feature_importances_):
            orig = map_encoded_feature_to_original(enc_name, known_features)
            agg[orig] = agg.get(orig, 0.0) + float(imp)

        imp_df = (
            pd.DataFrame(
                [{"feature": k, "importance": round(v, 5)} for k, v in agg.items()]
            )
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )
        importances_map[f"{rec.subject}_{rec.scenario}"] = imp_df

    return importances_map


def plot_regression_comparison(comparison_df: pd.DataFrame) -> str:
    """Chart 12: Regression test RMSE and R2 comparison across scenarios & subjects."""
    reg_df = comparison_df[comparison_df["task"] == "Regression"].copy()
    reg_df["short_model"] = reg_df["model"].apply(_short_model_name)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), sharex=True)
    subjects = [("math", "Mathematics"), ("por", "Portuguese")]

    for col_idx, (subj_key, subj_label) in enumerate(subjects):
        sub = reg_df[reg_df["subject_key"] == subj_key]

        # Top row: Test RMSE (lower is better)
        ax_rmse = axes[0, col_idx]
        sns.barplot(
            data=sub,
            x="short_model",
            y="rmse",
            hue="scenario_label",
            palette=[PALETTE["amber"], PALETTE["blue"]],
            ax=ax_rmse,
        )
        for container in ax_rmse.containers:
            ax_rmse.bar_label(container, fmt="%.2f", fontsize=8, padding=2)
        ax_rmse.set_title(f"{subj_label}: Test RMSE (Lower = Better)")
        ax_rmse.set_xlabel("")
        ax_rmse.set_ylabel("Test RMSE (G3 Points)" if col_idx == 0 else "")
        ax_rmse.set_ylim(0, max(sub["rmse"]) * 1.22)
        ax_rmse.legend(title="Scenario", fontsize=8)

        # Bottom row: Test R2 (higher is better)
        ax_r2 = axes[1, col_idx]
        sns.barplot(
            data=sub,
            x="short_model",
            y="r2",
            hue="scenario_label",
            palette=[PALETTE["amber"], PALETTE["blue"]],
            ax=ax_r2,
        )
        for container in ax_r2.containers:
            ax_r2.bar_label(container, fmt="%.2f", fontsize=8, padding=2)
        ax_r2.axhline(0, color=PALETTE["navy"], linewidth=0.9)
        ax_r2.set_title(f"{subj_label}: Test R² Score (Higher = Better)")
        ax_r2.set_xlabel("Regression Model")
        ax_r2.set_ylabel("Test R²" if col_idx == 0 else "")
        ax_r2.set_ylim(min(-0.15, float(sub["r2"].min()) - 0.15), 1.05)
        ax_r2.legend(title="Scenario", fontsize=8)

    fig.suptitle(
        "Regression Model Comparison: Model A (Early) vs Model B (Mid-Year)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return _save_fig(fig, "12_regression_model_comparison.png").name


def plot_actual_vs_predicted_and_residuals(
    records: List[TrainedModelRecord],
    predictions_store: Dict[str, Dict[str, Any]],
) -> Tuple[str, str]:
    """Charts 13 & 14: Actual vs Predicted and Residual plots for CV-selected best regressors."""
    # Select best regressor per (subject, scenario) strictly by lowest training CV RMSE
    best_keys: Dict[Tuple[str, str], str] = {}
    for subj in ("math", "por"):
        for scen in ("early", "midyear"):
            candidates = [
                r for r in records if r.subject == subj and r.task == "regression" and r.scenario == scen
            ]
            winner = min(candidates, key=lambda r: r.cv_primary_mean)
            best_keys[(subj, scen)] = f"{subj}_reg_{scen}_{winner.model_slug}"

    # Chart 13: Actual vs Predicted
    fig1, axes1 = plt.subplots(2, 2, figsize=(13, 10))
    for r_idx, subj in enumerate(("math", "por")):
        for c_idx, scen in enumerate(("early", "midyear")):
            ax = axes1[r_idx, c_idx]
            bundle = predictions_store[best_keys[(subj, scen)]]
            rec: TrainedModelRecord = bundle["record"]
            y_t, y_p = bundle["y_test"], bundle["y_pred"]

            color = PALETTE["amber"] if scen == "early" else PALETTE["blue"]
            ax.scatter(y_t, y_p, alpha=0.72, color=color, edgecolor="white", s=48)
            ax.plot([0, 20], [0, 20], linestyle="--", color=PALETTE["navy"], linewidth=1.4, label="Ideal (y = x)")
            ax.set_xlim(-0.5, 20.5)
            ax.set_ylim(-1.0, 21.0)
            ax.set_title(f"{SUBJECT_LABELS[subj]} — {rec.scenario_label}\nBest CV Model: {rec.model_name}")
            ax.set_xlabel("Actual Final Grade (G3)")
            ax.set_ylabel("Predicted Final Grade (G3)" if c_idx == 0 else "")
            ax.text(
                0.04,
                0.86,
                f"Test RMSE = {bundle['rmse']:.2f}\nTest MAE  = {bundle['mae']:.2f}\nTest R²   = {bundle['r2']:.3f}",
                transform=ax.transAxes,
                fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CBD5E1"),
            )
            ax.legend(loc="lower right", fontsize=8)

    fig1.suptitle("Actual vs Predicted Final Grades (G3) — Held-Out 20% Test Sets", fontsize=14, fontweight="bold", y=1.01)
    fig1.tight_layout()
    actual_pred_name = _save_fig(fig1, "13_actual_vs_predicted_grades.png").name

    # Chart 14: Residuals
    fig2, axes2 = plt.subplots(2, 2, figsize=(13, 10))
    for r_idx, subj in enumerate(("math", "por")):
        for c_idx, scen in enumerate(("early", "midyear")):
            ax = axes2[r_idx, c_idx]
            bundle = predictions_store[best_keys[(subj, scen)]]
            rec = bundle["record"]
            y_t, y_p = bundle["y_test"], bundle["y_pred"]
            residuals = y_t - y_p

            color = PALETTE["rose"] if scen == "early" else PALETTE["teal"]
            ax.scatter(y_p, residuals, alpha=0.72, color=color, edgecolor="white", s=48)
            ax.axhline(0, linestyle="--", color=PALETTE["navy"], linewidth=1.4)
            ax.set_title(f"{SUBJECT_LABELS[subj]} — {rec.scenario_label}\nResiduals ({rec.model_name})")
            ax.set_xlabel("Predicted Final Grade (G3)")
            ax.set_ylabel("Residual (Actual - Predicted)" if c_idx == 0 else "")

    fig2.suptitle("Regression Residual Plots — Held-Out 20% Test Sets", fontsize=14, fontweight="bold", y=1.01)
    fig2.tight_layout()
    residuals_name = _save_fig(fig2, "14_regression_residuals.png").name

    return actual_pred_name, residuals_name


def plot_classification_comparison_and_cms(
    comparison_df: pd.DataFrame,
    predictions_store: Dict[str, Dict[str, Any]],
) -> List[str]:
    """Charts 15, 16, 17: Classification metrics comparison + Early/Mid-Year confusion matrices."""
    cls_df = comparison_df[comparison_df["task"] == "Classification"].copy()
    cls_df["short_model"] = cls_df["model"].apply(_short_model_name)

    # Chart 15: Accuracy & F1 grouped bars
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True)
    for col_idx, (subj_key, subj_label) in enumerate([("math", "Mathematics"), ("por", "Portuguese")]):
        sub = cls_df[cls_df["subject_key"] == subj_key]
        for row_idx, (metric_col, metric_title) in enumerate([("accuracy", "Test Accuracy"), ("f1", "Test F1-Score (Pass=1)")]):
            ax = axes[row_idx, col_idx]
            sns.barplot(
                data=sub,
                x="short_model",
                y=metric_col,
                hue="scenario_label",
                palette=[PALETTE["amber"], PALETTE["blue"]],
                ax=ax,
            )
            for container in ax.containers:
                ax.bar_label(container, fmt="%.2f", fontsize=8, padding=2)
            ax.set_ylim(0, 1.26)
            ax.set_title(f"{subj_label}: {metric_title}")
            ax.set_xlabel("Classification Model" if row_idx == 1 else "")
            ax.set_ylabel(metric_title if col_idx == 0 else "")
            ax.legend(title="Scenario", fontsize=8)

    fig.suptitle("Pass/Fail Classification Performance: Early vs Mid-Year", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    cls_comp_name = _save_fig(fig, "15_classification_model_comparison.png").name

    # Charts 16 & 17: Confusion Matrices for Early and Mid-Year
    cm_files = []
    model_order = [
        ("logistic_regression", "Logistic Regression"),
        ("decision_tree_classifier", "Decision Tree"),
        ("random_forest_classifier", "Random Forest"),
    ]
    for scen, fname, scen_title in [
        ("early", "16_classification_confusion_matrices_early.png", "Model A (Early: No G1/G2)"),
        ("midyear", "17_classification_confusion_matrices_midyear.png", "Model B (Mid-Year: With G1/G2)"),
    ]:
        fig_cm, axes_cm = plt.subplots(2, 3, figsize=(14, 8))
        for r_idx, subj in enumerate(("math", "por")):
            for c_idx, (slug, m_label) in enumerate(model_order):
                ax = axes_cm[r_idx, c_idx]
                bundle = predictions_store[f"{subj}_cls_{scen}_{slug}"]
                cm = bundle["cm"]
                sns.heatmap(
                    cm,
                    annot=True,
                    fmt="d",
                    cmap="Blues",
                    cbar=False,
                    xticklabels=["Fail (0)", "Pass (1)"],
                    yticklabels=["Fail (0)", "Pass (1)"],
                    annot_kws={"size": 11, "weight": "bold"},
                    ax=ax,
                )
                ax.set_title(
                    f"{SUBJECT_LABELS[subj]} — {m_label}\nAcc={bundle['accuracy']:.2f}, F1={bundle['f1']:.2f}",
                    fontsize=10,
                )
                ax.set_xlabel("Predicted" if r_idx == 1 else "")
                ax.set_ylabel("Actual" if c_idx == 0 else "")

        fig_cm.suptitle(f"Classification Confusion Matrices — {scen_title}", fontsize=14, fontweight="bold", y=1.01)
        fig_cm.tight_layout()
        cm_files.append(_save_fig(fig_cm, fname).name)

    return [cls_comp_name] + cm_files


def plot_feature_importance_comparison(
    rf_importances: Dict[str, pd.DataFrame],
) -> str:
    """Chart 18: Top 12 aggregated Random Forest feature importances (Early vs Mid-Year)."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for r_idx, subj in enumerate(("math", "por")):
        for c_idx, (scen, scen_title, color) in enumerate(
            [
                ("early", "Model A (Early: No G1/G2)", PALETTE["teal"]),
                ("midyear", "Model B (Mid-Year: With G1/G2)", PALETTE["blue"]),
            ]
        ):
            ax = axes[r_idx, c_idx]
            top_df = rf_importances[f"{subj}_{scen}"].head(12).iloc[::-1]
            ax.barh(top_df["feature"], top_df["importance"], color=color, alpha=0.9)
            for idx_b, (_, row) in enumerate(top_df.iterrows()):
                ax.text(row["importance"] + 0.004, idx_b, f"{row['importance']:.3f}", va="center", fontsize=8)
            ax.set_xlim(0, max(top_df["importance"]) * 1.22)
            ax.set_title(f"{SUBJECT_LABELS[subj]} — {scen_title}")
            ax.set_xlabel("Aggregated Impurity Importance (Random Forest)" if r_idx == 1 else "")

    fig.suptitle(
        "Top 12 Feature Importances: Early vs Mid-Year (Random Forest Regressor)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return _save_fig(fig, "18_feature_importance_early_vs_midyear.png").name


def _df_to_markdown_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def generate_ml_report(
    comparison_df: pd.DataFrame,
    rf_importances: Dict[str, pd.DataFrame],
    gb_importances: Dict[str, pd.DataFrame],
    manifest_path: Path,
    graph_names: List[str],
) -> Path:
    """Write comprehensive factual ML report to outputs/reports/ml_report.md."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "ml_report.md"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    reg_cols = [
        "subject", "scenario_label", "model", "n_train", "n_test",
        "cv_primary_mean", "cv_primary_std", "cv_secondary_mean",
        "mae", "mse", "rmse", "r2",
    ]
    cls_cols = [
        "subject", "scenario_label", "model", "n_train", "n_test",
        "cv_primary_mean", "cv_secondary_mean",
        "accuracy", "precision", "recall", "f1", "tn", "fp", "fn", "tp",
    ]

    reg_table = comparison_df[comparison_df["task"] == "Regression"][reg_cols].rename(
        columns={
            "subject": "Subject",
            "scenario_label": "Scenario",
            "model": "Model",
            "cv_primary_mean": "CV_RMSE",
            "cv_primary_std": "CV_RMSE_SD",
            "cv_secondary_mean": "CV_R2",
            "mae": "Test_MAE",
            "mse": "Test_MSE",
            "rmse": "Test_RMSE",
            "r2": "Test_R2",
        }
    )
    cls_table = comparison_df[comparison_df["task"] == "Classification"][cls_cols].rename(
        columns={
            "subject": "Subject",
            "scenario_label": "Scenario",
            "model": "Model",
            "cv_primary_mean": "CV_Acc",
            "cv_secondary_mean": "CV_F1",
            "accuracy": "Test_Acc",
            "precision": "Test_Prec",
            "recall": "Test_Rec",
            "f1": "Test_F1",
        }
    )

    lines: List[str] = [
        "# Machine Learning Modeling & Evaluation Report (Phase 3)",
        "",
        "**Project:** Student Performance Analysis and Academic Insights Using Data Analytics and Machine Learning  ",
        "**Evaluation Protocol:** 80% Train / 20% Test (`random_state=42`; stratified for classification), 5-Fold Cross-Validation strictly on training data, zero test-set leakage.",
        "",
        "---",
        "",
        "## 1. Leakage Prevention & Preprocessing Pipeline",
        "- Mathematics (`n = 395`: `316` train / `79` test) and Portuguese (`n = 649`: `519` train / `130` test) are modeled strictly separately.",
        "- All preprocessing (`StandardScaler` on numeric/ordinal columns, `OneHotEncoder(handle_unknown='ignore')` on 17 categorical columns) is encapsulated inside scikit-learn `ColumnTransformer` + `Pipeline`, fitted exclusively on training folds.",
        "- `G3` and Pass/Fail targets never enter the feature matrix `X`.",
        "- `G1` and `G2` are excluded from **Model A (Early Prediction)** and included only in **Model B (Mid-Year Prediction)**.",
        "- Hyperparameter tuning (`GridSearchCV`) and winner selection use only 5-fold CV on the 80% training partition; the 20% test set is touched once for final reporting.",
        "",
        "---",
        "",
        "## 2. Regression Results (`G3` Prediction)",
        "",
        _df_to_markdown_table(reg_table),
        "",
        "### Regression Summary Observations",
    ]

    for subj in ("math", "por"):
        label = SUBJECT_LABELS[subj]
        for scen in ("early", "midyear"):
            win_info = manifest["best_cv_selected"][f"{subj}_regression_{scen}"]
            row = comparison_df[
                (comparison_df["subject_key"] == subj)
                & (comparison_df["task"] == "Regression")
                & (comparison_df["scenario"] == scen)
                & (comparison_df["model"] == win_info["model_name"])
            ].iloc[0]
            lines.append(
                f"- **{label} — {row['scenario_label']} (CV Winner: `{win_info['model_name']}`):** "
                f"CV RMSE = `{row['cv_primary_mean']}` ± `{row['cv_primary_std']}`, "
                f"Test MAE = `{row['mae']}`, Test RMSE = `{row['rmse']}`, Test R² = `{row['r2']}`."
            )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Classification Results (`Pass: G3 >= 10` vs `Fail: G3 < 10`)",
        "",
        _df_to_markdown_table(cls_table),
        "",
        "### Classification Summary Observations",
    ])

    for subj in ("math", "por"):
        label = SUBJECT_LABELS[subj]
        for scen in ("early", "midyear"):
            win_info = manifest["best_cv_selected"][f"{subj}_classification_{scen}"]
            row = comparison_df[
                (comparison_df["subject_key"] == subj)
                & (comparison_df["task"] == "Classification")
                & (comparison_df["scenario"] == scen)
                & (comparison_df["model"] == win_info["model_name"])
            ].iloc[0]
            lines.append(
                f"- **{label} — {row['scenario_label']} (CV Winner: `{win_info['model_name']}`):** "
                f"CV F1 = `{row['cv_secondary_mean']}`, Test Accuracy = `{row['accuracy']}`, "
                f"Test Precision = `{row['precision']}`, Test Recall = `{row['recall']}`, Test F1 = `{row['f1']}` "
                f"(TN={int(row['tn'])}, FP={int(row['fp'])}, FN={int(row['fn'])}, TP={int(row['tp'])})."
            )

    lines.extend([
        "",
        "---",
        "",
        "## 4. Feature Importance Analysis (Early vs Mid-Year & Cross-Subject)",
        "",
        "Importances below are aggregated by summing one-hot encoded dummy importances back to the original input attribute.",
        "",
        "### Top 8 Predictors — Random Forest Regressor",
        "",
        "#### Mathematics — Model A (Early: No G1/G2)",
        _df_to_markdown_table(rf_importances["math_early"].head(8)),
        "",
        "#### Mathematics — Model B (Mid-Year: With G1/G2)",
        _df_to_markdown_table(rf_importances["math_midyear"].head(8)),
        "",
        "#### Portuguese — Model A (Early: No G1/G2)",
        _df_to_markdown_table(rf_importances["por_early"].head(8)),
        "",
        "#### Portuguese — Model B (Mid-Year: With G1/G2)",
        _df_to_markdown_table(rf_importances["por_midyear"].head(8)),
        "",
        "### Top 5 Predictors — Gradient Boosting Regressor (Cross-Check)",
        "",
        "#### Mathematics (Early vs Mid-Year)",
        _df_to_markdown_table(gb_importances["math_early"].head(5)),
        "",
        _df_to_markdown_table(gb_importances["math_midyear"].head(5)),
        "",
        "#### Portuguese (Early vs Mid-Year)",
        _df_to_markdown_table(gb_importances["por_early"].head(5)),
        "",
        _df_to_markdown_table(gb_importances["por_midyear"].head(5)),
        "",
        "### Interpretation of Feature Importance & Why G1/G2 Improve Prediction",
        (
            "- **Why G1 and G2 Dramatically Improve Model B:** `G1` and `G2` measure cumulative academic mastery within the same course and school year. "
            f"In Model B, prior grades absorb most split importance (Mathematics top 3: "
            + ", ".join(f"`{r['feature']}` ({r['importance']:.3f})" for _, r in rf_importances["math_midyear"].head(3).iterrows())
            + "; Portuguese top 3: "
            + ", ".join(f"`{r['feature']}` ({r['importance']:.3f})" for _, r in rf_importances["por_midyear"].head(3).iterrows())
            + "), sharply lowering prediction error compared to Model A."
        ),
        (
            "- **Early-Prediction Drivers (Math vs Portuguese):** Excluding `G1` and `G2`, the top 5 Random Forest predictors are — **Mathematics:** "
            + ", ".join(f"`{r['feature']}` ({r['importance']:.3f})" for _, r in rf_importances["math_early"].head(5).iterrows())
            + "; **Portuguese:** "
            + ", ".join(f"`{r['feature']}` ({r['importance']:.3f})" for _, r in rf_importances["por_early"].head(5).iterrows())
            + "."
        ),
        "- **Predictive Importance Is Not Causation:** High importance indicates predictive utility within these observational records, not that changing a single feature in isolation will causally shift grades by that magnitude.",
        "",
        "---",
        "",
        "## 5. Limitations & Dataset Size Considerations",
        "- **Small Test Set Sample Sizes:** An 80/20 split yields `79` test observations in Mathematics and `130` in Portuguese, meaning a few borderline or `G3 = 0` students noticeably influence test RMSE, $R^2$, and classification recall/precision.",
        "- **Early Prediction Ceiling:** Without `G1`/`G2`, student background and self-reported habits carry substantial unmeasured variance (motivation, teacher effects, exam difficulty), limiting Model A $R^2$.",
        "- **Class Imbalance in Classification:** Particularly in Portuguese (`~84.6%` Pass), accuracy can look high even when minority-class (`Fail`) recall is modest; confusion matrices and `TN`/`FP`/`FN`/`TP` counts must be inspected alongside Accuracy.",
        "",
        "---",
        "",
        "## 6. Generated Visualizations",
    ])
    for g in graph_names:
        lines.append(f"- `outputs/graphs/{g}`")

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
