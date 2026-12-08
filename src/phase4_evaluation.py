"""Phase 4: Comprehensive evaluation, error analysis, and insights from saved models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import GRAPHS_DIR, PALETTE, PROJECT_ROOT, REPORTS_DIR, SUBJECT_LABELS
from src.feature_engineering import (
    create_subject_splits,
    get_feature_lists,
    load_clean_datasets,
    map_encoded_feature_to_original,
    prepare_features_and_targets,
)

MODELS_DIR = PROJECT_ROOT / "models"

sns.set_theme(style="whitegrid", context="notebook")


def _save_fig(fig: plt.Figure, filename: str) -> Path:
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = GRAPHS_DIR / filename
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def _df_to_markdown_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def _grade_band(g3: int) -> str:
    if g3 == 0:
        return "Zero (0)"
    if g3 < 10:
        return "Fail (1-9)"
    if g3 <= 14:
        return "Pass (10-14)"
    return "High (15-20)"


BAND_ORDER = ["Zero (0)", "Fail (1-9)", "Pass (10-14)", "High (15-20)"]


def load_saved_artifacts() -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, Any]]:
    """Load existing model_comparison.csv, model_manifest.json, and all saved pipelines."""
    comp_path = REPORTS_DIR / "model_comparison.csv"
    manifest_path = MODELS_DIR / "model_manifest.json"
    if not comp_path.exists() or not manifest_path.exists():
        raise FileNotFoundError("Phase 3 outputs missing. Run Phase 3 before Phase 4.")

    comp_df = pd.read_csv(comp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    pipelines: Dict[str, Any] = {}
    for item in manifest["models"]:
        model_file = PROJECT_ROOT / item["model_path"]
        key = f"{item['subject']}_{item['task']}_{item['scenario']}_{item['model_slug']}"
        pipelines[key] = joblib.load(model_file)

    return comp_df, manifest, pipelines


def analyze_regression_errors(
    datasets: Dict[str, pd.DataFrame],
    manifest: Dict[str, Any],
    pipelines: Dict[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute test-set residuals and performance-band errors for CV-selected regressors."""
    splits_map = {s: create_subject_splits(s, df) for s, df in datasets.items()}
    residual_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    for subj in ("math", "por"):
        splits = splits_map[subj]
        for scen, scen_label, inc_grades in [
            ("early", "Model A (Early: No G1/G2)", False),
            ("midyear", "Model B (Mid-Year: With G1/G2)", True),
        ]:
            win = manifest["best_cv_selected"][f"{subj}_regression_{scen}"]
            pipe = pipelines[f"{subj}_regression_{scen}_{win['model_slug']}"]
            X, y = prepare_features_and_targets(splits.df, inc_grades, "regression")
            X_test = X.loc[splits.reg_test_idx]
            y_test = y.loc[splits.reg_test_idx]
            y_pred = pipe.predict(X_test)
            residuals = y_test.to_numpy() - y_pred

            # Overall and G3>0 sensitivity check
            nz_mask = y_test.to_numpy() > 0
            rmse_all = float(np.sqrt(np.mean(residuals ** 2)))
            rmse_nz = float(np.sqrt(np.mean(residuals[nz_mask] ** 2)))
            mae_all = float(np.mean(np.abs(residuals)))
            mae_nz = float(np.mean(np.abs(residuals[nz_mask])))

            summary_rows.append(
                {
                    "subject": SUBJECT_LABELS[subj],
                    "subject_key": subj,
                    "scenario": scen,
                    "scenario_label": scen_label,
                    "cv_winner": win["model_name"],
                    "n_test": int(len(y_test)),
                    "n_g3_zero": int((~nz_mask).sum()),
                    "mean_residual": round(float(np.mean(residuals)), 3),
                    "median_residual": round(float(np.median(residuals)), 3),
                    "std_residual": round(float(np.std(residuals, ddof=1)), 3),
                    "min_residual_overpred": round(float(np.min(residuals)), 3),
                    "max_residual_underpred": round(float(np.max(residuals)), 3),
                    "pct_overpredicted": round(float((residuals < 0).mean() * 100), 1),
                    "pct_underpredicted": round(float((residuals > 0).mean() * 100), 1),
                    "mae_all": round(mae_all, 3),
                    "mae_excl_g3_zero": round(mae_nz, 3),
                    "rmse_all": round(rmse_all, 3),
                    "rmse_excl_g3_zero": round(rmse_nz, 3),
                }
            )

            for idx_val, actual, pred, res in zip(
                y_test.index, y_test.to_numpy(), y_pred, residuals
            ):
                row_src = splits.df.loc[idx_val]
                residual_rows.append(
                    {
                        "subject": SUBJECT_LABELS[subj],
                        "subject_key": subj,
                        "scenario": scen,
                        "scenario_label": scen_label,
                        "model": win["model_name"],
                        "row_index": int(idx_val),
                        "G1": int(row_src["G1"]),
                        "G2": int(row_src["G2"]),
                        "failures": int(row_src["failures"]),
                        "absences": int(row_src["absences"]),
                        "actual_G3": int(actual),
                        "predicted_G3": round(float(pred), 2),
                        "residual": round(float(res), 2),
                        "abs_error": round(float(abs(res)), 2),
                        "band": _grade_band(int(actual)),
                    }
                )

    residuals_df = pd.DataFrame(residual_rows)
    band_df = (
        residuals_df.groupby(["subject", "subject_key", "scenario", "scenario_label", "band"], observed=False)
        .agg(
            n=("actual_G3", "count"),
            mean_actual=("actual_G3", "mean"),
            mean_pred=("predicted_G3", "mean"),
            mean_bias=("residual", "mean"),
            mae=("abs_error", "mean"),
            rmse=("residual", lambda s: float(np.sqrt(np.mean(np.square(s))))),
        )
        .reset_index()
    )
    for c in ("mean_actual", "mean_pred", "mean_bias", "mae", "rmse"):
        band_df[c] = band_df[c].round(3)

    return residuals_df, band_df, pd.DataFrame(summary_rows)


def analyze_classification_details(comp_df: pd.DataFrame) -> pd.DataFrame:
    """Compute specificity, Fail FNR/miss-rate, Pass FNR, Fail F1, and majority baselines."""
    cls_df = comp_df[comp_df["task"] == "Classification"].copy()
    records = []

    for _, r in cls_df.iterrows():
        tn, fp, fn, tp = int(r["tn"]), int(r["fp"]), int(r["fn"]), int(r["tp"])
        total = tn + fp + fn + tp
        actual_fail = tn + fp
        actual_pass = tp + fn
        majority_baseline = max(actual_fail, actual_pass) / total

        specificity_fail_recall = tn / actual_fail if actual_fail else 0.0
        fail_miss_rate_fpr = fp / actual_fail if actual_fail else 0.0
        pass_fnr = fn / actual_pass if actual_pass else 0.0
        fail_precision = tn / (tn + fn) if (tn + fn) else 0.0
        fail_f1 = (
            2 * fail_precision * specificity_fail_recall / (fail_precision + specificity_fail_recall)
            if (fail_precision + specificity_fail_recall)
            else 0.0
        )

        records.append(
            {
                "subject": r["subject"],
                "subject_key": r["subject_key"],
                "scenario": r["scenario"],
                "scenario_label": r["scenario_label"],
                "model": r["model"],
                "cv_acc": round(float(r["cv_primary_mean"]), 4),
                "cv_f1": round(float(r["cv_secondary_mean"]), 4),
                "test_acc": round(float(r["accuracy"]), 4),
                "majority_baseline": round(majority_baseline, 4),
                "acc_vs_baseline": round(float(r["accuracy"]) - majority_baseline, 4),
                "pass_precision": round(float(r["precision"]), 4),
                "pass_recall": round(float(r["recall"]), 4),
                "pass_f1": round(float(r["f1"]), 4),
                "fail_specificity": round(specificity_fail_recall, 4),
                "fail_miss_rate_fpr": round(fail_miss_rate_fpr, 4),
                "pass_fnr": round(pass_fnr, 4),
                "fail_f1": round(fail_f1, 4),
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
            }
        )

    return pd.DataFrame(records)


def extract_feature_importances_from_saved(
    manifest: Dict[str, Any],
    pipelines: Dict[str, Any],
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """Extract aggregated feature importances from saved RF & GB models without retraining."""
    imp_map: Dict[str, pd.DataFrame] = {}
    shift_rows: List[Dict[str, Any]] = []

    for item in manifest["models"]:
        if item["model_slug"] not in ("random_forest_regressor", "gradient_boosting_regressor"):
            continue
        key = f"{item['subject']}_{item['task']}_{item['scenario']}_{item['model_slug']}"
        pipe = pipelines[key]
        pre = pipe.named_steps["preprocessor"]
        model = pipe.named_steps["model"]
        enc_names = list(pre.get_feature_names_out())

        num_cols, ord_cols, cat_cols = get_feature_lists(item["include_prior_grades"])
        known = num_cols + ord_cols + cat_cols
        agg: Dict[str, float] = {}
        for enc_name, imp in zip(enc_names, model.feature_importances_):
            orig = map_encoded_feature_to_original(enc_name, known)
            agg[orig] = agg.get(orig, 0.0) + float(imp)

        df_imp = (
            pd.DataFrame([{"feature": k, "importance": round(v, 5)} for k, v in agg.items()])
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )
        imp_map[f"{item['subject']}_{item['scenario']}_{item['model_slug']}"] = df_imp

        if item["model_slug"] == "random_forest_regressor" and item["scenario"] == "midyear":
            g1_imp = float(agg.get("G1", 0.0))
            g2_imp = float(agg.get("G2", 0.0))
            shift_rows.append(
                {
                    "subject": SUBJECT_LABELS[item["subject"]],
                    "g2_importance": round(g2_imp, 4),
                    "g1_importance": round(g1_imp, 4),
                    "prior_grades_combined": round(g1_imp + g2_imp, 4),
                    "all_other_features": round(1.0 - (g1_imp + g2_imp), 4),
                }
            )

    return imp_map, pd.DataFrame(shift_rows)


def build_final_model_summary(
    comp_df: pd.DataFrame,
    manifest: Dict[str, Any],
    cls_details_df: pd.DataFrame,
) -> pd.DataFrame:
    """Create outputs/reports/final_model_summary.csv with CV-selected winners and rationales."""
    rationales = {
        "math_regression_early": "Selected by lowest training 5-fold CV RMSE (3.9318 vs RF 3.9360); handles non-linear interactions without G1/G2. On the 79-row test set, RF scored slightly lower RMSE (3.8006 vs 4.0246), illustrating small-sample variance.",
        "math_regression_midyear": "Selected by lowest training 5-fold CV RMSE (1.5007) and highest CV R² (0.8898); captures non-linear G2/G1 and absence effects. Test R²=0.8043 (GB achieved 0.8149 on test).",
        "por_regression_early": "Selected by lowest training 5-fold CV RMSE (2.6567) and highest CV R² (0.3064); best generalization on both CV and held-out test (RMSE=2.7768, R²=0.2093).",
        "por_regression_midyear": "Selected by lowest training 5-fold CV RMSE (1.2653) and highest CV R² (0.8414); achieves strong test generalization (MAE=0.7262, RMSE=1.2326, R²=0.8442).",
        "math_classification_early": "Selected by highest training 5-fold CV F1 (0.8159) and CV Accuracy (0.7089); maximizes Pass recall (0.9245) but exhibits low Fail specificity (0.1154) due to absence of G1/G2.",
        "math_classification_midyear": "Selected by highest training 5-fold CV F1 (0.9506) and lowest CV variance (SD=0.0048); delivers best test Accuracy (0.8861), F1 (0.9126), and Fail specificity (0.8846).",
        "por_classification_early": "Selected by highest training 5-fold CV F1 (0.9259) and CV Accuracy (0.8728); however, test Accuracy (0.7769) sits below the 84.62% majority baseline with weak Fail specificity (0.2000).",
        "por_classification_midyear": "Selected by highest training 5-fold CV F1 (0.9621) and CV Accuracy (0.9345); achieves strong test Accuracy (0.9077) and F1 (0.9459), though pruned Decision Tree scored higher on the 130-row test set (0.9308).",
    }

    rows = []
    for subj in ("math", "por"):
        for task in ("regression", "classification"):
            for scen in ("early", "midyear"):
                key = f"{subj}_{task}_{scen}"
                win = manifest["best_cv_selected"][key]
                task_title = "Regression" if task == "regression" else "Classification"
                match = comp_df[
                    (comp_df["subject_key"] == subj)
                    & (comp_df["task"] == task_title)
                    & (comp_df["scenario"] == scen)
                    & (comp_df["model"] == win["model_name"])
                ].iloc[0]

                extra = {}
                if task == "classification":
                    cd = cls_details_df[
                        (cls_details_df["subject_key"] == subj)
                        & (cls_details_df["scenario"] == scen)
                        & (cls_details_df["model"] == win["model_name"])
                    ].iloc[0]
                    extra = {
                        "fail_specificity": cd["fail_specificity"],
                        "fail_miss_rate_fpr": cd["fail_miss_rate_fpr"],
                        "majority_baseline": cd["majority_baseline"],
                    }
                else:
                    extra = {
                        "fail_specificity": np.nan,
                        "fail_miss_rate_fpr": np.nan,
                        "majority_baseline": np.nan,
                    }

                rows.append(
                    {
                        "subject": SUBJECT_LABELS[subj],
                        "task": task_title,
                        "scenario": match["scenario_label"],
                        "selected_model": win["model_name"],
                        "selection_criterion": win["selected_by"],
                        "model_artifact": win["model_path"],
                        "cv_primary_metric": match["cv_primary_metric"],
                        "cv_primary_mean": match["cv_primary_mean"],
                        "cv_primary_std": match["cv_primary_std"],
                        "cv_secondary_metric": match["cv_secondary_metric"],
                        "cv_secondary_mean": match["cv_secondary_mean"],
                        "test_mae": match["mae"],
                        "test_rmse": match["rmse"],
                        "test_r2": match["r2"],
                        "test_accuracy": match["accuracy"],
                        "test_precision": match["precision"],
                        "test_recall": match["recall"],
                        "test_f1": match["f1"],
                        **extra,
                        "selection_rationale": rationales[key],
                    }
                )

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(REPORTS_DIR / "final_model_summary.csv", index=False, encoding="utf-8")
    return summary_df


def plot_cv_vs_test(comp_df: pd.DataFrame) -> str:
    """Chart 19: Training CV (with SD) vs Held-Out Test performance."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    short = lambda s: s.replace(" Regressor", "").replace(" Classifier", "").replace("Linear Regression", "Linear").replace("Logistic Regression", "Logistic")

    # Top row: Regression RMSE (Math, Por)
    reg = comp_df[comp_df["task"] == "Regression"].copy()
    reg["label"] = reg["scenario"].str.upper() + "\n" + reg["model"].apply(short)
    for c_idx, subj in enumerate(("math", "por")):
        ax = axes[0, c_idx]
        sub = reg[reg["subject_key"] == subj].reset_index(drop=True)
        x = np.arange(len(sub))
        w = 0.38
        ax.bar(x - w / 2, sub["cv_primary_mean"], w, yerr=sub["cv_primary_std"], capsize=3, color=PALETTE["sky"], label="5-Fold Train CV RMSE (±SD)")
        ax.bar(x + w / 2, sub["rmse"], w, color=PALETTE["navy"], label="Held-Out Test RMSE")
        ax.axvline(3.5, color=PALETTE["slate"], linestyle="--", linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels(sub["label"], fontsize=7.5, rotation=20, ha="right")
        ax.set_title(f"{SUBJECT_LABELS[subj]} Regression: Train CV vs Test RMSE")
        ax.set_ylabel("RMSE (Lower = Better)" if c_idx == 0 else "")
        ax.legend(fontsize=8)

    # Bottom row: Classification F1 (Math, Por)
    cls = comp_df[comp_df["task"] == "Classification"].copy()
    cls["label"] = cls["scenario"].str.upper() + "\n" + cls["model"].apply(short)
    for c_idx, subj in enumerate(("math", "por")):
        ax = axes[1, c_idx]
        sub = cls[cls["subject_key"] == subj].reset_index(drop=True)
        x = np.arange(len(sub))
        w = 0.38
        ax.bar(x - w / 2, sub["cv_secondary_mean"], w, yerr=sub["cv_secondary_std"], capsize=3, color=PALETTE["teal"], label="5-Fold Train CV F1 (±SD)")
        ax.bar(x + w / 2, sub["f1"], w, color=PALETTE["blue"], label="Held-Out Test F1")
        ax.axvline(2.5, color=PALETTE["slate"], linestyle="--", linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels(sub["label"], fontsize=8, rotation=15, ha="right")
        ax.set_ylim(0, 1.15)
        ax.set_title(f"{SUBJECT_LABELS[subj]} Classification: Train CV vs Test F1")
        ax.set_ylabel("F1-Score (Higher = Better)" if c_idx == 0 else "")
        ax.legend(loc="lower right", fontsize=8)

    fig.suptitle("Training Cross-Validation vs Held-Out Test Generalization", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    return _save_fig(fig, "19_cv_vs_test_generalization.png").name


def plot_error_by_band(residuals_df: pd.DataFrame) -> str:
    """Chart 20: Residual distributions across performance tiers (Zero, Fail, Pass, High)."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), sharey=True)
    for r_idx, subj in enumerate(("math", "por")):
        for c_idx, (scen, scen_title, color) in enumerate(
            [
                ("early", "Model A (Early CV Winner)", PALETTE["amber"]),
                ("midyear", "Model B (Mid-Year CV Winner)", PALETTE["blue"]),
            ]
        ):
            ax = axes[r_idx, c_idx]
            sub = residuals_df[(residuals_df["subject_key"] == subj) & (residuals_df["scenario"] == scen)]
            present_bands = [b for b in BAND_ORDER if b in set(sub["band"])]
            sns.boxplot(data=sub, x="band", y="residual", order=present_bands, color=color, ax=ax)
            ax.axhline(0, color=PALETTE["navy"], linestyle="--", linewidth=1.3)
            counts = sub["band"].value_counts().to_dict()
            ax.set_xticks(range(len(present_bands)))
            ax.set_xticklabels([f"{b}\n(n={counts.get(b, 0)})" for b in present_bands], fontsize=8.5)
            ax.set_title(f"{SUBJECT_LABELS[subj]} — {scen_title}\n({sub['model'].iloc[0]})")
            ax.set_xlabel("Actual G3 Band" if r_idx == 1 else "")
            ax.set_ylabel("Residual (Actual - Predicted)" if c_idx == 0 else "")

    fig.suptitle(
        "Regression Residual Error Analysis by Actual Grade Band\n(Negative = Overprediction, Positive = Underprediction)",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig(fig, "20_error_analysis_by_performance_band.png").name


def plot_specificity_vs_accuracy(cls_details_df: pd.DataFrame) -> str:
    """Chart 21: Accuracy vs Fail-Class Specificity vs Majority Baseline across all 12 classifiers."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    short = lambda s: s.replace(" Classifier", "").replace("Logistic Regression", "Logistic")

    for idx, subj in enumerate(("math", "por")):
        ax = axes[idx]
        sub = cls_details_df[cls_details_df["subject_key"] == subj].copy().reset_index(drop=True)
        sub["x_label"] = sub["scenario"].str.upper() + "\n" + sub["model"].apply(short)
        x = np.arange(len(sub))
        w = 0.27

        ax.bar(x - w, sub["test_acc"], w, color=PALETTE["blue"], label="Test Accuracy")
        ax.bar(x, sub["pass_recall"], w, color=PALETTE["teal"], label="Pass Recall (Sensitivity)")
        ax.bar(x + w, sub["fail_specificity"], w, color=PALETTE["rose"], label="Fail Specificity (TN / Actual Fail)")
        baseline = float(sub["majority_baseline"].iloc[0])
        ax.axhline(baseline, color=PALETTE["navy"], linestyle="--", linewidth=1.5, label=f"Majority Baseline ({baseline:.2%})")
        ax.axvline(2.5, color=PALETTE["slate"], linestyle=":", linewidth=1.2)

        ax.set_xticks(x)
        ax.set_xticklabels(sub["x_label"], fontsize=8.5)
        ax.set_ylim(0, 1.15)
        ax.set_title(f"{SUBJECT_LABELS[subj]}: Accuracy vs Fail Specificity")
        ax.set_ylabel("Rate (0.0 – 1.0)" if idx == 0 else "")
        ax.legend(fontsize=8, loc="upper left")

    fig.suptitle(
        "Why Accuracy Alone Is Insufficient: Overall Accuracy vs Fail-Class Specificity",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig(fig, "21_classification_specificity_vs_accuracy.png").name


def plot_early_cross_subject_and_shift(
    imp_map: Dict[str, pd.DataFrame],
    shift_df: pd.DataFrame,
) -> str:
    """Chart 22: Early RF vs GB predictor comparison + Mid-Year G1/G2 share shift."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))

    # Panel 1: Math vs Por Early RF Top 10 overlap
    m_rf = imp_map["math_early_random_forest_regressor"].set_index("feature")["importance"]
    p_rf = imp_map["por_early_random_forest_regressor"].set_index("feature")["importance"]
    top_feats = sorted(set(m_rf.head(8).index) | set(p_rf.head(8).index), key=lambda f: m_rf.get(f, 0) + p_rf.get(f, 0))
    y = np.arange(len(top_feats))
    h = 0.38
    axes[0].barh(y + h / 2, [m_rf.get(f, 0) for f in top_feats], h, color=PALETTE["blue"], label="Mathematics")
    axes[0].barh(y - h / 2, [p_rf.get(f, 0) for f in top_feats], h, color=PALETTE["teal"], label="Portuguese")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(top_feats, fontsize=8.5)
    axes[0].set_title("Early Prediction (RF): Math vs Portuguese")
    axes[0].set_xlabel("Aggregated Importance")
    axes[0].legend(fontsize=8)

    # Panel 2: Math vs Por Early GB Top 10 overlap
    m_gb = imp_map["math_early_gradient_boosting_regressor"].set_index("feature")["importance"]
    p_gb = imp_map["por_early_gradient_boosting_regressor"].set_index("feature")["importance"]
    top_gb = sorted(set(m_gb.head(8).index) | set(p_gb.head(8).index), key=lambda f: m_gb.get(f, 0) + p_gb.get(f, 0))
    y2 = np.arange(len(top_gb))
    axes[1].barh(y2 + h / 2, [m_gb.get(f, 0) for f in top_gb], h, color=PALETTE["amber"], label="Mathematics")
    axes[1].barh(y2 - h / 2, [p_gb.get(f, 0) for f in top_gb], h, color=PALETTE["navy"], label="Portuguese")
    axes[1].set_yticks(y2)
    axes[1].set_yticklabels(top_gb, fontsize=8.5)
    axes[1].set_title("Early Prediction (GB): Math vs Portuguese")
    axes[1].set_xlabel("Aggregated Importance")
    axes[1].legend(fontsize=8)

    # Panel 3: Mid-Year Importance Share (G2 vs G1 vs All Other 30 Features)
    x = np.arange(len(shift_df))
    b1 = shift_df["g2_importance"].to_numpy()
    b2 = shift_df["g1_importance"].to_numpy()
    b3 = shift_df["all_other_features"].to_numpy()
    axes[2].bar(x, b1, width=0.5, color=PALETTE["blue"], label="G2 (2nd Period)")
    axes[2].bar(x, b2, width=0.5, bottom=b1, color=PALETTE["sky"], label="G1 (1st Period)")
    axes[2].bar(x, b3, width=0.5, bottom=b1 + b2, color=PALETTE["slate"], label="All 30 Non-Grade Features")
    for idx_s, row in shift_df.iterrows():
        axes[2].text(idx_s, row["g2_importance"] / 2, f"G2: {row['g2_importance']:.1%}", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(shift_df["subject"])
    axes[2].set_ylim(0, 1.08)
    axes[2].set_title("Mid-Year (Model B) Importance Dominance")
    axes[2].set_ylabel("Share of Total RF Importance")
    axes[2].legend(fontsize=8, loc="upper right")

    fig.suptitle("Feature Importance Comparison: Cross-Subject Early Drivers & Mid-Year G2 Dominance", fontsize=13.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    return _save_fig(fig, "22_cross_subject_early_feature_comparison.png").name


def write_final_evaluation_report(
    comp_df: pd.DataFrame,
    err_summary_df: pd.DataFrame,
    band_df: pd.DataFrame,
    residuals_df: pd.DataFrame,
    cls_details_df: pd.DataFrame,
    imp_map: Dict[str, pd.DataFrame],
    shift_df: pd.DataFrame,
    final_summary_df: pd.DataFrame,
    new_graphs: List[str],
) -> Path:
    """Write comprehensive Phase 4 evaluation report to outputs/reports/final_ml_evaluation.md."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "final_ml_evaluation.md"

    reg_table = comp_df[comp_df["task"] == "Regression"][
        ["subject", "scenario_label", "model", "cv_primary_mean", "cv_primary_std", "cv_secondary_mean", "mae", "mse", "rmse", "r2"]
    ].rename(
        columns={
            "subject": "Subject", "scenario_label": "Scenario", "model": "Model",
            "cv_primary_mean": "CV_RMSE", "cv_primary_std": "CV_RMSE_SD", "cv_secondary_mean": "CV_R2",
            "mae": "Test_MAE", "mse": "Test_MSE", "rmse": "Test_RMSE", "r2": "Test_R2",
        }
    )

    worst_cases = (
        residuals_df.sort_values("abs_error", ascending=False)
        .groupby(["subject", "scenario"], observed=False)
        .head(3)
        [["subject", "scenario_label", "model", "G1", "G2", "failures", "absences", "actual_G3", "predicted_G3", "residual"]]
    )

    lines: List[str] = [
        "# Final Machine Learning Evaluation & Insights Report (Phase 4)",
        "",
        "**Source Artifacts Reused (No Unnecessary Retraining):** Saved `.joblib` pipelines in `models/`, `models/model_manifest.json`, `outputs/reports/model_comparison.csv`, and `outputs/reports/ml_report.md`.",
        "",
        "---",
        "",
        "## 1. Metric Definitions & Evaluation Framework",
        "- **MAE (Mean Absolute Error):** Average absolute difference $|y - \\hat{y}|$ in grade points (0–20 scale); directly interpretable in grade units.",
        "- **RMSE (Root Mean Squared Error):** $\\sqrt{\\frac{1}{n}\\sum(y - \\hat{y})^2}$; penalizes large errors (such as `G3 = 0` misses) more heavily than MAE.",
        "- **$R^2$ (Coefficient of Determination):** Proportion of variance in `G3` explained relative to predicting the mean ($R^2 = 1$ is perfect; $R^2 \\le 0$ is no better than predicting the mean).",
        "- **Accuracy:** Fraction of all predictions that are correct; misleading under class imbalance.",
        "- **Precision (Pass = 1):** Of students predicted to pass, the fraction who actually passed: $TP / (TP + FP)$.",
        "- **Recall / Sensitivity (Pass = 1):** Of students who actually passed, the fraction identified: $TP / (TP + FN)$.",
        "- **F1-Score (Pass = 1):** Harmonic mean of Precision and Recall.",
        "- **Fail-Class Specificity ($TNR$):** Of students who actually failed (`G3 < 10`), the fraction correctly flagged as Fail: $TN / (TN + FP)$.",
        "- **Fail-Miss Rate ($FPR$):** Actual Fail students wrongly predicted as Pass: $FP / (TN + FP) = 1 - \\text{Specificity}$.",
        "",
        "---",
        "",
        "## 2. Model Comparison (CV Winners vs Test-Set Performers)",
        "",
        "### Regression Comparison (Mathematics & Portuguese Separately)",
        _df_to_markdown_table(reg_table),
        "",
        "### CV Winner vs Test-Set Top Performer Divergences",
        "- **Mathematics Early Regression:** Training CV selected `Gradient Boosting Regressor` (`CV_RMSE = 3.9318` vs `Random Forest 3.9360`), whereas on the 79-row test set `Random Forest` scored `Test_RMSE = 3.8006` (`R² = 0.2956`) vs `Gradient Boosting 4.0246` (`R² = 0.2101`).",
        "- **Mathematics Mid-Year Regression:** Training CV selected `Random Forest` (`CV_RMSE = 1.5007` vs `Gradient Boosting 1.5415`), whereas on the test set `Gradient Boosting` achieved `Test_RMSE = 1.9481` (`R² = 0.8149`) vs `Random Forest 2.0032` (`R² = 0.8043`).",
        "- **Portuguese Mid-Year Regression:** Training CV selected `Gradient Boosting` (`CV_RMSE = 1.2653` vs `Random Forest 1.2976`), whereas on the 130-row test set `Random Forest` achieved `Test_RMSE = 1.2020` (`R² = 0.8518`) vs `Gradient Boosting 1.2326` (`R² = 0.8442`).",
        "- **Portuguese Early & Mid-Year Classification:** Training CV selected `Decision Tree` (Early, `CV_F1 = 0.9259`) and `Random Forest` (Mid-Year, `CV_F1 = 0.9621`), whereas `Random Forest` (Early `Test_F1 = 0.8957`) and `Decision Tree` (Mid-Year `Test_F1 = 0.9596`) topped the single 130-row test split.",
        "- **Methodological Takeaway:** Small test sets (`n = 79` and `n = 130`) introduce natural sampling fluctuation. Model selection strictly stays anchored to 5-fold training CV to prevent overfitting to test-set noise.",
        "",
        "---",
        "",
        "## 3. Regression Error & Residual Analysis (Convention: Residual = Actual − Predicted)",
        "",
        "### Overall Residual Summary & `G3 = 0` Impact",
        _df_to_markdown_table(err_summary_df.drop(columns=["subject_key", "scenario"])),
        "",
        "### Residual Breakdown by Actual Grade Band",
        _df_to_markdown_table(band_df.drop(columns=["subject_key", "scenario"])),
        "",
        "### Largest Individual Test Errors (Top 3 per Subject & Scenario)",
        _df_to_markdown_table(worst_cases),
        "",
        "### Key Error Analysis Findings",
        (
            "- **Systematic Overprediction at `G3 = 0` (`Negative Residuals`):** "
            + "; ".join(
                f"{r['subject']} {r['scenario']} (n={int(r['n'])}, mean bias={r['mean_bias']:+.2f}, MAE={r['mae']:.2f})"
                for _, r in band_df[band_df["band"] == "Zero (0)"].iterrows()
            )
            + ". Excluding `G3 = 0` test cases changes test RMSE as follows: "
            + "; ".join(
                f"{r['subject']} {r['scenario']} ({r['rmse_all']:.3f} -> {r['rmse_excl_g3_zero']:.3f})"
                for _, r in err_summary_df.iterrows()
            )
            + "."
        ),
        (
            "- **Systematic Underprediction of High Performers (`G3 >= 15`):** "
            + "; ".join(
                f"{r['subject']} {r['scenario']} (n={int(r['n'])}, mean bias={r['mean_bias']:+.2f}, MAE={r['mae']:.2f})"
                for _, r in band_df[band_df["band"] == "High (15-20)"].iterrows()
            )
            + ". Model A shrinks predictions toward the mean, whereas adding `G1`/`G2` in Model B sharply reduces high-performer bias."
        ),
        "- **Impact of Small Test-Set Sizes (`n = 79` Math, `n = 130` Por):** A handful of unexpected `G3 = 0` scores (despite non-zero `G1`/`G2`) disproportionately inflate squared-error metrics (`RMSE`) and widen CV fold standard deviations (`CV_RMSE_SD` up to `0.45` in Math).",
        "",
        "---",
        "",
        "## 4. Classification Analysis (Confusion Matrices, Specificity & Class Imbalance)",
        "",
        _df_to_markdown_table(cls_details_df.drop(columns=["subject_key", "scenario"])),
        "",
        "### Interpretation & Why Accuracy Alone Is Insufficient",
        "- **Class Imbalance:** On the stratified test sets, `Pass` (`G3 >= 10`) accounts for `53/79 = 67.09%` in Mathematics and `110/130 = 84.62%` in Portuguese.",
        "- **Early Classification Fails Behind the Majority Baseline:** Without `G1`/`G2`, all three Math models score `Test Accuracy = 0.6582` (below the `67.09%` majority-class baseline!) and Portuguese models score `0.7769–0.8154` (below the `84.62%` majority-class baseline!).",
        "- **Severe Minority-Class (`Fail`) Blindness in Early Models:** Because `Pass` dominates training data, early models achieve high `Pass Recall` (`0.8113–0.9364`) but very poor `Fail Specificity`: Math `0.1154–0.3462` (failing to catch `65%–88%` of actual Fail students, `Fail-Miss Rate FPR = 0.6538–0.8846`) and Portuguese `0.1500–0.2500` (`FPR = 0.7500–0.8500`).",
        "- **Mid-Year (`Model B`) Fixes Specificity:** Incorporating `G1` and `G2` lifts `Fail Specificity` to `0.8846–0.9231` in Mathematics and `0.6500–0.7000` in Portuguese while raising overall Accuracy to `0.8734–0.9308`.",
        "",
        "---",
        "",
        "## 5. Feature Importance Comparison & Causal Distinction",
        "",
        "### Mid-Year Importance Shift (`G1` & `G2` Dominance in Random Forest)",
        _df_to_markdown_table(shift_df),
        "",
        "- **Why `G2` Dominates Model B:** `G2` alone captures `80.45%` (Mathematics) and `89.13%` (Portuguese) of Random Forest split importance (`81.0%` and `90.6%` combined with `G1`), because second-period exam performance directly reflects current-year subject mastery shortly before `G3`.",
        "- **Cross-Subject Early Drivers (`Model A`):**",
        "  - **Mathematics:** `absences` (`0.205` RF / `0.313` GB) and `failures` (`0.158` RF / `0.275` GB) lead, followed by `health`, `Mjob`, `goout`, and `age`.",
        "  - **Portuguese:** `failures` (`0.325` RF / `0.406` GB) dominates, followed by `absences` (`0.070` RF), `school` (`0.068` RF / `0.106` GB), `Fedu`, `Dalc`, and `higher` (`0.084` GB).",
        "- **Predictive Importance $\\neq$ Causal Influence:** High feature importance (such as `school`, `absences`, or `schoolsup`) reflects statistical predictive usefulness within observational school records—possibly capturing unmeasured socioeconomic, grading, or selection factors—not causal proof that altering one variable guarantees a grade change.",
        "",
        "---",
        "",
        "## 6. Final Selected Models (Selected Strictly via Training-Only 5-Fold CV)",
        "",
        _df_to_markdown_table(
            final_summary_df[
                ["subject", "task", "scenario", "selected_model", "selection_criterion", "cv_primary_mean", "test_rmse", "test_r2", "test_accuracy", "test_f1", "fail_specificity"]
            ]
        ),
        "",
        f"Full details and rationales are saved in [outputs/reports/final_model_summary.csv](file:///{(REPORTS_DIR / 'final_model_summary.csv').as_posix()}).",
        "",
        "---",
        "",
        "## 7. Generated Evaluation Visualizations",
    ]
    for g in new_graphs:
        lines.append(f"- `outputs/graphs/{g}`")
    lines.extend([
        "",
        "*(Complementing Phase 3 visualizations `12_regression_model_comparison.png` through `18_feature_importance_early_vs_midyear.png`.)*",
    ])

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main() -> None:
    print("1. Loading saved model artifacts, manifest, and Phase 3 comparison table...")
    comp_df, manifest, pipelines = load_saved_artifacts()
    datasets = load_clean_datasets()

    print("2. Running regression residual & performance-band error analysis...")
    residuals_df, band_df, err_summary_df = analyze_regression_errors(datasets, manifest, pipelines)

    print("3. Computing classification specificity, fail-miss rates, and majority baselines...")
    cls_details_df = analyze_classification_details(comp_df)

    print("4. Extracting saved feature importances & G2 dominance metrics...")
    imp_map, shift_df = extract_feature_importances_from_saved(manifest, pipelines)

    print("5. Building final model selection summary (outputs/reports/final_model_summary.csv)...")
    final_summary_df = build_final_model_summary(comp_df, manifest, cls_details_df)

    print("6. Generating Phase 4 evaluation visualizations (Charts 19-22)...")
    new_graphs = [
        plot_cv_vs_test(comp_df),
        plot_error_by_band(residuals_df),
        plot_specificity_vs_accuracy(cls_details_df),
        plot_early_cross_subject_and_shift(imp_map, shift_df),
    ]

    print("7. Writing final evaluation report (outputs/reports/final_ml_evaluation.md)...")
    report_path = write_final_evaluation_report(
        comp_df=comp_df,
        err_summary_df=err_summary_df,
        band_df=band_df,
        residuals_df=residuals_df,
        cls_details_df=cls_details_df,
        imp_map=imp_map,
        shift_df=shift_df,
        final_summary_df=final_summary_df,
        new_graphs=new_graphs,
    )
    print(f"Done. Report written to {report_path}")


if __name__ == "__main__":
    main()
