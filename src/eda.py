"""Exploratory Data Analysis, statistical testing, visualization, and reporting."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from src.config import (
    GRAPHS_DIR,
    NUMERIC_COLUMNS,
    PALETTE,
    PASS_THRESHOLD,
    REPORTS_DIR,
    SUBJECT_LABELS,
)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#CBD5E1",
        "grid.color": "#E2E8F0",
        "grid.alpha": 0.7,
    }
)

STUDYTIME_LABELS = {
    1: "<2 hrs",
    2: "2-5 hrs",
    3: "5-10 hrs",
    4: ">10 hrs",
}

EDU_LABELS = {
    0: "0: None",
    1: "1: Primary",
    2: "2: 5th-9th",
    3: "3: Secondary",
    4: "4: Higher",
}


def _save_fig(fig: plt.Figure, filename: str) -> Path:
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = GRAPHS_DIR / filename
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def _group_stats(df: pd.DataFrame, group_col: str, target_col: str = "G3") -> pd.DataFrame:
    grouped = (
        df.groupby(group_col, observed=False)[target_col]
        .agg(
            count="count",
            mean="mean",
            std="std",
            median="median",
            q1=lambda s: s.quantile(0.25),
            q3=lambda s: s.quantile(0.75),
        )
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
    for col in ("mean", "std", "median", "q1", "q3", "pass_rate_pct"):
        merged[col] = merged[col].round(2)
    return merged


def _corr_with_p(x: pd.Series, y: pd.Series) -> Dict[str, float]:
    pearson_r, pearson_p = stats.pearsonr(x, y)
    spearman_rho, spearman_p = stats.spearmanr(x, y)
    return {
        "pearson_r": round(float(pearson_r), 4),
        "pearson_p": float(pearson_p),
        "spearman_rho": round(float(spearman_rho), 4),
        "spearman_p": float(spearman_p),
    }


def _binary_test(df: pd.DataFrame, col: str, target_col: str = "G3") -> Dict[str, Any]:
    groups = sorted(df[col].unique())
    g0 = df.loc[df[col] == groups[0], target_col]
    g1 = df.loc[df[col] == groups[1], target_col]
    u_stat, p_val = stats.mannwhitneyu(g0, g1, alternative="two-sided")
    return {
        "group_a": groups[0],
        "n_a": int(len(g0)),
        "mean_a": round(float(g0.mean()), 2),
        "median_a": round(float(g0.median()), 2),
        "pass_a": round(float((g0 >= PASS_THRESHOLD).mean() * 100), 2),
        "group_b": groups[1],
        "n_b": int(len(g1)),
        "mean_b": round(float(g1.mean()), 2),
        "median_b": round(float(g1.median()), 2),
        "pass_b": round(float((g1 >= PASS_THRESHOLD).mean() * 100), 2),
        "mannwhitney_u": float(u_stat),
        "p_value": float(p_val),
    }


def _kruskal_test(df: pd.DataFrame, col: str, target_col: str = "G3") -> Dict[str, float]:
    samples = [grp[target_col].values for _, grp in df.groupby(col, observed=False)]
    h_stat, p_val = stats.kruskal(*samples)
    return {"kruskal_h": round(float(h_stat), 4), "p_value": float(p_val)}


def plot_grade_distributions(datasets: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """Chart 01: Subject-wise G1, G2, and G3 distributions."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), sharex=True)
    summary: Dict[str, Any] = {}
    colors = {"G1": PALETTE["sky"], "G2": PALETTE["blue"], "G3": PALETTE["navy"]}

    for row_idx, (subj, df) in enumerate(datasets.items()):
        label = SUBJECT_LABELS[subj]
        subj_stats: Dict[str, Any] = {}
        for col_idx, grade in enumerate(("G1", "G2", "G3")):
            ax = axes[row_idx, col_idx]
            sns.histplot(
                df[grade],
                bins=range(0, 22),
                kde=True,
                color=colors[grade],
                alpha=0.75,
                ax=ax,
            )
            mean_v = float(df[grade].mean())
            med_v = float(df[grade].median())
            ax.axvline(mean_v, color=PALETTE["amber"], linestyle="--", linewidth=1.6, label=f"Mean: {mean_v:.2f}")
            ax.axvline(PASS_THRESHOLD, color=PALETTE["rose"], linestyle=":", linewidth=1.6, label=f"Pass ({PASS_THRESHOLD})")
            ax.set_title(f"{label} — {grade}")
            ax.set_xlabel("Grade (0-20)" if row_idx == 1 else "")
            ax.set_ylabel("Students" if col_idx == 0 else "")
            ax.legend(fontsize=8, frameon=True)

            subj_stats[grade] = {
                "mean": round(mean_v, 2),
                "std": round(float(df[grade].std()), 2),
                "median": round(med_v, 2),
                "q1": round(float(df[grade].quantile(0.25)), 2),
                "q3": round(float(df[grade].quantile(0.75)), 2),
                "zero_count": int((df[grade] == 0).sum()),
                "pass_rate_pct": round(float((df[grade] >= PASS_THRESHOLD).mean() * 100), 2),
            }
        # Inspect G3 == 0 breakdown
        g3_zero = df[df["G3"] == 0]
        subj_stats["g3_zero_with_g2_zero"] = int((g3_zero["G2"] == 0).sum())
        subj_stats["g3_zero_with_g1_gt0"] = int((g3_zero["G1"] > 0).sum())
        summary[subj] = subj_stats

    fig.suptitle("Subject-Wise Grade Distributions (G1, G2, G3) — Mathematics vs Portuguese", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    path = _save_fig(fig, "01_grade_distributions.png")
    return {"graph": path.name, "stats": summary}


def plot_gender_and_age(datasets: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """Chart 02: Gender and age distributions alongside G3 performance."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    summary: Dict[str, Any] = {}

    for col_idx, (subj, df) in enumerate(datasets.items()):
        label = SUBJECT_LABELS[subj]
        # Top row: Gender boxplot with sample sizes
        ax_top = axes[0, col_idx]
        sns.boxplot(
            data=df,
            x="sex",
            y="G3",
            hue="sex",
            palette={"F": PALETTE["sky"], "M": PALETTE["blue"]},
            legend=False,
            width=0.5,
            ax=ax_top,
        )
        ax_top.axhline(PASS_THRESHOLD, color=PALETTE["rose"], linestyle=":", linewidth=1.3)
        counts = df["sex"].value_counts().to_dict()
        ax_top.set_title(f"{label}: Final Grade (G3) by Sex (F={counts.get('F', 0)}, M={counts.get('M', 0)})")
        ax_top.set_xlabel("Sex")
        ax_top.set_ylabel("Final Grade (G3)")

        # Bottom row: Age distribution (bars) + mean G3 (secondary axis)
        ax_bot = axes[1, col_idx]
        age_grp = _group_stats(df, "age")
        sns.barplot(
            data=age_grp,
            x="age",
            y="count",
            color=PALETTE["navy"],
            alpha=0.75,
            ax=ax_bot,
        )
        ax_bot.set_title(f"{label}: Age Distribution & Mean G3")
        ax_bot.set_xlabel("Age (years)")
        ax_bot.set_ylabel("Student Count", color=PALETTE["navy"])

        ax_twin = ax_bot.twinx()
        ax_twin.plot(
            range(len(age_grp)),
            age_grp["mean"],
            color=PALETTE["amber"],
            marker="o",
            linewidth=2.2,
            label="Mean G3",
        )
        ax_twin.set_ylabel("Mean Final Grade (G3)", color=PALETTE["amber"])
        ax_twin.set_ylim(0, 20)
        ax_twin.grid(False)

        summary[subj] = {
            "sex_test": _binary_test(df, "sex"),
            "age_corr": _corr_with_p(df["age"], df["G3"]),
            "age_summary": age_grp.to_dict(orient="records"),
        }

    fig.suptitle("Demographic Analysis: Sex & Age vs Final Grade (G3)", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    path = _save_fig(fig, "02_gender_age_distributions.png")
    return {"graph": path.name, "stats": summary}


def plot_studytime_vs_grades(datasets: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """Chart 03: Weekly study time vs final grades."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    summary: Dict[str, Any] = {}

    for idx, (subj, df) in enumerate(datasets.items()):
        label = SUBJECT_LABELS[subj]
        temp = df.copy()
        temp["study_label"] = temp["studytime"].map(STUDYTIME_LABELS)
        order = [STUDYTIME_LABELS[k] for k in sorted(STUDYTIME_LABELS)]

        ax = axes[idx]
        sns.boxplot(
            data=temp,
            x="study_label",
            y="G3",
            order=order,
            hue="study_label",
            palette=[PALETTE["slate"], PALETTE["sky"], PALETTE["blue"], PALETTE["navy"]],
            legend=False,
            ax=ax,
        )
        means = temp.groupby("study_label", observed=False)["G3"].mean().reindex(order)
        ax.plot(range(len(order)), means.values, color=PALETTE["amber"], marker="D", linewidth=2, label="Mean G3")
        ax.axhline(PASS_THRESHOLD, color=PALETTE["rose"], linestyle=":", linewidth=1.3, label=f"Pass ({PASS_THRESHOLD})")
        ax.set_title(f"{label}: Weekly Study Time vs G3")
        ax.set_xlabel("Weekly Study Time")
        ax.set_ylabel("Final Grade (G3)" if idx == 0 else "")
        ax.legend(fontsize=8)

        summary[subj] = {
            "group_stats": _group_stats(df, "studytime").to_dict(orient="records"),
            "kruskal": _kruskal_test(df, "studytime"),
            "corr": _corr_with_p(df["studytime"], df["G3"]),
        }

    fig.suptitle("Weekly Study Time vs Final Grade (G3)", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    path = _save_fig(fig, "03_studytime_vs_grades.png")
    return {"graph": path.name, "stats": summary}


def plot_absences_vs_grades(datasets: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """Chart 04: School absences vs final grades (scatter + binned comparison)."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    summary: Dict[str, Any] = {}
    bins = [-1, 0, 5, 10, 20, 100]
    bin_labels = ["0", "1-5", "6-10", "11-20", ">20"]

    for col_idx, (subj, df) in enumerate(datasets.items()):
        label = SUBJECT_LABELS[subj]
        ax_sc = axes[0, col_idx]
        non_zero = df[df["G3"] > 0]
        zero_g3 = df[df["G3"] == 0]

        ax_sc.scatter(non_zero["absences"], non_zero["G3"], alpha=0.6, color=PALETTE["blue"], edgecolor="white", s=40, label="G3 > 0")
        ax_sc.scatter(zero_g3["absences"], zero_g3["G3"], alpha=0.85, color=PALETTE["rose"], marker="x", s=50, label="G3 = 0")
        sns.regplot(data=df, x="absences", y="G3", scatter=False, color=PALETTE["amber"], line_kws={"linewidth": 2}, ax=ax_sc)
        ax_sc.set_title(f"{label}: Absences vs Final Grade (Scatter)")
        ax_sc.set_xlabel("Absences")
        ax_sc.set_ylabel("Final Grade (G3)")
        ax_sc.legend(fontsize=8)

        temp = df.copy()
        temp["absence_bin"] = pd.cut(temp["absences"], bins=bins, labels=bin_labels)
        bin_stats = _group_stats(temp, "absence_bin")
        bin_stats["absence_bin"] = bin_stats["absence_bin"].astype(str)

        ax_bar = axes[1, col_idx]
        sns.barplot(
            data=bin_stats,
            x="absence_bin",
            y="mean",
            hue="absence_bin",
            dodge=False,
            palette=[PALETTE["teal"], PALETTE["sky"], PALETTE["blue"], PALETTE["amber"], PALETTE["rose"]],
            legend=False,
            ax=ax_bar,
        )
        for p_idx, row in bin_stats.iterrows():
            ax_bar.text(p_idx, row["mean"] + 0.35, f"{row['mean']:.1f}\n(n={int(row['count'])})", ha="center", va="bottom", fontsize=8)
        ax_bar.set_ylim(0, 18)
        ax_bar.set_title(f"{label}: Mean G3 by Absence Bracket")
        ax_bar.set_xlabel("Absence Bracket")
        ax_bar.set_ylabel("Mean G3")

        summary[subj] = {
            "corr_all": _corr_with_p(df["absences"], df["G3"]),
            "corr_nonzero_g3": _corr_with_p(non_zero["absences"], non_zero["G3"]),
            "zero_g3_mean_absences": round(float(zero_g3["absences"].mean()), 2) if len(zero_g3) else 0.0,
            "nonzero_g3_mean_absences": round(float(non_zero["absences"].mean()), 2),
            "bin_stats": bin_stats.to_dict(orient="records"),
        }

    fig.suptitle("School Absences vs Final Grade (G3)", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    path = _save_fig(fig, "04_absences_vs_grades.png")
    return {"graph": path.name, "stats": summary}


def plot_failures_vs_grades(datasets: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """Chart 05: Past class failures vs final grades and pass rates."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    summary: Dict[str, Any] = {}

    for idx, (subj, df) in enumerate(datasets.items()):
        label = SUBJECT_LABELS[subj]
        ax = axes[idx]
        sns.boxplot(
            data=df,
            x="failures",
            y="G3",
            hue="failures",
            palette=[PALETTE["teal"], PALETTE["sky"], PALETTE["amber"], PALETTE["rose"]],
            legend=False,
            ax=ax,
        )
        ax.axhline(PASS_THRESHOLD, color=PALETTE["navy"], linestyle=":", linewidth=1.4, label=f"Pass ({PASS_THRESHOLD})")
        grp = _group_stats(df, "failures")
        ax.set_title(f"{label}: Past Failures vs G3")
        ax.set_xlabel("Number of Past Class Failures")
        ax.set_ylabel("Final Grade (G3)" if idx == 0 else "")
        ax.legend(fontsize=8)

        summary[subj] = {
            "group_stats": grp.to_dict(orient="records"),
            "kruskal": _kruskal_test(df, "failures"),
            "corr": _corr_with_p(df["failures"], df["G3"]),
        }

    fig.suptitle("Previous Class Failures vs Final Grade (G3)", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    path = _save_fig(fig, "05_failures_vs_grades.png")
    return {"graph": path.name, "stats": summary}


def plot_parental_education(datasets: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """Chart 06: Mother's and Father's education levels vs student G3."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharey=True)
    summary: Dict[str, Any] = {}

    for col_idx, (subj, df) in enumerate(datasets.items()):
        label = SUBJECT_LABELS[subj]
        subj_summary: Dict[str, Any] = {}
        for row_idx, edu_col in enumerate(("Medu", "Fedu")):
            ax = axes[row_idx, col_idx]
            grp = _group_stats(df, edu_col)
            grp["edu_label"] = grp[edu_col].map(EDU_LABELS)
            sns.barplot(
                data=grp,
                x="edu_label",
                y="mean",
                hue="edu_label",
                palette=[PALETTE["slate"], PALETTE["sky"], PALETTE["blue"], PALETTE["teal"], PALETTE["navy"]],
                legend=False,
                ax=ax,
            )
            for p_idx, row in grp.iterrows():
                ax.text(p_idx, row["mean"] + 0.3, f"{row['mean']:.1f}\n(n={int(row['count'])})", ha="center", va="bottom", fontsize=8)
            ax.set_ylim(0, 17.5)
            role_title = "Mother's Education (Medu)" if edu_col == "Medu" else "Father's Education (Fedu)"
            ax.set_title(f"{label}: {role_title}")
            ax.set_xlabel("")
            ax.set_ylabel("Mean Final Grade (G3)" if col_idx == 0 else "")
            ax.tick_params(axis="x", rotation=15)

            subj_summary[edu_col] = {
                "group_stats": grp.drop(columns=["edu_label"]).to_dict(orient="records"),
                "kruskal": _kruskal_test(df, edu_col),
                "corr": _corr_with_p(df[edu_col], df["G3"]),
            }
        summary[subj] = subj_summary

    fig.suptitle("Parental Education Levels vs Mean Final Grade (G3)", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    path = _save_fig(fig, "06_parental_education_vs_grades.png")
    return {"graph": path.name, "stats": summary}


def plot_support_and_paid(datasets: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """Chart 07: School support, family support, and paid classes vs G3."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    summary: Dict[str, Any] = {}
    support_cols = ["schoolsup", "famsup", "paid"]

    for idx, (subj, df) in enumerate(datasets.items()):
        label = SUBJECT_LABELS[subj]
        melted = df[support_cols + ["G3"]].melt(id_vars="G3", var_name="support_type", value_name="status")
        ax = axes[idx]
        sns.boxplot(
            data=melted,
            x="support_type",
            y="G3",
            hue="status",
            hue_order=["no", "yes"],
            palette={"no": PALETTE["slate"], "yes": PALETTE["blue"]},
            ax=ax,
        )
        ax.axhline(PASS_THRESHOLD, color=PALETTE["rose"], linestyle=":", linewidth=1.3)
        ax.set_ylim(-1.0, 22.5)
        ax.set_title(f"{label}: Support & Paid Classes vs G3")
        ax.set_xlabel("Support / Tutoring Type")
        ax.set_ylabel("Final Grade (G3)" if idx == 0 else "")
        ax.legend(title="Receives", fontsize=8, loc="upper right", ncol=2)

        summary[subj] = {col: _binary_test(df, col) for col in support_cols}

    fig.suptitle("Educational Support (School, Family, Paid Classes) vs Final Grade (G3)", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    path = _save_fig(fig, "07_support_and_paid_vs_grades.png")
    return {"graph": path.name, "stats": summary}


def plot_internet_and_activities(datasets: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """Chart 08: Home internet access and extracurricular activities vs G3."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    summary: Dict[str, Any] = {}
    cols = ["internet", "activities"]

    for idx, (subj, df) in enumerate(datasets.items()):
        label = SUBJECT_LABELS[subj]
        melted = df[cols + ["G3"]].melt(id_vars="G3", var_name="factor", value_name="status")
        ax = axes[idx]
        sns.boxplot(
            data=melted,
            x="factor",
            y="G3",
            hue="status",
            hue_order=["no", "yes"],
            palette={"no": PALETTE["amber"], "yes": PALETTE["teal"]},
            ax=ax,
        )
        ax.axhline(PASS_THRESHOLD, color=PALETTE["rose"], linestyle=":", linewidth=1.3)
        ax.set_title(f"{label}: Internet Access & Activities vs G3")
        ax.set_xlabel("Factor")
        ax.set_ylabel("Final Grade (G3)" if idx == 0 else "")
        ax.legend(title="Has / Participates", fontsize=8)

        summary[subj] = {col: _binary_test(df, col) for col in cols}

    fig.suptitle("Home Internet Access & Extracurricular Activities vs Final Grade (G3)", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    path = _save_fig(fig, "08_internet_activities_vs_grades.png")
    return {"graph": path.name, "stats": summary}


def plot_alcohol_vs_grades(datasets: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """Chart 09: Workday (Dalc) and weekend (Walc) alcohol consumption vs G3."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharey=True)
    summary: Dict[str, Any] = {}

    for col_idx, (subj, df) in enumerate(datasets.items()):
        label = SUBJECT_LABELS[subj]
        subj_summary: Dict[str, Any] = {}
        for row_idx, alc_col in enumerate(("Dalc", "Walc")):
            ax = axes[row_idx, col_idx]
            grp = _group_stats(df, alc_col)
            sns.boxplot(
                data=df,
                x=alc_col,
                y="G3",
                hue=alc_col,
                palette=[PALETTE["teal"], PALETTE["sky"], PALETTE["blue"], PALETTE["amber"], PALETTE["rose"]],
                legend=False,
                ax=ax,
            )
            ax.plot(range(len(grp)), grp["mean"], color=PALETTE["navy"], marker="o", linewidth=1.8, label="Mean G3")
            ax.axhline(PASS_THRESHOLD, color=PALETTE["rose"], linestyle=":", linewidth=1.2)
            alc_label = "Workday Alcohol (Dalc)" if alc_col == "Dalc" else "Weekend Alcohol (Walc)"
            ax.set_title(f"{label}: {alc_label}")
            ax.set_xlabel("Consumption Level (1 = Very Low, 5 = Very High)")
            ax.set_ylabel("Final Grade (G3)" if col_idx == 0 else "")
            ax.legend(fontsize=8)

            subj_summary[alc_col] = {
                "group_stats": grp.to_dict(orient="records"),
                "kruskal": _kruskal_test(df, alc_col),
                "corr": _corr_with_p(df[alc_col], df["G3"]),
            }
        summary[subj] = subj_summary

    fig.suptitle("Alcohol Consumption (Workday & Weekend) vs Final Grade (G3)", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    path = _save_fig(fig, "09_alcohol_vs_grades.png")
    return {"graph": path.name, "stats": summary}


def plot_correlation_heatmaps(datasets: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """Chart 10 & 11: Full numeric correlation heatmaps + G1/G2-excluded feature ranking."""
    fig, axes = plt.subplots(1, 2, figsize=(18, 7.5))
    summary: Dict[str, Any] = {}

    for idx, (subj, df) in enumerate(datasets.items()):
        label = SUBJECT_LABELS[subj]
        corr_mat = df[NUMERIC_COLUMNS].corr(method="spearman")
        mask = np.triu(np.ones_like(corr_mat, dtype=bool), k=1)
        sns.heatmap(
            corr_mat,
            mask=mask,
            annot=True,
            fmt=".2f",
            cmap="RdBu_r",
            center=0,
            vmin=-1,
            vmax=1,
            annot_kws={"size": 7},
            square=True,
            cbar_kws={"shrink": 0.8},
            ax=axes[idx],
        )
        axes[idx].set_title(f"{label}: Spearman Correlation Matrix (All 16 Numeric Features)")
        summary[subj] = {
            "g1_g3_pearson": _corr_with_p(df["G1"], df["G3"]),
            "g2_g3_pearson": _corr_with_p(df["G2"], df["G3"]),
            "g1_g3_spearman": round(float(corr_mat.loc["G1", "G3"]), 4),
            "g2_g3_spearman": round(float(corr_mat.loc["G2", "G3"]), 4),
        }

    fig.suptitle("Numeric Feature Correlation Heatmaps (Spearman Rank Correlation)", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    heatmap_path = _save_fig(fig, "10_correlation_heatmaps.png")

    # Chart 11: Independent predictors vs G3 (excluding G1 and G2)
    indep_cols = [c for c in NUMERIC_COLUMNS if c not in ("G1", "G2", "G3")]
    fig2, axes2 = plt.subplots(1, 2, figsize=(14, 6), sharex=True)
    indep_summary: Dict[str, Any] = {}

    for idx, (subj, df) in enumerate(datasets.items()):
        label = SUBJECT_LABELS[subj]
        rows = []
        for col in indep_cols:
            c = _corr_with_p(df[col], df["G3"])
            rows.append({"feature": col, **c})
        corr_df = pd.DataFrame(rows).sort_values("spearman_rho")
        colors = [PALETTE["rose"] if v < 0 else PALETTE["blue"] for v in corr_df["spearman_rho"]]

        ax = axes2[idx]
        ax.barh(corr_df["feature"], corr_df["spearman_rho"], color=colors, alpha=0.88)
        ax.axvline(0, color=PALETTE["navy"], linewidth=1)
        for i, (_, r) in enumerate(corr_df.iterrows()):
            offset = -0.015 if r["spearman_rho"] < 0 else 0.015
            ha = "right" if r["spearman_rho"] < 0 else "left"
            ax.text(r["spearman_rho"] + offset, i, f"{r['spearman_rho']:+.2f}", va="center", ha=ha, fontsize=8)
        ax.set_xlim(-0.55, 0.45)
        ax.set_title(f"{label}: Independent Numeric Predictors vs G3\n(G1 & G2 Excluded)")
        ax.set_xlabel("Spearman Correlation (rho) with G3")

        indep_summary[subj] = corr_df.sort_values("spearman_rho", key=abs, ascending=False).to_dict(orient="records")

    fig2.suptitle("Independent Demographic, Habit & Lifestyle Correlations with G3 (Excluding G1 & G2)", fontsize=13.5, fontweight="bold", y=1.02)
    fig2.tight_layout()
    indep_path = _save_fig(fig2, "11_independent_feature_correlations.png")

    return {
        "heatmap_graph": heatmap_path.name,
        "independent_graph": indep_path.name,
        "grade_autocorrelations": summary,
        "independent_correlations": indep_summary,
    }


def run_all_eda(datasets: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """Run all EDA computations and save all visualizations."""
    return {
        "grades": plot_grade_distributions(datasets),
        "gender_age": plot_gender_and_age(datasets),
        "studytime": plot_studytime_vs_grades(datasets),
        "absences": plot_absences_vs_grades(datasets),
        "failures": plot_failures_vs_grades(datasets),
        "parental_edu": plot_parental_education(datasets),
        "support_paid": plot_support_and_paid(datasets),
        "internet_activities": plot_internet_and_activities(datasets),
        "alcohol": plot_alcohol_vs_grades(datasets),
        "correlations": plot_correlation_heatmaps(datasets),
    }


def _df_to_markdown_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def generate_eda_report(
    audits: Dict[str, Dict[str, Any]],
    outliers: Dict[str, pd.DataFrame],
    eda_results: Dict[str, Any],
) -> Path:
    """Write a factual, data-driven Markdown EDA report to outputs/reports/eda_report.md."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "eda_report.md"

    m_aud, p_aud = audits["math"], audits["por"]
    g_stats = eda_results["grades"]["stats"]
    corr_res = eda_results["correlations"]

    lines: List[str] = [
        "# Exploratory Data Analysis (EDA) Report",
        "",
        "**Project:** Student Performance Analysis and Academic Insights Using Data Analytics and Machine Learning  ",
        "**Datasets Analyzed Separately:** `student-mat.csv` (Mathematics) and `student-por.csv` (Portuguese)",
        "",
        "---",
        "",
        "## 1. Dataset Inspection & Data Cleaning Summary",
        "",
        f"- **Mathematics (`student-mat.csv`):** {m_aud['rows']} rows x {m_aud['columns']} columns, "
        f"{m_aud['total_missing']} missing values, {m_aud['exact_duplicates']} exact duplicates, "
        f"{m_aud['near_duplicates_29cols']} background-profile duplicates.",
        f"- **Portuguese (`student-por.csv`):** {p_aud['rows']} rows x {p_aud['columns']} columns, "
        f"{p_aud['total_missing']} missing values, {p_aud['exact_duplicates']} exact duplicates, "
        f"{p_aud['near_duplicates_29cols']} pairs sharing identical 29 non-grade/non-absence attributes (retained as distinct student records).",
        "- **Raw CSV Formatting Anomaly Resolved:** Both raw files have an unquoted `;`-delimited header row followed by outer-double-quoted data rows (`\"...\"`) with doubled inner quotes (`\"\"...\"\"`). Our parser unwraps lines in memory without altering `data/raw/`.",
        "- **Schema & Domain Validation:** All 17 categorical columns matched expected UCI domains and all 16 integer columns fell within valid UCI ranges (`invalid_categories = {}`, `out_of_range_numeric = {}`).",
        "- **Cleaned Outputs:** Exported to `data/processed/student_mat_clean.csv` (395 rows) and `data/processed/student_por_clean.csv` (649 rows). No genuine observations were deleted.",
        "",
        "### Descriptive Statistics (Numeric Columns)",
        "",
        "#### Mathematics (`n = 395`)",
        _df_to_markdown_table(
            m_aud["numeric_summary"][["mean", "std", "min", "25%", "median", "75%", "max", "skewness"]]
            .round(2)
            .reset_index()
            .rename(columns={"index": "column"})
        ),
        "",
        "#### Portuguese (`n = 649`)",
        _df_to_markdown_table(
            p_aud["numeric_summary"][["mean", "std", "min", "25%", "median", "75%", "max", "skewness"]]
            .round(2)
            .reset_index()
            .rename(columns={"index": "column"})
        ),
        "",
        "---",
        "",
        "## 2. Outlier Analysis (IQR & Z-Score Diagnostics)",
        "",
        "Outliers were audited using the `1.5 * IQR` rule and `|Z| > 3` without automatic deletion, because extreme values in educational data (e.g., high absences, prior failures, or `G3 = 0`) represent genuine academic behavior.",
        "",
        "#### Mathematics IQR Diagnostics",
        _df_to_markdown_table(outliers["math"]),
        "",
        "#### Portuguese IQR Diagnostics",
        _df_to_markdown_table(outliers["por"]),
        "",
        "---",
        "",
        "## 3. Exploratory Findings & Visualization Interpretations",
        "",
        "### 3.1 Subject-Wise Grade Distributions (`01_grade_distributions.png`)",
        f"- **Mathematics (`G3`):** Mean = `{g_stats['math']['G3']['mean']}`, SD = `{g_stats['math']['G3']['std']}`, Median = `{g_stats['math']['G3']['median']}`, Pass Rate (`G3 >= 10`) = `{g_stats['math']['G3']['pass_rate_pct']}%`, Zero grades (`G3 = 0`) = `{g_stats['math']['G3']['zero_count']}` (of which `{g_stats['math']['g3_zero_with_g2_zero']}` also had `G2 = 0` and `{g_stats['math']['g3_zero_with_g1_gt0']}` scored `G1 > 0`).",
        f"- **Portuguese (`G3`):** Mean = `{g_stats['por']['G3']['mean']}`, SD = `{g_stats['por']['G3']['std']}`, Median = `{g_stats['por']['G3']['median']}`, Pass Rate (`G3 >= 10`) = `{g_stats['por']['G3']['pass_rate_pct']}%`, Zero grades (`G3 = 0`) = `{g_stats['por']['G3']['zero_count']}` (of which `{g_stats['por']['g3_zero_with_g2_zero']}` also had `G2 = 0` and `{g_stats['por']['g3_zero_with_g1_gt0']}` scored `G1 > 0`).",
        "- **Interpretation:** Portuguese exhibits higher average performance and a substantially higher pass rate than Mathematics, whereas Mathematics has wider dispersion and a notable spike at `G3 = 0`.",
        "",
        "### 3.2 Gender & Age Distributions (`02_gender_age_distributions.png`)",
    ]

    for subj in ("math", "por"):
        label = SUBJECT_LABELS[subj]
        st = eda_results["gender_age"]["stats"][subj]["sex_test"]
        ac = eda_results["gender_age"]["stats"][subj]["age_corr"]
        lines.append(
            f"- **{label} — Sex:** `{st['group_a']}` (n={st['n_a']}, mean={st['mean_a']}, median={st['median_a']}, pass={st['pass_a']}%) vs "
            f"`{st['group_b']}` (n={st['n_b']}, mean={st['mean_b']}, median={st['median_b']}, pass={st['pass_b']}%); "
            f"Mann-Whitney U p-value = `{st['p_value']:.4f}`."
        )
        lines.append(
            f"- **{label} — Age:** Spearman rho = `{ac['spearman_rho']}` (p = `{ac['spearman_p']:.4f}`), Pearson r = `{ac['pearson_r']}` (p = `{ac['pearson_p']:.4f}`)."
        )

    lines.extend([
        "- **Interpretation:** Older students tend to score lower on average, partly reflecting grade retention (prior failures) rather than age itself causing lower achievement.",
        "",
        "### 3.3 Study Time vs Final Grades (`03_studytime_vs_grades.png`)",
    ])
    for subj in ("math", "por"):
        label = SUBJECT_LABELS[subj]
        st_info = eda_results["studytime"]["stats"][subj]
        means_str = ", ".join(f"level {r['studytime']}={r['mean']} (n={r['count']})" for r in st_info["group_stats"])
        lines.append(
            f"- **{label}:** Mean G3 by level: {means_str}; Spearman rho = `{st_info['corr']['spearman_rho']}` (p = `{st_info['corr']['spearman_p']:.4f}`), Kruskal-Wallis p = `{st_info['kruskal']['p_value']:.4f}`."
        )

    lines.extend([
        "",
        "### 3.4 Absences vs Final Grades (`04_absences_vs_grades.png`)",
    ])
    for subj in ("math", "por"):
        label = SUBJECT_LABELS[subj]
        ab = eda_results["absences"]["stats"][subj]
        lines.append(
            f"- **{label}:** All rows Spearman rho = `{ab['corr_all']['spearman_rho']}` (p = `{ab['corr_all']['spearman_p']:.4f}`), "
            f"Pearson r = `{ab['corr_all']['pearson_r']}`; excluding `G3 = 0`: Spearman rho = `{ab['corr_nonzero_g3']['spearman_rho']}` (p = `{ab['corr_nonzero_g3']['spearman_p']:.4f}`). "
            f"Mean absences for `G3 = 0` students = `{ab['zero_g3_mean_absences']}` vs `{ab['nonzero_g3_mean_absences']}` for `G3 > 0`."
        )
    lines.append(
        "- **Interpretation Note (`G3 = 0`):** All students with `G3 = 0` have `0` recorded absences; the underlying reason for `G3 = 0` with zero recorded absences is **unknown** from the dataset and must not be interpreted as confirmed dropout or non-attendance."
    )

    lines.extend([
        "",
        "### 3.5 Previous Failures vs Final Grades (`05_failures_vs_grades.png`)",
    ])
    for subj in ("math", "por"):
        label = SUBJECT_LABELS[subj]
        fl = eda_results["failures"]["stats"][subj]
        detail = ", ".join(f"{r['failures']} failures: mean={r['mean']}, pass={r['pass_rate_pct']}% (n={r['count']})" for r in fl["group_stats"])
        lines.append(
            f"- **{label}:** {detail}; Spearman rho = `{fl['corr']['spearman_rho']}` (p = `{fl['corr']['spearman_p']:.2e}`)."
        )

    lines.extend([
        "",
        "### 3.6 Parental Education vs Student Performance (`06_parental_education_vs_grades.png`)",
    ])
    for subj in ("math", "por"):
        label = SUBJECT_LABELS[subj]
        pe = eda_results["parental_edu"]["stats"][subj]
        lines.append(
            f"- **{label}:** Mother's education (`Medu`) Spearman rho = `{pe['Medu']['corr']['spearman_rho']}` (p = `{pe['Medu']['corr']['spearman_p']:.4f}`); "
            f"Father's education (`Fedu`) Spearman rho = `{pe['Fedu']['corr']['spearman_rho']}` (p = `{pe['Fedu']['corr']['spearman_p']:.4f}`)."
        )

    lines.extend([
        "",
        "### 3.7 Family Support, School Support & Paid Classes (`07_support_and_paid_vs_grades.png`)",
    ])
    for subj in ("math", "por"):
        label = SUBJECT_LABELS[subj]
        sp = eda_results["support_paid"]["stats"][subj]
        for col in ("schoolsup", "famsup", "paid"):
            t = sp[col]
            lines.append(
                f"- **{label} (`{col}`):** `{t['group_a']}` (n={t['n_a']}, mean={t['mean_a']}) vs `{t['group_b']}` (n={t['n_b']}, mean={t['mean_b']}), "
                f"Mann-Whitney p = `{t['p_value']:.4f}`."
            )
    lines.append("- **Correlation vs Causation Note:** Receiving `schoolsup` is associated with *lower* mean grades in both subjects, which reflects **selection / intervention bias** (academically struggling students are more likely to be enrolled in extra school support), not a harmful effect of support.")

    lines.extend([
        "",
        "### 3.8 Internet Access & Extracurricular Activities (`08_internet_activities_vs_grades.png`)",
    ])
    for subj in ("math", "por"):
        label = SUBJECT_LABELS[subj]
        ia = eda_results["internet_activities"]["stats"][subj]
        for col in ("internet", "activities"):
            t = ia[col]
            lines.append(
                f"- **{label} (`{col}`):** `{t['group_a']}` (n={t['n_a']}, mean={t['mean_a']}) vs `{t['group_b']}` (n={t['n_b']}, mean={t['mean_b']}), "
                f"Mann-Whitney p = `{t['p_value']:.4f}`."
            )

    lines.extend([
        "",
        "### 3.9 Alcohol Consumption vs Academic Performance (`09_alcohol_vs_grades.png`)",
    ])
    for subj in ("math", "por"):
        label = SUBJECT_LABELS[subj]
        al = eda_results["alcohol"]["stats"][subj]
        lines.append(
            f"- **{label}:** `Dalc` Spearman rho = `{al['Dalc']['corr']['spearman_rho']}` (p = `{al['Dalc']['corr']['spearman_p']:.4f}`); "
            f"`Walc` Spearman rho = `{al['Walc']['corr']['spearman_rho']}` (p = `{al['Walc']['corr']['spearman_p']:.4f}`)."
        )

    lines.extend([
        "",
        "### 3.10 Correlation Structure & G1/G2 Influence (`10_correlation_heatmaps.png`, `11_independent_feature_correlations.png`)",
        f"- **Mathematics Prior-Grade Dominance:** `G2` vs `G3` Pearson r = `{corr_res['grade_autocorrelations']['math']['g2_g3_pearson']['pearson_r']}` (Spearman rho = `{corr_res['grade_autocorrelations']['math']['g2_g3_spearman']}`); "
        f"`G1` vs `G3` Pearson r = `{corr_res['grade_autocorrelations']['math']['g1_g3_pearson']['pearson_r']}` (Spearman rho = `{corr_res['grade_autocorrelations']['math']['g1_g3_spearman']}`).",
        f"- **Portuguese Prior-Grade Dominance:** `G2` vs `G3` Pearson r = `{corr_res['grade_autocorrelations']['por']['g2_g3_pearson']['pearson_r']}` (Spearman rho = `{corr_res['grade_autocorrelations']['por']['g2_g3_spearman']}`); "
        f"`G1` vs `G3` Pearson r = `{corr_res['grade_autocorrelations']['por']['g1_g3_pearson']['pearson_r']}` (Spearman rho = `{corr_res['grade_autocorrelations']['por']['g1_g3_spearman']}`).",
        "- **Why G1 and G2 Are Separated:** Because `G1` and `G2` are earlier term grades from the same school year, they dominate variance in `G3`. Chart 11 isolates the remaining 13 independent numeric features so behavioral, family, and demographic relationships can be evaluated transparently without being masked by prior term grades.",
        "",
        "#### Top Independent Numeric Correlations with G3 (Excluding G1 & G2)",
        "",
        "##### Mathematics",
        _df_to_markdown_table(pd.DataFrame(corr_res["independent_correlations"]["math"]).head(6)),
        "",
        "##### Portuguese",
        _df_to_markdown_table(pd.DataFrame(corr_res["independent_correlations"]["por"]).head(6)),
        "",
        "---",
        "",
        "## 4. Analytical Limitations",
        "- **Observational Cross-Sectional Data:** Correlations and group differences identify associations, not causal effects (e.g., `schoolsup` intervention bias).",
        "- **Self-Reported Lifestyle Metrics:** Variables such as `studytime`, `Dalc`, `Walc`, `famrel`, and `health` are self-reported ordinal scales and may contain social-desirability bias.",
        "- **Sample Scope & Size:** Data come from two Portuguese secondary schools (`GP` and `MS`), with `n = 395` (Math) and `n = 649` (Portuguese), and small cell sizes at extreme levels (e.g., `Medu = 0`, `failures = 3`, `Dalc = 5`).",
        "- **Overlap Between Courses:** While the UCI dataset includes students enrolled in both courses, datasets are analyzed separately here to avoid blind merging and duplicate-student inflation.",
        "",
    ])

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
