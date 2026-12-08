"""Page 5 — Consolidated Phase 2–4 Insights, Model Diagnostics & Analytical Caveats."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import dashboard.utils  # noqa: F401
from dashboard.utils.charts import apply_dark_layout
from dashboard.utils.data_service import (
    get_datasets,
    get_eda_summary,
    get_final_model_summary_df,
    get_model_comparison_df,
)
from dashboard.utils.ui_components import (
    render_callout,
    render_kpi_card,
    render_page_hero,
    render_section_header,
)
from src.config import PALETTE


render_page_hero(
    eyebrow="Page 5 • Verified Research Findings",
    title="Analytical Insights, Model Behavior & Safeguards",
    subtitle=(
        "Consolidated findings from Phases 2–4 summarizing early vs. mid-year prediction accuracy, "
        "G1/G2 dominance, classification Fail-specificity limitations, non-causality, and the G3 = 0 anomaly."
    ),
)

try:
    datasets = get_datasets()
    comp_df = get_model_comparison_df()
    final_df = get_final_model_summary_df()
    eda_summary = get_eda_summary()
except Exception as exc:
    st.error(f"Failed to load verified report artifacts: {exc}")
    st.stop()

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card(
        "Early vs Mid-Year R²",
        "0.21 → 0.80–0.84",
        "Adding G1 & G2 quadruples explained variance",
        accent="blue",
    )
with k2:
    render_kpi_card(
        "G2 Split Importance",
        "80.5% / 89.1%",
        "Math / Portuguese Mid-Year RF share",
        accent="sky",
    )
with k3:
    render_kpi_card(
        "Early Fail Specificity",
        "11.5% / 20.0%",
        "Math / Portuguese CV winners miss 80–88% of Fails",
        accent="rose",
    )
with k4:
    math_z = int((datasets["math"]["G3"] == 0).sum())
    por_z = int((datasets["por"]["G3"] == 0).sum())
    render_kpi_card(
        "G3 = 0 Records",
        f"{math_z} Math / {por_z} Por",
        "All have 0 recorded absences (cause unknown)",
        accent="amber",
    )

render_section_header(
    "1. Early (Model A) vs. Mid-Year (Model B) Performance",
    "All 8 CV-selected final models benchmarked strictly on held-out 20% test partitions.",
)

reg_final = final_df[final_df["task"] == "Regression"].copy()
reg_final["label"] = reg_final["subject"] + "<br>" + reg_final["scenario"].str.replace(": ", "<br>")

cls_comp = comp_df[comp_df["task"] == "Classification"].copy()
cls_comp["fail_specificity"] = cls_comp["tn"] / (cls_comp["tn"] + cls_comp["fp"])
cls_comp["majority_baseline"] = (cls_comp["fn"] + cls_comp["tp"]) / cls_comp["n_test"]

c_reg, c_cls = st.columns(2, gap="large")
with c_reg:
    reg_fig = go.Figure()
    reg_fig.add_trace(
        go.Bar(
            x=reg_final["label"],
            y=reg_final["cv_primary_mean"],
            name="5-Fold Train CV RMSE",
            marker_color=PALETTE["sky"],
            text=reg_final["cv_primary_mean"].map(lambda v: f"{v:.2f}"),
            textposition="inside",
            insidetextanchor="end",
            textfont=dict(size=10, color="#090E1A"),
        )
    )
    reg_fig.add_trace(
        go.Bar(
            x=reg_final["label"],
            y=reg_final["test_rmse"],
            name="Held-Out Test RMSE",
            marker_color=PALETTE["blue"],
            text=reg_final["test_rmse"].map(lambda v: f"{v:.2f}"),
            textposition="inside",
            insidetextanchor="end",
            textfont=dict(size=10, color="#F8FAFC"),
        )
    )
    reg_fig.update_layout(
        barmode="group",
        bargap=0.28,
        bargroupgap=0.14,
        yaxis_title="RMSE in Grade Points (Lower = Better)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    reg_fig.update_yaxes(range=[0, 5.0])
    st.plotly_chart(
        apply_dark_layout(reg_fig, "Regression CV Winners: Early vs. Mid-Year RMSE", height=445),
        width="stretch",
    )

with c_cls:
    cls_final = final_df[final_df["task"] == "Classification"].copy()
    cls_final["label"] = cls_final["subject"] + "<br>" + cls_final["scenario"].str.replace(": ", "<br>")
    cls_fig = go.Figure()
    cls_fig.add_trace(
        go.Bar(
            x=cls_final["label"],
            y=cls_final["test_accuracy"] * 100,
            name="Test Accuracy (%)",
            marker_color=PALETTE["blue"],
            text=(cls_final["test_accuracy"] * 100).map(lambda v: f"{v:.1f}%"),
            textposition="inside",
            insidetextanchor="end",
            textfont=dict(size=10, color="#F8FAFC"),
        )
    )
    cls_fig.add_trace(
        go.Bar(
            x=cls_final["label"],
            y=cls_final["fail_specificity"] * 100,
            name="Fail Specificity / TNR (%)",
            marker_color=PALETTE["rose"],
            text=(cls_final["fail_specificity"] * 100).map(lambda v: f"{v:.1f}%"),
            textposition="inside",
            insidetextanchor="end",
            textfont=dict(size=10, color="#F8FAFC"),
        )
    )
    cls_fig.add_trace(
        go.Scatter(
            x=cls_final["label"],
            y=cls_final["majority_baseline"] * 100,
            mode="markers+lines",
            name="Majority-Class Baseline (%)",
            line=dict(color=PALETTE["amber"], dash="dash", width=2),
            marker=dict(size=9, color=PALETTE["amber"]),
        )
    )
    cls_fig.update_layout(
        barmode="group",
        bargap=0.28,
        bargroupgap=0.14,
        yaxis_title="Percentage (%)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    cls_fig.update_yaxes(range=[0, 108])
    st.plotly_chart(
        apply_dark_layout(cls_fig, "Classification: Accuracy vs. Fail Specificity & Baseline", height=445),
        width="stretch",
    )

with st.expander("View Complete CV-Selected Final Models Summary Table (8 Winners)"):
    display_cols = [
        "subject",
        "task",
        "scenario",
        "selected_model",
        "cv_primary_metric",
        "cv_primary_mean",
        "test_rmse",
        "test_r2",
        "test_accuracy",
        "test_f1",
        "fail_specificity",
        "selection_rationale",
    ]
    st.dataframe(final_df[display_cols], width="stretch", hide_index=True)

render_section_header(
    "2. Why G1 & G2 Transform Mid-Year Predictions",
    "Cumulative course mastery dominates variance in G3.",
)

g_left, g_right = st.columns([1.15, 1.0], gap="large")
with g_left:
    imp_share_df = pd.DataFrame(
        [
            {"Subject": "Mathematics (Model B RF)", "Component": "G2 (Second Period)", "Share": 80.45},
            {"Subject": "Mathematics (Model B RF)", "Component": "G1 (First Period)", "Share": 0.49},
            {"Subject": "Mathematics (Model B RF)", "Component": "All Other 30 Features", "Share": 19.06},
            {"Subject": "Portuguese (Model B RF)", "Component": "G2 (Second Period)", "Share": 89.13},
            {"Subject": "Portuguese (Model B RF)", "Component": "G1 (First Period)", "Share": 1.45},
            {"Subject": "Portuguese (Model B RF)", "Component": "All Other 30 Features", "Share": 9.43},
        ]
    )
    share_fig = go.Figure()
    for comp, color in [
        ("G2 (Second Period)", PALETTE["blue"]),
        ("G1 (First Period)", PALETTE["sky"]),
        ("All Other 30 Features", PALETTE["slate"]),
    ]:
        sub = imp_share_df[imp_share_df["Component"] == comp]
        share_fig.add_trace(
            go.Bar(
                x=sub["Subject"],
                y=sub["Share"],
                name=comp,
                marker_color=color,
                text=sub["Share"].map(lambda v: f"{v:.1f}%"),
                textposition="inside",
            )
        )
    share_fig.update_layout(
        barmode="stack",
        yaxis_title="Random Forest Importance Share (%)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    st.plotly_chart(
        apply_dark_layout(share_fig, "Mid-Year Random Forest Split Importance Shift", height=390),
        width="stretch",
    )

with g_right:
    render_callout(
        title="Why Prior Grades (G1 & G2) Are Essential—and Separated",
        body=(
            "G1 and G2 correlate strongly with G3 (Mathematics: G2 Pearson r = 0.9049, G1 r = 0.8015; "
            "Portuguese: G2 r = 0.9185, G1 r = 0.8264). In Model B, G2 absorbs 80.45% (Math) and 89.13% "
            "(Portuguese) of Random Forest importance, dropping test RMSE from 4.02 -> 2.00 (Math) and "
            "2.78 -> 1.23 (Portuguese). However, when studying demographic, family, and lifestyle drivers "
            "in Model A or EDA, G1/G2 must be excluded so they do not mask independent predictors like "
            "prior failures and absences."
        ),
        kind="info",
    )

render_section_header(
    "3. Critical Methodological Caveats & Limitations",
    "Required safeguards for interpreting academic analytics and ML outputs responsibly.",
)

s_col1, s_col2 = st.columns(2)
with s_col1:
    render_callout(
        title="Classification Fail-Specificity & Class Imbalance",
        body=(
            "Pass accounts for 67.09% (53/79) of Mathematics and 84.62% (110/130) of Portuguese test rows. "
            "In Model A (Early), all classifiers fall BELOW the majority-class accuracy baseline (Math: 0.6582 "
            "vs 0.6709; Portuguese: 0.7769–0.8154 vs 0.8462) and suffer severe minority-class blindness "
            "(Math Fail Specificity: 0.1154–0.3462; Portuguese: 0.1500–0.2500, missing 65%–88% of failing students). "
            "Mid-Year models recover Fail Specificity to 0.8846–0.9231 (Math) and 0.6500–0.7000 (Portuguese)."
        ),
        kind="danger",
    )
    render_callout(
        title="G3 = 0 Anomaly (Unknown Underlying Cause)",
        body=(
            "38 Mathematics records and 15 Portuguese records have G3 = 0, and ALL of them also have "
            "0 recorded absences and G1 > 0. The dataset gives no reason (e.g., administrative exclusion, "
            "missed final exam, withdrawal), so G3 = 0 must NEVER be labeled confirmed dropout or truancy. "
            "Excluding the 5 Math and 2 Portuguese G3 = 0 test cases reduces Model B test RMSE from "
            "2.003 -> 1.521 (Math) and 1.233 -> 0.869 (Portuguese)."
        ),
        kind="warn",
    )

with s_col2:
    render_callout(
        title="Correlation & Feature Importance Are Not Causation",
        body=(
            "High feature importance (e.g., absences, failures, school, or Mjob) reflects statistical "
            "predictive utility inside observational records—not causal proof that changing one attribute "
            "will raise grades. For instance, extra school support (schoolsup = yes) associates with LOWER "
            "mean G3 in both courses (Math: 9.43 vs 10.56, p = 0.0028) due to intervention selection bias, "
            "and older student age negatively correlates with grades partly due to prior grade retention."
        ),
        kind="info",
    )
    render_callout(
        title="Small Sample & Generalization Limits",
        body=(
            "An 80/20 split leaves 79 Math and 130 Portuguese test observations, causing mild rank swaps "
            "between 5-fold CV winners and single-split test leaders (e.g., Math Early RF vs. GB). Model "
            "selection stays anchored to training-only 5-fold CV to prevent overfitting test-set noise. "
            "Additionally, Model A's early prediction ceiling (R² ~ 0.21) reflects unmeasured factors "
            "such as motivation, teaching quality, and exam difficulty."
        ),
        kind="info",
    )
