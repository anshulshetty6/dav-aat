"""Page 2 — Interactive Exploratory Data Analysis (EDA)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

import dashboard.utils  # noqa: F401
from dashboard.utils.charts import (
    apply_dark_layout,
    build_correlation_heatmap,
    build_factor_boxplot_and_passrate,
    build_single_subject_grade_hist,
)
from dashboard.utils.data_service import (
    CATEGORICAL_VALUE_LABELS,
    ORDINAL_VALUE_LABELS,
    compute_correlation_matrix,
    compute_subject_kpis,
    get_datasets,
)
from dashboard.utils.ui_components import (
    render_callout,
    render_kpi_card,
    render_page_hero,
    render_section_header,
)
from src.config import PALETTE, SUBJECT_LABELS


render_page_hero(
    eyebrow="Page 2 • Exploratory Data Analysis",
    title="Interactive Cohort Exploration & Correlations",
    subtitle=(
        "Filter student cohorts separately by subject to examine grade distributions, "
        "demographics, study habits, absences, failures, and correlation structures with or "
        "without prior period grades (G1, G2)."
    ),
)

try:
    datasets = get_datasets()
except Exception as exc:
    st.error(f"Failed to load datasets: {exc}")
    st.stop()

with st.container(border=True):
    f1, f2, f3, f4 = st.columns([1.15, 1.0, 1.0, 1.0])
    with f1:
        subject_key = st.radio(
            "Dataset (Analyzed Separately)",
            options=["math", "por"],
            format_func=lambda k: f"{SUBJECT_LABELS[k]} ({len(datasets[k])} rows)",
            horizontal=True,
        )
    base_df = datasets[subject_key]

    with f2:
        school_sel = st.multiselect(
            "School",
            options=sorted(base_df["school"].unique()),
            default=sorted(base_df["school"].unique()),
        )
    with f3:
        sex_sel = st.multiselect(
            "Sex",
            options=sorted(base_df["sex"].unique()),
            default=sorted(base_df["sex"].unique()),
        )
    with f4:
        address_sel = st.multiselect(
            "Home Address",
            options=sorted(base_df["address"].unique()),
            default=sorted(base_df["address"].unique()),
            format_func=lambda v: CATEGORICAL_VALUE_LABELS["address"].get(v, v),
        )

    f5, f6, f7 = st.columns([1.2, 1.2, 1.1])
    with f5:
        min_age, max_age = int(base_df["age"].min()), int(base_df["age"].max())
        age_range = st.slider(
            "Age Range (years)",
            min_value=min_age,
            max_value=max_age,
            value=(min_age, max_age),
        )
    with f6:
        study_sel = st.multiselect(
            "Weekly Study Time",
            options=sorted(base_df["studytime"].unique()),
            default=sorted(base_df["studytime"].unique()),
            format_func=lambda v: ORDINAL_VALUE_LABELS["studytime"].get(int(v), str(v)),
        )
    with f7:
        exclude_zero_g3 = st.toggle(
            "Exclude G3 = 0 records",
            value=False,
            help="Toggle to inspect distributions without zero-final-grade anomalies.",
        )

filtered_df = base_df[
    base_df["school"].isin(school_sel)
    & base_df["sex"].isin(sex_sel)
    & base_df["address"].isin(address_sel)
    & base_df["age"].between(age_range[0], age_range[1])
    & base_df["studytime"].isin(study_sel)
]
if exclude_zero_g3:
    filtered_df = filtered_df[filtered_df["G3"] > 0]

if filtered_df.empty:
    st.warning("No students match the selected filter criteria. Adjust one or more filters above.")
    st.stop()

kpis = compute_subject_kpis(filtered_df)
k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card(
        "Filtered Cohort",
        f"{kpis['n']} / {len(base_df)}",
        f"{round(kpis['n'] / len(base_df) * 100, 1)}% of {SUBJECT_LABELS[subject_key]}",
        accent="blue",
    )
with k2:
    render_kpi_card(
        "Filtered Mean G3",
        f"{kpis['mean_g3']:.2f}",
        f"Median {kpis['median_g3']:.1f} • SD {kpis['std_g3']:.2f}",
        accent="sky",
    )
with k3:
    render_kpi_card(
        "Filtered Pass Rate",
        f"{kpis['pass_rate']:.1f}%",
        f"{kpis['pass_count']} Pass / {kpis['fail_count']} Fail",
        accent="teal",
    )
with k4:
    render_kpi_card(
        "Mean Absences",
        f"{kpis['mean_absences']:.2f}",
        f"G3 = 0 count: {kpis['g3_zero_count']}",
        accent="amber" if kpis["g3_zero_count"] > 0 else "teal",
    )

render_section_header(
    "Grade Distributions & Demographic Breakdowns",
    "Inspect period scores (G1, G2, G3) and demographic patterns across the selected cohort.",
)

dist_col, demo_col = st.columns(2)
with dist_col:
    grade_metric = st.segmented_control(
        "Select Grade Period",
        options=["G1", "G2", "G3"],
        default="G3",
    ) or "G3"
    st.plotly_chart(
        build_single_subject_grade_hist(filtered_df, subject_key, col=grade_metric),
        width="stretch",
    )

with demo_col:
    demo_attr = st.selectbox(
        "Demographic Breakdown Attribute",
        options=["sex", "school", "address", "famsize", "Pstatus", "age"],
        format_func=lambda c: {
            "sex": "Sex (F vs M)",
            "school": "School (GP vs MS)",
            "address": "Address Type (Urban vs Rural)",
            "famsize": "Family Size (LE3 vs GT3)",
            "Pstatus": "Parental Cohabitation (Together vs Apart)",
            "age": "Student Age (15-22)",
        }[c],
    )
    st.plotly_chart(
        build_factor_boxplot_and_passrate(
            filtered_df,
            group_col=demo_attr,
            title=f"{SUBJECT_LABELS[subject_key]}: G3 by {demo_attr}",
            label_map=CATEGORICAL_VALUE_LABELS.get(demo_attr),
        ),
        width="stretch",
    )

render_section_header(
    "Study Time, Absences & Past Failures",
    "Core academic habit and risk-factor distributions within the filtered subset.",
)

h1, h2, h3 = st.columns(3)
with h1:
    st.plotly_chart(
        build_factor_boxplot_and_passrate(
            filtered_df,
            group_col="studytime",
            title="G3 by Weekly Study Time",
            label_map=ORDINAL_VALUE_LABELS["studytime"],
            order=[1, 2, 3, 4],
        ),
        width="stretch",
    )
with h2:
    abs_hist = px.histogram(
        filtered_df,
        x="absences",
        nbins=25,
        color_discrete_sequence=[PALETTE["sky"]],
    )
    abs_hist.update_traces(marker_line_color="#0F172A", marker_line_width=1)
    abs_hist.update_xaxes(title="Recorded Absences")
    abs_hist.update_yaxes(title="Student Count")
    st.plotly_chart(
        apply_dark_layout(abs_hist, "Absences Distribution (Right-Skewed)", height=370),
        width="stretch",
    )
with h3:
    st.plotly_chart(
        build_factor_boxplot_and_passrate(
            filtered_df,
            group_col="failures",
            title="G3 by Past Class Failures (0–3)",
            order=sorted(filtered_df["failures"].unique()),
        ),
        width="stretch",
    )

render_section_header(
    "Correlation Structure (With vs. Without G1/G2)",
    "Isolating independent numeric features prevents prior-term grades from masking behavioral relationships.",
)

ctrl1, ctrl2 = st.columns([1.3, 1.0])
with ctrl1:
    corr_scope = st.radio(
        "Feature Scope",
        options=["independent", "all"],
        format_func=lambda v: (
            "Independent Features Only (13 numeric cols, excluding G1 & G2)"
            if v == "independent"
            else "All Numeric Features (16 cols, including G1 & G2)"
        ),
        horizontal=True,
    )
with ctrl2:
    corr_method = st.radio(
        "Correlation Method",
        options=["spearman", "pearson"],
        format_func=lambda m: "Spearman Rank (rho)" if m == "spearman" else "Pearson Linear (r)",
        horizontal=True,
    )

corr_df = compute_correlation_matrix(
    filtered_df,
    include_prior_grades=(corr_scope == "all"),
    method=corr_method,
)
st.plotly_chart(
    build_correlation_heatmap(
        corr_df,
        f"{SUBJECT_LABELS[subject_key]}: {corr_method.title()} Correlation Matrix "
        f"({'All 16 Numeric' if corr_scope == 'all' else '13 Independent Features'})",
    ),
    width="stretch",
)

if len(filtered_df) >= 3:
    top_corr = (
        corr_df["G3"]
        .drop(labels=["G3"], errors="ignore")
        .dropna()
        .sort_values(key=lambda s: s.abs(), ascending=False)
        .reset_index()
    )
    top_corr.columns = ["Feature", f"{corr_method.title()} Correlation with G3"]
    with st.expander("View Ranked Correlations with G3 Table"):
        st.dataframe(top_corr, width="stretch", hide_index=True)

render_callout(
    title="Observational Data Reminder",
    body=(
        "Correlations observed here reflect statistical associations in the filtered cohort. "
        "They do not prove causal impact, and extreme values (e.g., high absences or G3 = 0) "
        "are retained intentionally as authentic student records."
    ),
    kind="info",
)
