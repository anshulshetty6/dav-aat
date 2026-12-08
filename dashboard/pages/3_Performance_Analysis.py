"""Page 3 — Deep-Dive Performance Analysis across Behavioral, Family & Lifestyle Drivers."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import dashboard.utils  # noqa: F401
from dashboard.utils.charts import (
    build_absences_scatter,
    build_factor_boxplot_and_passrate,
    build_group_pass_bar,
)
from dashboard.utils.data_service import (
    CATEGORICAL_VALUE_LABELS,
    ORDINAL_VALUE_LABELS,
    compute_correlation_with_g3,
    compute_group_significance,
    compute_group_stats,
    compute_subject_kpis,
    get_datasets,
)
from dashboard.utils.ui_components import (
    render_callout,
    render_kpi_card,
    render_page_hero,
    render_section_header,
)
from src.config import SUBJECT_LABELS


def _render_factor_pair(
    df: pd.DataFrame,
    col: str,
    title_prefix: str,
    label_map: dict | None = None,
    order: list | None = None,
) -> None:
    """Render side-by-side boxplot, pass-rate bar chart, and statistical test note."""
    c_left, c_right = st.columns(2, gap="large")
    with c_left:
        st.plotly_chart(
            build_factor_boxplot_and_passrate(
                df,
                group_col=col,
                title=f"{title_prefix}: G3 Distribution",
                label_map=label_map,
                order=order,
            ),
            width="stretch",
        )
    with c_right:
        st.plotly_chart(
            build_group_pass_bar(
                df,
                group_col=col,
                title=f"{title_prefix}: Pass Rate (G3 >= 10)",
                label_map=label_map,
            ),
            width="stretch",
        )

    sig = compute_group_significance(df, col)
    stats_tbl = compute_group_stats(df, col)
    if label_map:
        stats_tbl[col] = stats_tbl[col].map(lambda x: f"{x} ({label_map.get(x, x)})")

    c_stat, c_tbl = st.columns([1.0, 1.3], gap="large")
    with c_stat:
        if sig["valid"]:
            p_str = f"{sig['p_value']:.4f}" if sig["p_value"] >= 0.0001 else f"{sig['p_value']:.2e}"
            sig_note = (
                "Statistically significant difference across groups (p < 0.05)."
                if sig["p_value"] < 0.05
                else "No statistically significant group difference at alpha = 0.05."
            )
            render_callout(
                title=f"{sig['test_name']} Significance Test ({col})",
                body=f"Test Statistic = {sig['stat']}  |  p-value = {p_str}. {sig_note}",
                kind="info" if sig["p_value"] < 0.05 else "warn",
            )
    with c_tbl:
        table_height = min(300, max(145, 42 * len(stats_tbl) + 42))
        st.dataframe(stats_tbl, width="stretch", hide_index=True, height=table_height)


render_page_hero(
    eyebrow="Page 3 • Driver Analysis",
    title="Academic Performance Drivers",
    subtitle=(
        "Investigate how study habits, absences, past failures, parental education, family support, "
        "and lifestyle attributes relate to final grades (G3) using separate subject datasets."
    ),
)

try:
    datasets = get_datasets()
except Exception as exc:
    st.error(f"Failed to load datasets: {exc}")
    st.stop()

subject_key = st.radio(
    "Select Subject Dataset (Kept Strictly Separate)",
    options=["math", "por"],
    format_func=lambda k: f"{SUBJECT_LABELS[k]} (n = {len(datasets[k])})",
    horizontal=True,
)
df = datasets[subject_key]
subj_label = SUBJECT_LABELS[subject_key]
kpi = compute_subject_kpis(df)

m1, m2, m3, m4 = st.columns(4)
with m1:
    render_kpi_card("Subject", subj_label, f"n = {kpi['n']} students", accent="blue")
with m2:
    render_kpi_card("Mean G3", f"{kpi['mean_g3']:.2f}", f"Median {kpi['median_g3']:.1f}", accent="sky")
with m3:
    render_kpi_card("Pass Rate", f"{kpi['pass_rate']:.2f}%", f"{kpi['pass_count']} passing", accent="teal")
with m4:
    render_kpi_card("Zero-Grade Records", f"{kpi['g3_zero_count']}", f"{kpi['g3_zero_pct']:.2f}% of dataset", accent="amber")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "Study Habits & Support",
        "Absences vs. Grades",
        "Past Failures",
        "Parental Education & Family",
        "Lifestyle & Academic Factors",
    ]
)

with tab1:
    render_section_header(
        "Weekly Study Time & Academic Support",
        "Evaluate weekly study hours alongside school/family support and paid tutoring.",
    )
    _render_factor_pair(
        df,
        col="studytime",
        title_prefix="Weekly Study Time",
        label_map=ORDINAL_VALUE_LABELS["studytime"],
        order=[1, 2, 3, 4],
    )

    support_col = st.selectbox(
        "Inspect Support / Academic Aspiration Factor",
        options=["schoolsup", "famsup", "paid", "higher"],
        format_func=lambda c: {
            "schoolsup": "Extra School Educational Support (schoolsup)",
            "famsup": "Family Educational Support (famsup)",
            "paid": "Extra Paid Course Classes (paid)",
            "higher": "Wants Higher Education (higher)",
        }[c],
    )
    _render_factor_pair(
        df,
        col=support_col,
        title_prefix=support_col,
        label_map=CATEGORICAL_VALUE_LABELS[support_col],
    )
    if support_col == "schoolsup":
        render_callout(
            title="Important: Selection / Intervention Bias on Extra School Support (schoolsup)",
            body=(
                "Students receiving extra school support (schoolsup = yes) show LOWER mean final grades "
                "in both subjects (Mathematics: 9.43 vs. 10.56, p = 0.0028; Portuguese: 11.28 vs. 11.98, p = 0.0261). "
                "This reflects intervention selection—academically struggling students are enrolled into extra "
                "support—not a harmful causal effect of tutoring."
            ),
            kind="danger",
        )

with tab2:
    render_section_header(
        "Absences vs. Final Grades (G3)",
        "Comparison including all records vs. excluding G3 = 0 records (all of which have 0 absences).",
    )
    st.plotly_chart(build_absences_scatter(df, subj_label), width="stretch")

    corr_all = compute_correlation_with_g3(df, "absences")
    corr_nz = compute_correlation_with_g3(df[df["G3"] > 0], "absences")
    c_all, c_nz = st.columns(2)
    with c_all:
        if corr_all["valid"]:
            render_callout(
                title=f"All {subj_label} Records (n = {len(df)})",
                body=(
                    f"Spearman rho = {corr_all['spearman_rho']:.4f} "
                    f"(p = {corr_all['spearman_p']:.4g}) | "
                    f"Pearson r = {corr_all['pearson_r']:.4f}."
                ),
                kind="info",
            )
    with c_nz:
        if corr_nz["valid"]:
            render_callout(
                title=f"Excluding G3 = 0 Records (n = {len(df[df['G3'] > 0])})",
                body=(
                    f"Spearman rho = {corr_nz['spearman_rho']:.4f} "
                    f"(p = {corr_nz['spearman_p']:.4g}) | "
                    f"Pearson r = {corr_nz['pearson_r']:.4f}. Higher absences consistently associate with lower grades among graded G3 > 0 students."
                ),
                kind="warn",
            )

    render_callout(
        title="G3 = 0 Zero-Absence Anomaly",
        body=(
            f"In {subj_label}, all {kpi['g3_zero_count']} students with G3 = 0 have 0 recorded absences "
            "and G1 > 0. Because the dataset does not record why G3 = 0 occurred, do not treat "
            "those rows as confirmed dropouts or truancy."
        ),
        kind="danger",
    )

with tab3:
    render_section_header(
        "Past Class Failures vs. Final Grade",
        "Prior class failures are the single strongest non-grade negative correlate of G3.",
    )
    _render_factor_pair(
        df,
        col="failures",
        title_prefix="Past Failures",
        order=sorted(df["failures"].unique()),
    )
    fail_corr = compute_correlation_with_g3(df, "failures")
    if fail_corr["valid"]:
        render_callout(
            title="Failures Correlation Summary",
            body=(
                f"{subj_label}: Spearman rho = {fail_corr['spearman_rho']:.4f} "
                f"(p = {fail_corr['spearman_p']:.2e}), Pearson r = {fail_corr['pearson_r']:.4f}."
            ),
            kind="info",
        )

with tab4:
    render_section_header(
        "Parental Education & Family Environment",
        "Mother's education (Medu), Father's education (Fedu), parent jobs, and family relationships.",
    )
    fam_col = st.selectbox(
        "Select Parental / Family Attribute",
        options=["Medu", "Fedu", "Mjob", "Fjob", "guardian", "famrel"],
        format_func=lambda c: {
            "Medu": "Mother's Education (Medu, 0–4)",
            "Fedu": "Father's Education (Fedu, 0–4)",
            "Mjob": "Mother's Occupation (Mjob)",
            "Fjob": "Father's Occupation (Fjob)",
            "guardian": "Primary Guardian",
            "famrel": "Family Relationship Quality (famrel, 1–5)",
        }[c],
    )
    label_map = ORDINAL_VALUE_LABELS.get(fam_col) or CATEGORICAL_VALUE_LABELS.get(fam_col)
    order = sorted(df[fam_col].unique())
    _render_factor_pair(df, col=fam_col, title_prefix=fam_col, label_map=label_map, order=order)

with tab5:
    render_section_header(
        "Lifestyle & Academic Environment Factors",
        "Explore alcohol consumption, social outing frequency, internet access, activities, and health.",
    )
    life_col = st.selectbox(
        "Select Lifestyle / Environment Attribute",
        options=["Dalc", "Walc", "goout", "freetime", "traveltime", "health", "internet", "activities", "romantic"],
        format_func=lambda c: {
            "Dalc": "Workday Alcohol Consumption (Dalc, 1–5)",
            "Walc": "Weekend Alcohol Consumption (Walc, 1–5)",
            "goout": "Going Out with Friends (goout, 1–5)",
            "freetime": "Free Time After School (freetime, 1–5)",
            "traveltime": "Home-to-School Travel Time (traveltime, 1–4)",
            "health": "Current Health Status (health, 1–5)",
            "internet": "Home Internet Access (internet)",
            "activities": "Extracurricular Activities (activities)",
            "romantic": "Romantic Relationship (romantic)",
        }[c],
    )
    label_map = ORDINAL_VALUE_LABELS.get(life_col) or CATEGORICAL_VALUE_LABELS.get(life_col)
    order = sorted(df[life_col].unique())
    _render_factor_pair(df, col=life_col, title_prefix=life_col, label_map=label_map, order=order)
    render_callout(
        title="Self-Reported Ordinal Scales",
        body=(
            "Lifestyle measures (Dalc, Walc, goout, studytime, famrel, health) are self-reported "
            "and observational; associations should not be interpreted as direct causal effects."
        ),
        kind="info",
    )
