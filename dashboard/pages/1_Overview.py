"""Page 1 — Executive Overview comparing Mathematics and Portuguese datasets."""

from __future__ import annotations

import pandas as pd
import streamlit as st

import dashboard.utils  # noqa: F401
from dashboard.utils.charts import (
    build_grade_band_comparison,
    build_period_progression_chart,
    build_subject_grade_overlay,
)
from dashboard.utils.data_service import compute_subject_kpis, get_datasets
from dashboard.utils.ui_components import (
    render_callout,
    render_kpi_card,
    render_page_hero,
    render_section_header,
)


render_page_hero(
    eyebrow="Page 1 • Executive Summary",
    title="Student Performance Overview",
    subtitle=(
        "Course-level benchmark across the UCI Mathematics (395 records) and Portuguese "
        "(649 records) datasets. Both courses are analyzed separately to prevent duplicate-student "
        "inflation across overlapping enrollments."
    ),
)

try:
    datasets = get_datasets()
    math_df = datasets["math"]
    por_df = datasets["por"]
except Exception as exc:
    st.error(f"Failed to load cleaned datasets: {exc}")
    st.stop()

math_kpi = compute_subject_kpis(math_df)
por_kpi = compute_subject_kpis(por_df)

render_section_header(
    "Key Dataset & Academic KPIs",
    "Pass threshold defined as final grade G3 >= 10 on the 0–20 Portuguese grading scale.",
)

c1, c2, c3, c4, c5, c6 = st.columns(6)
with c1:
    render_kpi_card(
        "Math Records",
        f"{math_kpi['n']}",
        "33 attributes • 0 missing",
        accent="blue",
    )
with c2:
    render_kpi_card(
        "Portuguese Records",
        f"{por_kpi['n']}",
        "33 attributes • 0 missing",
        accent="sky",
    )
with c3:
    render_kpi_card(
        "Math Mean G3",
        f"{math_kpi['mean_g3']:.2f}",
        f"Median {math_kpi['median_g3']:.1f} • SD {math_kpi['std_g3']:.2f}",
        accent="blue",
    )
with c4:
    render_kpi_card(
        "Portuguese Mean G3",
        f"{por_kpi['mean_g3']:.2f}",
        f"Median {por_kpi['median_g3']:.1f} • SD {por_kpi['std_g3']:.2f}",
        accent="sky",
    )
with c5:
    render_kpi_card(
        "Math Pass Rate",
        f"{math_kpi['pass_rate']:.2f}%",
        f"{math_kpi['pass_count']} Pass / {math_kpi['fail_count']} Fail",
        accent="amber",
    )
with c6:
    render_kpi_card(
        "Portuguese Pass Rate",
        f"{por_kpi['pass_rate']:.2f}%",
        f"{por_kpi['pass_count']} Pass / {por_kpi['fail_count']} Fail",
        accent="teal",
    )

render_section_header(
    "Grade Distribution & Tier Comparisons",
    "Mathematics shows wider grade dispersion and a sharper spike at G3 = 0 than Portuguese.",
)

col_left, col_right = st.columns(2, gap="large")
with col_left:
    st.plotly_chart(
        build_subject_grade_overlay(math_df, por_df),
        width="stretch",
    )
with col_right:
    st.plotly_chart(
        build_grade_band_comparison(math_df, por_df),
        width="stretch",
    )

render_section_header(
    "Period Progression & Course Summary",
    "Mean performance across First Period (G1), Second Period (G2), and Final Grade (G3).",
)

col_prog, col_tbl = st.columns([1.15, 1.05], gap="large")
with col_prog:
    st.plotly_chart(
        build_period_progression_chart(math_df, por_df),
        width="stretch",
    )

with col_tbl:
    summary_rows = pd.DataFrame(
        [
            {
                "Metric": "Total Student Records",
                "Mathematics": str(math_kpi["n"]),
                "Portuguese": str(por_kpi["n"]),
            },
            {
                "Metric": "Mean G1 / Mean G2",
                "Mathematics": f"{math_kpi['mean_g1']:.2f} / {math_kpi['mean_g2']:.2f}",
                "Portuguese": f"{por_kpi['mean_g1']:.2f} / {por_kpi['mean_g2']:.2f}",
            },
            {
                "Metric": "Mean Final Grade (G3 ± SD)",
                "Mathematics": f"{math_kpi['mean_g3']:.2f} ± {math_kpi['std_g3']:.2f}",
                "Portuguese": f"{por_kpi['mean_g3']:.2f} ± {por_kpi['std_g3']:.2f}",
            },
            {
                "Metric": "Pass Rate (G3 >= 10)",
                "Mathematics": f"{math_kpi['pass_rate']:.2f}%",
                "Portuguese": f"{por_kpi['pass_rate']:.2f}%",
            },
            {
                "Metric": "Zero Final Grades (G3 = 0)",
                "Mathematics": f"{math_kpi['g3_zero_count']} ({math_kpi['g3_zero_pct']:.2f}%)",
                "Portuguese": f"{por_kpi['g3_zero_count']} ({por_kpi['g3_zero_pct']:.2f}%)",
            },
            {
                "Metric": "Mean Recorded Absences",
                "Mathematics": f"{math_kpi['mean_absences']:.2f}",
                "Portuguese": f"{por_kpi['mean_absences']:.2f}",
            },
        ]
    )
    st.dataframe(summary_rows, width="stretch", hide_index=True, height=252)

    render_callout(
        title="Analytical Caveat: Zero-Grade Records (G3 = 0)",
        body=(
            f"All {math_kpi['g3_zero_count']} Mathematics and {por_kpi['g3_zero_count']} Portuguese "
            "records with G3 = 0 have 0 recorded absences and G1 > 0. The underlying cause is "
            "unknown in the UCI dataset and must not be assumed to represent confirmed dropout."
        ),
        kind="warn",
    )
