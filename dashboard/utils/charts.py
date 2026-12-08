"""Reusable Plotly visualization builders styled with src.config.PALETTE."""

from __future__ import annotations

from typing import Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

import dashboard.utils  # noqa: F401
from dashboard.utils.data_service import GRADE_BAND_ORDER, compute_group_stats
from src.config import PALETTE, PASS_THRESHOLD, SUBJECT_LABELS

CHART_BG = "rgba(17, 28, 51, 0.72)"
PAPER_BG = "rgba(0, 0, 0, 0)"
GRID_COLOR = "rgba(100, 116, 139, 0.24)"
TEXT_COLOR = "#F1F5F9"
MUTED_TEXT = "#B8C7DA"


def apply_dark_layout(
    fig: go.Figure,
    title: str = "",
    height: int = 420,
    top_margin: int | None = None,
) -> go.Figure:
    """Apply consistent dark-navy SaaS styling to any Plotly figure."""
    has_h_legend = getattr(fig.layout.legend, "orientation", None) == "h"
    computed_top = top_margin if top_margin is not None else (76 if (title and has_h_legend) else (56 if title else 30))
    fig.update_layout(
        autosize=True,
        title=dict(
            text=title,
            font=dict(size=16, color="#FFFFFF", family="Inter, sans-serif"),
            x=0.01,
            xanchor="left",
            y=0.97,
            yanchor="top",
        ),
        height=height,
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=CHART_BG,
        font=dict(color=TEXT_COLOR, family="Inter, sans-serif", size=13),
        margin=dict(l=52, r=26, t=computed_top, b=52),
        legend=dict(
            bgcolor="rgba(15, 23, 42, 0.84)",
            bordercolor="rgba(71, 85, 105, 0.75)",
            borderwidth=1,
            font=dict(color=TEXT_COLOR, size=12),
        ),
        hoverlabel=dict(
            bgcolor="#0F172A",
            bordercolor=PALETTE["sky"],
            font=dict(color="#FFFFFF", size=12.5),
        ),
    )
    fig.update_xaxes(
        gridcolor=GRID_COLOR,
        zerolinecolor=GRID_COLOR,
        linecolor="rgba(71, 85, 105, 0.75)",
        tickfont=dict(color=MUTED_TEXT, size=12),
        title_font=dict(color=TEXT_COLOR, size=13),
    )
    fig.update_yaxes(
        gridcolor=GRID_COLOR,
        zerolinecolor=GRID_COLOR,
        linecolor="rgba(71, 85, 105, 0.75)",
        tickfont=dict(color=MUTED_TEXT, size=12),
        title_font=dict(color=TEXT_COLOR, size=13),
    )
    return fig


def build_subject_grade_overlay(math_df: pd.DataFrame, por_df: pd.DataFrame) -> go.Figure:
    """Overlaid percentage histogram comparing Mathematics and Portuguese G3 distributions."""
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=math_df["G3"],
            name=f"Mathematics (n={len(math_df)})",
            histnorm="percent",
            xbins=dict(start=-0.5, end=20.5, size=1),
            marker_color=PALETTE["blue"],
            opacity=0.68,
        )
    )
    fig.add_trace(
        go.Histogram(
            x=por_df["G3"],
            name=f"Portuguese (n={len(por_df)})",
            histnorm="percent",
            xbins=dict(start=-0.5, end=20.5, size=1),
            marker_color=PALETTE["sky"],
            opacity=0.58,
        )
    )
    fig.add_vline(
        x=PASS_THRESHOLD - 0.5,
        line_dash="dash",
        line_color=PALETTE["amber"],
        annotation_text="Pass Threshold (G3 >= 10)",
        annotation_position="top left",
        annotation_yshift=6,
        annotation_font=dict(color=PALETTE["amber"], size=11.5),
    )
    fig.update_layout(
        barmode="overlay",
        xaxis_title="Final Grade (G3)",
        yaxis_title="Share of Students (%)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return apply_dark_layout(fig, "Final Grade (G3) Distribution: Mathematics vs. Portuguese", height=445)


def build_grade_band_comparison(math_df: pd.DataFrame, por_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing grade-band percentages across subjects."""
    rows = []
    for subj, df in [("Mathematics", math_df), ("Portuguese", por_df)]:
        counts = df["grade_band"].value_counts(normalize=True).mul(100).round(2)
        raw_counts = df["grade_band"].value_counts()
        for band in GRADE_BAND_ORDER:
            rows.append(
                {
                    "Subject": subj,
                    "Grade Band": band,
                    "Percentage": float(counts.get(band, 0.0)),
                    "Count": int(raw_counts.get(band, 0)),
                }
            )
    band_df = pd.DataFrame(rows)
    fig = px.bar(
        band_df,
        x="Grade Band",
        y="Percentage",
        color="Subject",
        barmode="group",
        text=band_df["Percentage"].map(lambda v: f"{v:.1f}%"),
        custom_data=["Count"],
        color_discrete_map={"Mathematics": PALETTE["blue"], "Portuguese": PALETTE["teal"]},
    )
    fig.update_traces(
        textposition="outside",
        textfont=dict(size=11, color=TEXT_COLOR),
        hovertemplate="%{x}<br>%{fullData.name}: %{y:.1f}% (n=%{customdata[0]})<extra></extra>",
    )
    fig.update_layout(
        bargap=0.26,
        bargroupgap=0.14,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    fig.update_yaxes(range=[0, max(band_df["Percentage"].max() * 1.24, 10)], title="Students (%)")
    return apply_dark_layout(fig, "Academic Performance Tiers by Subject", height=445)


def build_period_progression_chart(math_df: pd.DataFrame, por_df: pd.DataFrame) -> go.Figure:
    """Mean grade trajectory across G1, G2, and G3 for both subjects."""
    periods = ["G1", "G2", "G3"]
    fig = go.Figure()
    for label, df, color in [
        ("Mathematics", math_df, PALETTE["blue"]),
        ("Portuguese", por_df, PALETTE["sky"]),
    ]:
        means = [round(float(df[p].mean()), 2) for p in periods]
        stds = [round(float(df[p].std(ddof=1)), 2) for p in periods]
        fig.add_trace(
            go.Scatter(
                x=periods,
                y=means,
                mode="lines+markers+text",
                name=label,
                line=dict(color=color, width=3),
                marker=dict(size=10, color=color, line=dict(width=2, color="#0F172A")),
                text=[f"{m:.2f}" for m in means],
                textposition="top center",
                customdata=stds,
                hovertemplate="%{x}: Mean %{y:.2f} (SD %{customdata:.2f})<extra>%{fullData.name}</extra>",
            )
        )
    fig.add_hline(y=PASS_THRESHOLD, line_dash="dot", line_color=PALETTE["amber"])
    fig.update_layout(
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    fig.update_yaxes(range=[8.5, 13.8], title="Mean Grade (0-20 Scale)")
    return apply_dark_layout(fig, "Term-by-Term Grade Trajectory (G1 -> G2 -> G3)", height=395)


def build_single_subject_grade_hist(df: pd.DataFrame, subject_key: str, col: str = "G3") -> go.Figure:
    """Histogram of G1, G2, or G3 for filtered EDA subset."""
    color_map = {"G1": PALETTE["sky"], "G2": PALETTE["teal"], "G3": PALETTE["blue"]}
    fig = px.histogram(
        df,
        x=col,
        nbins=21,
        color_discrete_sequence=[color_map.get(col, PALETTE["blue"])],
    )
    fig.update_traces(xbins=dict(start=-0.5, end=20.5, size=1), marker_line_color="#0F172A", marker_line_width=1)
    fig.add_vline(x=PASS_THRESHOLD - 0.5, line_dash="dash", line_color=PALETTE["amber"])
    fig.update_xaxes(title=f"{col} Score (0-20)", dtick=2)
    fig.update_yaxes(title="Student Count")
    return apply_dark_layout(fig, f"{SUBJECT_LABELS[subject_key]}: {col} Distribution (n={len(df)})", height=390)


def build_correlation_heatmap(corr_df: pd.DataFrame, title: str) -> go.Figure:
    """Interactive correlation heatmap styled cleanly on dark navy."""
    fig = px.imshow(
        corr_df,
        zmin=-1,
        zmax=1,
        text_auto=".2f",
        color_continuous_scale=[
            [0.0, PALETTE["rose"]],
            [0.5, "#1E293B"],
            [1.0, PALETTE["sky"]],
        ],
        aspect="auto",
    )
    fig.update_traces(textfont=dict(size=11, color="#FFFFFF"))
    fig.update_layout(coloraxis_colorbar=dict(title="Corr", tickfont=dict(color=TEXT_COLOR, size=11)))
    return apply_dark_layout(fig, title, height=580)


def build_factor_boxplot_and_passrate(
    df: pd.DataFrame,
    group_col: str,
    title: str,
    label_map: Dict[Any, str] | None = None,
    order: List[Any] | None = None,
) -> go.Figure:
    """Box plot of G3 by category/ordinal level with mean annotations."""
    plot_df = df.copy()
    if label_map is not None:
        if order is not None:
            cat_order = [label_map[k] for k in order if k in label_map]
        else:
            cat_order = [label_map[k] for k in sorted(plot_df[group_col].unique()) if k in label_map]
        plot_df["_group_label"] = plot_df[group_col].map(lambda x: label_map.get(x, str(x)))
        x_col = "_group_label"
    else:
        cat_order = order if order is not None else sorted(plot_df[group_col].unique())
        x_col = group_col

    fig = px.box(
        plot_df,
        x=x_col,
        y="G3",
        color=x_col,
        category_orders={x_col: cat_order},
        points="outliers",
        color_discrete_sequence=[
            PALETTE["blue"],
            PALETTE["sky"],
            PALETTE["teal"],
            PALETTE["amber"],
            PALETTE["rose"],
        ],
    )
    fig.add_hline(y=PASS_THRESHOLD, line_dash="dash", line_color=PALETTE["amber"])
    fig.update_layout(showlegend=False, xaxis_title=group_col, yaxis_title="Final Grade (G3)")
    return apply_dark_layout(fig, title, height=400)


def build_group_pass_bar(
    df: pd.DataFrame,
    group_col: str,
    title: str,
    label_map: Dict[Any, str] | None = None,
) -> go.Figure:
    """Bar chart of Pass Rate (%) and Mean G3 across levels of a feature."""
    stats_df = compute_group_stats(df, group_col)
    if label_map is not None:
        stats_df["label"] = stats_df[group_col].map(lambda x: label_map.get(x, str(x)))
    else:
        stats_df["label"] = stats_df[group_col].astype(str)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=stats_df["label"],
            y=stats_df["pass_rate_pct"],
            text=stats_df.apply(lambda r: f"{r['pass_rate_pct']:.1f}% (n={int(r['count'])})", axis=1),
            textposition="outside",
            textfont=dict(size=11, color=TEXT_COLOR),
            marker_color=PALETTE["teal"],
            customdata=stats_df[["mean", "median"]],
            hovertemplate="%{x}<br>Pass Rate: %{y:.1f}%<br>Mean G3: %{customdata[0]:.2f}<br>Median G3: %{customdata[1]:.1f}<extra></extra>",
        )
    )
    fig.update_yaxes(range=[0, 118], title="Pass Rate (%)")
    fig.update_xaxes(title=group_col)
    return apply_dark_layout(fig, title, height=400)


def build_absences_scatter(df: pd.DataFrame, subject_label: str) -> go.Figure:
    """Scatter plot of absences vs G3 highlighting G3=0 records."""
    plot_df = df.copy()
    plot_df["record_group"] = plot_df["G3"].apply(
        lambda v: "Zero Grade (G3 = 0, Unknown Cause)" if v == 0 else "Non-Zero Grade (G3 > 0)"
    )
    fig = px.scatter(
        plot_df,
        x="absences",
        y="G3",
        color="record_group",
        color_discrete_map={
            "Non-Zero Grade (G3 > 0)": PALETTE["sky"],
            "Zero Grade (G3 = 0, Unknown Cause)": PALETTE["rose"],
        },
        opacity=0.8,
        hover_data=["G1", "G2", "failures", "studytime"],
    )
    fig.add_hline(y=PASS_THRESHOLD, line_dash="dash", line_color=PALETTE["amber"])
    fig.update_layout(
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, title_text=""),
    )
    fig.update_xaxes(title="Recorded Absences")
    fig.update_yaxes(title="Final Grade (G3)", range=[-1, 21])
    return apply_dark_layout(fig, f"{subject_label}: Absences vs. Final Grade (G3)", height=420)


def build_feature_importance_bar(imp_df: pd.DataFrame, title: str, top_n: int = 12) -> go.Figure:
    """Horizontal bar chart of top aggregated feature importances."""
    sub = imp_df.head(top_n).sort_values("importance_pct", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=sub["importance_pct"],
            y=sub["feature"],
            orientation="h",
            text=sub["importance_pct"].map(lambda v: f"{v:.1f}%"),
            textposition="outside",
            textfont=dict(size=11, color=TEXT_COLOR),
            marker_color=PALETTE["sky"],
            customdata=sub["description"],
            hovertemplate="<b>%{y}</b><br>Importance: %{x:.2f}%<br>%{customdata}<extra></extra>",
        )
    )
    max_x = max(float(sub["importance_pct"].max()) * 1.24, 10.0) if not sub.empty else 100.0
    fig.update_xaxes(range=[0, max_x], title="Aggregated Importance Share (%)")
    fig.update_yaxes(title="")
    return apply_dark_layout(fig, title, height=max(360, 30 * len(sub) + 95))
