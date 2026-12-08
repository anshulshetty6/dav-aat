"""Reusable SaaS UI components for the dark-navy dashboard."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Optional

import streamlit as st

CSS_PATH = Path(__file__).resolve().parents[1] / "assets" / "styles.css"


def inject_global_styles() -> None:
    """Load and inject custom dark-navy SaaS stylesheet."""
    if CSS_PATH.exists():
        css = CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_page_hero(eyebrow: str, title: str, subtitle: str) -> None:
    """Render a consistent SaaS page header banner."""
    st.markdown(
        f"""
        <div class="saas-hero">
            <div class="saas-hero-eyebrow">{escape(eyebrow)}</div>
            <h1>{escape(title)}</h1>
            <p>{escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, subtitle: Optional[str] = None) -> None:
    """Render a structured section divider header."""
    sub_html = f"<span>{escape(subtitle)}</span>" if subtitle else ""
    st.markdown(
        f"""
        <div class="section-header">
            <h3>{escape(title)}</h3>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    accent: str = "blue",
) -> None:
    """Render a single styled KPI metric card."""
    accent_cls = f"kpi-accent-{accent}" if accent in {"blue", "sky", "teal", "amber", "rose"} else "kpi-accent-blue"
    st.markdown(
        f"""
        <div class="kpi-card {accent_cls}">
            <div class="kpi-label">{escape(label)}</div>
            <div class="kpi-value">{escape(value)}</div>
            <div class="kpi-sub">{escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_callout(
    title: str,
    body: str,
    kind: str = "info",
) -> None:
    """Render an analytical note, warning, or caveat callout banner."""
    kind_cls = f"callout-{kind}" if kind in {"info", "warn", "danger", "success"} else "callout-info"
    st.markdown(
        f"""
        <div class="callout-card {kind_cls}">
            <div class="callout-title">{escape(title)}</div>
            <div>{escape(body)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction_hero_card(
    label: str,
    value: str,
    badge_text: str,
    meta: str,
    accent: str = "blue",
) -> None:
    """Render a prominent primary prediction outcome card."""
    accent_cls = (
        f"prediction-hero-{accent}"
        if accent in {"blue", "teal", "rose"}
        else "prediction-hero-blue"
    )
    badge_cls = (
        "badge-pass"
        if accent == "teal"
        else ("badge-fail" if accent == "rose" else "badge-blue")
    )
    st.markdown(
        f"""
        <div class="prediction-hero-card {accent_cls}">
            <div style="display:flex; justify-content:space-between; align-items:center; gap:0.5rem;">
                <span class="prediction-hero-label">{escape(label)}</span>
                <span class="badge-pill {badge_cls}">{escape(badge_text)}</span>
            </div>
            <div class="prediction-hero-value">{escape(value)}</div>
            <div class="prediction-hero-meta">{escape(meta)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
