"""Main multi-page entry point for the Student Performance Analysis Streamlit app."""

from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.utils.data_service import get_datasets  # noqa: E402
from dashboard.utils.model_service import get_model_manifest  # noqa: E402
from dashboard.utils.ui_components import inject_global_styles  # noqa: E402


st.set_page_config(
    page_title="Student Performance Analytics & ML",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_global_styles()

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-title">Student Analytics Studio</div>
            <div class="sidebar-brand-sub">
                Academic DAV Capstone &bull; UCI Student Performance (Math &amp; Portuguese)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

pages = [
    st.Page("pages/1_Overview.py", title="Overview", icon="📊", url_path="overview", default=True),
    st.Page("pages/2_EDA.py", title="Exploratory Data Analysis", icon="🔍", url_path="eda"),
    st.Page("pages/3_Performance_Analysis.py", title="Performance Analysis", icon="📈", url_path="performance"),
    st.Page("pages/4_ML_Predictions.py", title="ML Predictions", icon="🤖", url_path="predictions"),
    st.Page("pages/5_Insights.py", title="Insights & Caveats", icon="💡", url_path="insights"),
]

nav = st.navigation(pages)

with st.sidebar:
    try:
        datasets = get_datasets()
        manifest = get_model_manifest()
        st.markdown(
            f"""
            <div class="sidebar-meta-card">
                <div><strong>Data Status:</strong> Ready</div>
                <div>Math: {len(datasets['math'])} rows &bull; Portuguese: {len(datasets['por'])} rows</div>
                <div><strong>ML Artifacts:</strong> {len(manifest['models'])} saved pipelines</div>
                <div style="color:#94A3B8; margin-top:0.35rem; font-size:0.72rem;">
                    Pass threshold: G3 &ge; 10 &bull; Separate course modeling
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    except Exception as exc:
        st.error(f"Startup asset check failed: {exc}")

nav.run()
