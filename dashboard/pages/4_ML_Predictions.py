"""Page 4 — Live ML Predictions using saved .joblib pipelines and model_manifest.json."""

from __future__ import annotations

from typing import Any, Dict

import plotly.graph_objects as go
import streamlit as st

import dashboard.utils  # noqa: F401
from dashboard.utils.charts import apply_dark_layout, build_feature_importance_bar
from dashboard.utils.data_service import CATEGORICAL_VALUE_LABELS, ORDINAL_VALUE_LABELS
from dashboard.utils.model_service import (
    get_aggregated_feature_importances,
    get_sample_student_profiles,
    list_models_for_selection,
    run_saved_inference,
)
from dashboard.utils.ui_components import (
    render_callout,
    render_kpi_card,
    render_page_hero,
    render_prediction_hero_card,
    render_section_header,
)
from src.config import PALETTE, SUBJECT_LABELS, VALID_CATEGORIES, VALID_NUMERIC_RANGES
from src.feature_engineering import get_feature_lists


def _apply_profile_to_state(profile: Dict[str, Any]) -> None:
    """Populate prediction form widget keys in session_state."""
    for key, val in profile.items():
        st.session_state[f"pred_{key}"] = val


render_page_hero(
    eyebrow="Page 4 • Machine Learning Inference",
    title="Live Student Grade & Pass/Fail Predictions",
    subtitle=(
        "Run live regression (G3) and binary classification (Pass: G3 >= 10) inference using the "
        "existing pre-trained scikit-learn pipelines registered in models/model_manifest.json. "
        "Zero retraining or model substitution is performed."
    ),
)

try:
    with st.container(border=True):
        s1, s2, s3, s4 = st.columns([1.0, 1.15, 1.35, 1.35])
        with s1:
            subject_key = st.radio(
                "Subject Model",
                options=["math", "por"],
                format_func=lambda s: SUBJECT_LABELS[s],
                horizontal=True,
            )
        with s2:
            scenario_key = st.radio(
                "Prediction Scenario",
                options=["early", "midyear"],
                format_func=lambda sc: (
                    "Model A — Early (No G1/G2)"
                    if sc == "early"
                    else "Model B — Mid-Year (With G1/G2)"
                ),
            )

        reg_options = list_models_for_selection(subject_key, "regression", scenario_key)
        cls_options = list_models_for_selection(subject_key, "classification", scenario_key)

        with s3:
            reg_labels = {
                m["model_slug"]: (
                    f"{m['model_name']} ★ (CV Winner)"
                    if m["is_cv_winner"]
                    else m["model_name"]
                )
                for m in reg_options
            }
            reg_slug = st.selectbox(
                "Regression Pipeline (G3 Score)",
                options=[m["model_slug"] for m in reg_options],
                format_func=lambda slug: reg_labels[slug],
            )
        with s4:
            cls_labels = {
                m["model_slug"]: (
                    f"{m['model_name']} ★ (CV Winner)"
                    if m["is_cv_winner"]
                    else m["model_name"]
                )
                for m in cls_options
            }
            cls_slug = st.selectbox(
                "Classification Pipeline (Pass/Fail)",
                options=[m["model_slug"] for m in cls_options],
                format_func=lambda slug: cls_labels[slug],
            )

    profiles = get_sample_student_profiles(subject_key)
except Exception as exc:
    st.error(f"Unable to load model manifest or sample profiles: {exc}")
    st.stop()

# Initialize session_state defaults once or when switching subject preset
default_profile = profiles["Borderline Student"]
for col, default_val in default_profile.items():
    st.session_state.setdefault(f"pred_{col}", default_val)

render_section_header(
    "Quick Sample Student Presets",
    "Load a real non-target student profile from the cleaned dataset, or customize any attribute below.",
)
with st.container(border=True):
    p1, p2, p3 = st.columns(3, gap="medium")
    preset_names = list(profiles.keys())
    for col_widget, preset_name in zip([p1, p2, p3], preset_names):
        with col_widget:
            if st.button(f"Load: {preset_name}", width="stretch"):
                _apply_profile_to_state(profiles[preset_name])

include_prior = scenario_key == "midyear"
num_cols, ord_cols, cat_cols = get_feature_lists(include_prior)

render_section_header(
    f"Student Input Features ({len(num_cols) + len(ord_cols) + len(cat_cols)} Validated Attributes)",
    (
        "Model A uses 30 baseline attributes (G1 and G2 excluded)."
        if not include_prior
        else "Model B uses 32 attributes, including First Period (G1) and Second Period (G2) grades."
    ),
)

with st.form("prediction_form"):
    payload: Dict[str, Any] = {}

    if include_prior:
        st.markdown("##### Prior Period Examination Grades (Model B Only)")
        g_col1, g_col2 = st.columns(2)
        with g_col1:
            payload["G1"] = st.number_input(
                "G1 — First Period Grade (0–20)",
                min_value=VALID_NUMERIC_RANGES["G1"][0],
                max_value=VALID_NUMERIC_RANGES["G1"][1],
                step=1,
                key="pred_G1",
            )
        with g_col2:
            payload["G2"] = st.number_input(
                "G2 — Second Period Grade (0–20)",
                min_value=VALID_NUMERIC_RANGES["G2"][0],
                max_value=VALID_NUMERIC_RANGES["G2"][1],
                step=1,
                key="pred_G2",
            )

    t_acad, t_demo, t_fam, t_life = st.tabs(
        [
            "Academic History & Support",
            "Demographics",
            "Family Background",
            "Lifestyle & Health",
        ]
    )

    with t_acad:
        a1, a2, a3, a4 = st.columns(4)
        with a1:
            payload["failures"] = st.number_input(
                "Past Class Failures (0–4)",
                min_value=VALID_NUMERIC_RANGES["failures"][0],
                max_value=VALID_NUMERIC_RANGES["failures"][1],
                step=1,
                key="pred_failures",
            )
            payload["absences"] = st.number_input(
                "School Absences (0–93)",
                min_value=VALID_NUMERIC_RANGES["absences"][0],
                max_value=VALID_NUMERIC_RANGES["absences"][1],
                step=1,
                key="pred_absences",
            )
        with a2:
            payload["studytime"] = st.selectbox(
                "Weekly Study Time",
                options=[1, 2, 3, 4],
                format_func=lambda v: ORDINAL_VALUE_LABELS["studytime"][v],
                key="pred_studytime",
            )
            payload["higher"] = st.selectbox(
                "Wants Higher Education",
                options=sorted(VALID_CATEGORIES["higher"]),
                key="pred_higher",
            )
        with a3:
            payload["schoolsup"] = st.selectbox(
                "Extra School Support",
                options=sorted(VALID_CATEGORIES["schoolsup"]),
                key="pred_schoolsup",
            )
            payload["famsup"] = st.selectbox(
                "Family Educational Support",
                options=sorted(VALID_CATEGORIES["famsup"]),
                key="pred_famsup",
            )
        with a4:
            payload["paid"] = st.selectbox(
                "Extra Paid Classes",
                options=sorted(VALID_CATEGORIES["paid"]),
                key="pred_paid",
            )
            payload["reason"] = st.selectbox(
                "Reason for School Choice",
                options=sorted(VALID_CATEGORIES["reason"]),
                format_func=lambda v: CATEGORICAL_VALUE_LABELS["reason"][v],
                key="pred_reason",
            )

    with t_demo:
        d1, d2, d3 = st.columns(3)
        with d1:
            payload["school"] = st.selectbox(
                "School",
                options=sorted(VALID_CATEGORIES["school"]),
                format_func=lambda v: CATEGORICAL_VALUE_LABELS["school"][v],
                key="pred_school",
            )
            payload["sex"] = st.selectbox(
                "Sex",
                options=sorted(VALID_CATEGORIES["sex"]),
                format_func=lambda v: CATEGORICAL_VALUE_LABELS["sex"][v],
                key="pred_sex",
            )
        with d2:
            payload["age"] = st.number_input(
                "Age (15–22)",
                min_value=VALID_NUMERIC_RANGES["age"][0],
                max_value=VALID_NUMERIC_RANGES["age"][1],
                step=1,
                key="pred_age",
            )
            payload["address"] = st.selectbox(
                "Address Type",
                options=sorted(VALID_CATEGORIES["address"]),
                format_func=lambda v: CATEGORICAL_VALUE_LABELS["address"][v],
                key="pred_address",
            )
        with d3:
            payload["nursery"] = st.selectbox(
                "Attended Nursery School",
                options=sorted(VALID_CATEGORIES["nursery"]),
                key="pred_nursery",
            )
            payload["internet"] = st.selectbox(
                "Home Internet Access",
                options=sorted(VALID_CATEGORIES["internet"]),
                key="pred_internet",
            )

    with t_fam:
        fm1, fm2, fm3 = st.columns(3)
        with fm1:
            payload["Medu"] = st.selectbox(
                "Mother's Education",
                options=[0, 1, 2, 3, 4],
                format_func=lambda v: ORDINAL_VALUE_LABELS["Medu"][v],
                key="pred_Medu",
            )
            payload["Fedu"] = st.selectbox(
                "Father's Education",
                options=[0, 1, 2, 3, 4],
                format_func=lambda v: ORDINAL_VALUE_LABELS["Fedu"][v],
                key="pred_Fedu",
            )
            payload["famrel"] = st.selectbox(
                "Family Relationship Quality",
                options=[1, 2, 3, 4, 5],
                format_func=lambda v: ORDINAL_VALUE_LABELS["famrel"][v],
                key="pred_famrel",
            )
        with fm2:
            payload["Mjob"] = st.selectbox(
                "Mother's Job",
                options=sorted(VALID_CATEGORIES["Mjob"]),
                key="pred_Mjob",
            )
            payload["Fjob"] = st.selectbox(
                "Father's Job",
                options=sorted(VALID_CATEGORIES["Fjob"]),
                key="pred_Fjob",
            )
        with fm3:
            payload["guardian"] = st.selectbox(
                "Primary Guardian",
                options=sorted(VALID_CATEGORIES["guardian"]),
                key="pred_guardian",
            )
            payload["famsize"] = st.selectbox(
                "Family Size",
                options=sorted(VALID_CATEGORIES["famsize"]),
                format_func=lambda v: CATEGORICAL_VALUE_LABELS["famsize"][v],
                key="pred_famsize",
            )
            payload["Pstatus"] = st.selectbox(
                "Parental Cohabitation",
                options=sorted(VALID_CATEGORIES["Pstatus"]),
                format_func=lambda v: CATEGORICAL_VALUE_LABELS["Pstatus"][v],
                key="pred_Pstatus",
            )

    with t_life:
        l1, l2, l3 = st.columns(3)
        with l1:
            payload["traveltime"] = st.selectbox(
                "Travel Time",
                options=[1, 2, 3, 4],
                format_func=lambda v: ORDINAL_VALUE_LABELS["traveltime"][v],
                key="pred_traveltime",
            )
            payload["freetime"] = st.selectbox(
                "Free Time After School",
                options=[1, 2, 3, 4, 5],
                format_func=lambda v: ORDINAL_VALUE_LABELS["freetime"][v],
                key="pred_freetime",
            )
            payload["goout"] = st.selectbox(
                "Going Out Frequency",
                options=[1, 2, 3, 4, 5],
                format_func=lambda v: ORDINAL_VALUE_LABELS["goout"][v],
                key="pred_goout",
            )
        with l2:
            payload["Dalc"] = st.selectbox(
                "Workday Alcohol (Dalc)",
                options=[1, 2, 3, 4, 5],
                format_func=lambda v: ORDINAL_VALUE_LABELS["Dalc"][v],
                key="pred_Dalc",
            )
            payload["Walc"] = st.selectbox(
                "Weekend Alcohol (Walc)",
                options=[1, 2, 3, 4, 5],
                format_func=lambda v: ORDINAL_VALUE_LABELS["Walc"][v],
                key="pred_Walc",
            )
        with l3:
            payload["health"] = st.selectbox(
                "Current Health Status",
                options=[1, 2, 3, 4, 5],
                format_func=lambda v: ORDINAL_VALUE_LABELS["health"][v],
                key="pred_health",
            )
            payload["activities"] = st.selectbox(
                "Extracurricular Activities",
                options=sorted(VALID_CATEGORIES["activities"]),
                key="pred_activities",
            )
            payload["romantic"] = st.selectbox(
                "In a Romantic Relationship",
                options=sorted(VALID_CATEGORIES["romantic"]),
                key="pred_romantic",
            )

    submitted = st.form_submit_button(
        "Run Saved Pipeline Prediction",
        type="primary",
        width="stretch",
    )

# Run prediction automatically on load or form submit so the page immediately shows valid output
if submitted or True:
    try:
        result = run_saved_inference(
            subject=subject_key,
            scenario=scenario_key,
            reg_model_slug=reg_slug,
            cls_model_slug=cls_slug,
            payload=payload,
        )
    except Exception as exc:
        st.error(f"Inference error while loading or executing saved pipeline: {exc}")
        st.stop()

    if not result["ok"]:
        st.error("Input validation failed:")
        for err in result["errors"]:
            st.write(f"- {err}")
        st.stop()

    render_section_header(
        "Prediction Output & Model Benchmarks",
        f"Artifacts loaded directly from {result['reg_meta']['model_path']} and {result['cls_meta']['model_path']}",
    )

    reg_bench = result["reg_bench"]
    cls_bench = result["cls_bench"]

    is_pass = result["cls_predicted_class"] == 1
    clip_note = f" (raw {result['raw_predicted_g3']:.2f} clipped)" if result["was_clipped"] else ""
    prob_txt = (
        f"P(Pass) = {result['prob_pass'] * 100:.1f}%  •  P(Fail) = {result['prob_fail'] * 100:.1f}%"
        if result["prob_pass"] is not None
        else "Class probability unavailable for this estimator"
    )

    hero_l, hero_r = st.columns(2, gap="large")
    with hero_l:
        render_prediction_hero_card(
            label=f"Regression Prediction • {result['reg_meta']['model_name']}",
            value=f"{result['predicted_g3']:.2f} / 20",
            badge_text=f"Tier: {result['predicted_band']}",
            meta=f"Predicted Final Grade (G3) on 0–20 scale{clip_note}",
            accent="blue" if result["predicted_pass_from_g3"] else "rose",
        )
    with hero_r:
        render_prediction_hero_card(
            label=f"Classification Outcome • {result['cls_meta']['model_name']}",
            value="PASS (G3 >= 10)" if is_pass else "FAIL (G3 < 10)",
            badge_text="PASSING OUTCOME" if is_pass else "AT-RISK / FAIL",
            meta=prob_txt,
            accent="teal" if is_pass else "rose",
        )

    st.markdown(
        '<div class="benchmark-subhead">Held-Out Test Benchmark Context (20% Partition)</div>',
        unsafe_allow_html=True,
    )
    b1, b2 = st.columns(2, gap="large")
    with b1:
        render_kpi_card(
            "Regression Test Error & Fit",
            f"RMSE {reg_bench.get('rmse', 'N/A')}",
            f"Test MAE: {reg_bench.get('mae', 'N/A')}  •  Test R²: {reg_bench.get('r2', 'N/A')}  •  CV RMSE: {reg_bench.get('cv_primary_mean', 'N/A')}",
            accent="sky",
        )
    with b2:
        fail_spec = cls_bench.get("fail_specificity", "N/A")
        render_kpi_card(
            "Classifier Accuracy & Fail Specificity",
            f"Fail Specificity {fail_spec:.2%}" if isinstance(fail_spec, float) else str(fail_spec),
            f"Test Accuracy: {cls_bench.get('accuracy', 'N/A')}  •  Test F1: {cls_bench.get('f1', 'N/A')}  •  CV F1: {cls_bench.get('cv_secondary_mean', 'N/A')}",
            accent="amber" if isinstance(fail_spec, float) and fail_spec < 0.5 else "teal",
        )

    # Probability bar & uncertainty caveats
    col_prob, col_cav = st.columns([1.0, 1.35], gap="large")
    with col_prob:
        if result["prob_pass"] is not None:
            prob_fig = go.Figure(
                go.Bar(
                    x=[result["prob_fail"] * 100, result["prob_pass"] * 100],
                    y=["Fail (G3 < 10)", "Pass (G3 >= 10)"],
                    orientation="h",
                    marker_color=[PALETTE["rose"], PALETTE["teal"]],
                    text=[f"{result['prob_fail'] * 100:.1f}%", f"{result['prob_pass'] * 100:.1f}%"],
                    textposition="outside",
                    textfont=dict(size=12, color="#F8FAFC"),
                )
            )
            prob_fig.update_xaxes(range=[0, 130], title="Predicted Class Probability (%)")
            st.plotly_chart(
                apply_dark_layout(prob_fig, f"Classifier Probability ({result['cls_meta']['model_name']})", height=275),
                width="stretch",
            )

    with col_cav:
        if scenario_key == "early":
            render_callout(
                title="High Uncertainty Warning — Early Prediction (Model A)",
                body=(
                    f"Without prior period grades (G1/G2), {SUBJECT_LABELS[subject_key]} regression "
                    f"explains limited variance (Test R² = {reg_bench.get('r2')}, Test RMSE = {reg_bench.get('rmse')} grade points) "
                    f"and early classifiers exhibit severe Fail-class blindness (Fail Specificity = {cls_bench.get('fail_specificity')}, "
                    f"Test Accuracy = {cls_bench.get('accuracy')} vs. majority baseline). Treat early outputs as exploratory risk signals only."
                ),
                kind="danger",
            )
        else:
            render_callout(
                title="Model B (Mid-Year) Limitation & G3 = 0 Caveat",
                body=(
                    f"Mid-Year models rely heavily on G2 and G1 (Test R² = {reg_bench.get('r2')}, Test RMSE = {reg_bench.get('rmse')}). "
                    "However, held-out test sets are modest (n = 79 Math, n = 130 Portuguese), and unexpected G3 = 0 cases "
                    "(where students had G1 > 0 and 0 recorded absences for unknown reasons) cannot be reliably predicted."
                ),
                kind="warn",
            )

        if result["predicted_pass_from_g3"] != (result["cls_predicted_class"] == 1):
            render_callout(
                title="Regressor vs. Classifier Threshold Divergence",
                body=(
                    f"The regression model predicts G3 = {result['predicted_g3']:.2f} "
                    f"({'Pass' if result['predicted_pass_from_g3'] else 'Fail'} relative to 10), whereas the "
                    f"classification model predicts {result['cls_predicted_label']}. This occurs near the G3 = 10 "
                    "boundary because regression and classification optimize different objectives."
                ),
                kind="info",
            )

    render_section_header(
        "Model Feature Importance Context",
        "Aggregated attribute importance extracted directly from the selected saved pipelines (not causal effect).",
    )
    fi1, fi2 = st.columns(2)
    with fi1:
        reg_imp = get_aggregated_feature_importances(subject_key, "regression", scenario_key, reg_slug)
        if not reg_imp.empty:
            st.plotly_chart(
                build_feature_importance_bar(
                    reg_imp,
                    f"Regression Drivers: {result['reg_meta']['model_name']} ({reg_imp['metric_kind'].iloc[0]})",
                    top_n=10,
                ),
                width="stretch",
            )
    with fi2:
        cls_imp = get_aggregated_feature_importances(subject_key, "classification", scenario_key, cls_slug)
        if not cls_imp.empty:
            st.plotly_chart(
                build_feature_importance_bar(
                    cls_imp,
                    f"Classification Drivers: {result['cls_meta']['model_name']} ({cls_imp['metric_kind'].iloc[0]})",
                    top_n=10,
                ),
                width="stretch",
            )
