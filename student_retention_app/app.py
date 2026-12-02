"""Student Retention & Predictive Dropout Intelligence Platform.

Converted from a Google Sheets Apps Script macro workflow into an interactive
Python + Streamlit portfolio application with local scikit-learn ML models.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.ai_insights import (
    build_summary_payload,
    generate_deterministic_strategy,
    generate_gemini_strategy,
)
from src.charts import (
    chart_campus_outstanding,
    chart_campus_vulnerability,
    chart_collections_donut,
    chart_dropout_reasons,
    chart_feature_importance,
    chart_risk_donut,
    chart_risk_drivers,
    chart_roc_curves,
    chart_rule_vs_ml_scatter,
)
from src.data_loader import (
    format_inr,
    format_inr_compact,
    load_bundled_data,
    load_public_gsheet,
    load_uploaded_file,
)
from src.ml_models import score_active_with_ml, train_and_evaluate_models
from src.risk_engine import (
    RiskConfig,
    compute_collections_metrics,
    compute_executive_metrics,
    compute_prediction_metrics,
    score_active_students,
)

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Student Retention & Dropout Intelligence",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main-header {
            background: linear-gradient(135deg, #2B3674 0%, #4318FF 100%);
            padding: 1.5rem 2rem;
            border-radius: 14px;
            color: white;
            margin-bottom: 1.25rem;
        }
        .main-header h1 {
            margin: 0;
            font-size: 1.75rem;
            font-weight: 700;
            color: white;
        }
        .main-header p {
            margin: 0.35rem 0 0 0;
            font-size: 0.95rem;
            opacity: 0.9;
            color: #E2E8F0;
        }
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1rem 1.25rem;
            box-shadow: 0 2px 8px rgba(43, 54, 116, 0.05);
        }
        div[data-testid="stMetricLabel"] {
            color: #64748B;
            font-weight: 600;
        }
        div[data-testid="stMetricValue"] {
            color: #2B3674;
            font-weight: 700;
        }
        .strategy-box {
            background-color: #F8FAFC;
            border-left: 4px solid #4318FF;
            padding: 1.25rem 1.5rem;
            border-radius: 0 12px 12px 0;
            margin-top: 0.75rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Data Loaders & ML Trainer
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_default_data() -> pd.DataFrame:
    return load_bundled_data()


@st.cache_data(show_spinner=False)
def get_gsheet_data(url: str) -> pd.DataFrame:
    return load_public_gsheet(url)


@st.cache_data(show_spinner=False)
def run_ml_training(df_for_ml: pd.DataFrame) -> dict:
    return train_and_evaluate_models(df_for_ml)


# ---------------------------------------------------------------------------
# Sidebar: Data Source, Filters, and What-If Risk Simulator
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🎓 Retention Intelligence")
    st.caption("Built by **Adit Arora** · Portfolio App")
    st.divider()

    st.markdown("#### 1. Data Source")
    data_mode = st.radio(
        "Select source",
        ["Bundled Assignment Dataset", "Upload CSV / Excel", "Public Google Sheet URL"],
        label_visibility="collapsed",
    )

    df_raw: pd.DataFrame | None = None
    try:
        if data_mode == "Bundled Assignment Dataset":
            df_raw = get_default_data()
        elif data_mode == "Upload CSV / Excel":
            uploaded = st.file_uploader("Upload student dataset", type=["csv", "xlsx", "xls"])
            if uploaded is not None:
                df_raw = load_uploaded_file(uploaded)
            else:
                st.info("Upload a file or switch back to the bundled dataset.")
                df_raw = get_default_data()
        else:
            gsheet_url = st.text_input(
                "Google Sheet Share URL",
                placeholder="https://docs.google.com/spreadsheets/d/...",
                help="Sheet must be shared as 'Anyone with the link can view'.",
            )
            if gsheet_url.strip():
                with st.spinner("Fetching live Google Sheet..."):
                    df_raw = get_gsheet_data(gsheet_url.strip())
            else:
                st.caption("Paste a public Google Sheet link above. Showing bundled dataset.")
                df_raw = get_default_data()
    except Exception as exc:
        st.error(f"Could not load data: {exc}")
        st.stop()

    st.divider()
    st.markdown("#### 2. Global Cohort Filters")

    all_campuses = sorted(df_raw["campus"].dropna().unique().tolist())
    sel_campuses = st.multiselect("Campus", all_campuses, default=[])

    all_affiliations = (
        sorted(df_raw["affiliation"].dropna().unique().tolist())
        if "affiliation" in df_raw.columns
        else []
    )
    sel_affiliations = st.multiselect("Affiliation", all_affiliations, default=[])

    all_phases = sorted(df_raw["course_phase"].dropna().unique().tolist())
    sel_phases = st.multiselect("Course Phase", all_phases, default=[])

    all_freq = (
        sorted(df_raw["Fee Schedule frequency"].dropna().unique().tolist())
        if "Fee Schedule frequency" in df_raw.columns
        else []
    )
    sel_freq = st.multiselect("Fee Schedule Frequency", all_freq, default=[])

    st.divider()
    with st.expander("⚙️ Risk Engine Tuning (What-If)", expanded=False):
        st.caption("Adjust model weights & thresholds to simulate intervention capacity.")
        w_att = st.slider("Low Attendance Weight", 0, 60, 40, step=5)
        w_fee = st.slider("Fee Default Weight", 0, 60, 30, step=5)
        w_theory = st.slider("Theory Phase Weight", 0, 40, 20, step=5)
        w_drop = st.slider("Engagement Drop Weight", 0, 30, 10, step=5)

        t_att = st.slider("Attendance Cutoff (%)", 20, 80, 50, step=5)
        t_fee = st.slider("Fee Paid Cutoff (%)", 20, 90, 60, step=5)
        t_drop = st.slider("Engagement Drop Cutoff (pp)", 1, 25, 5, step=1)
        high_cut = st.slider("High Risk Cutoff (Score)", 50, 95, 70, step=5)
        med_cut = st.slider("Medium Risk Cutoff (Score)", 20, high_cut - 5, 40, step=5)

    risk_cfg = RiskConfig(
        attendance_weight=w_att,
        fee_default_weight=w_fee,
        theory_phase_weight=w_theory,
        engagement_drop_weight=w_drop,
        attendance_threshold=float(t_att),
        fee_paid_ratio_threshold=t_fee / 100.0,
        engagement_drop_threshold=float(t_drop),
        high_risk_cutoff=high_cut,
        medium_risk_cutoff=med_cut,
    )

# ---------------------------------------------------------------------------
# Apply Global Filters & Run Scoring Engine
# ---------------------------------------------------------------------------
df_filtered = df_raw.copy()
if sel_campuses:
    df_filtered = df_filtered[df_filtered["campus"].isin(sel_campuses)]
if sel_affiliations:
    df_filtered = df_filtered[df_filtered["affiliation"].isin(sel_affiliations)]
if sel_phases:
    df_filtered = df_filtered[df_filtered["course_phase"].isin(sel_phases)]
if sel_freq:
    df_filtered = df_filtered[df_filtered["Fee Schedule frequency"].isin(sel_freq)]

if df_filtered.empty:
    st.warning("No student records match the current sidebar filters. Please broaden your selection.")
    st.stop()

scored_active = score_active_students(df_filtered, risk_cfg)
exec_metrics = compute_executive_metrics(df_filtered, scored_active)
coll_metrics = compute_collections_metrics(df_filtered)
pred_metrics = compute_prediction_metrics(scored_active, risk_cfg)

# ---------------------------------------------------------------------------
# Header Banner
# ---------------------------------------------------------------------------
filter_badge = (
    f"Filtered view: {len(df_filtered):,} of {len(df_raw):,} students"
    if len(df_filtered) < len(df_raw)
    else f"Full cohort: {len(df_raw):,} students across {df_raw['campus'].nunique()} campuses"
)
st.markdown(
    f"""
    <div class="main-header">
        <h1>Student Retention & Predictive Dropout Intelligence</h1>
        <p>Rule-Based Risk Engine · Local ML Models · Financial Collections · AI Strategy &nbsp;|&nbsp; {filter_badge}</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Main Navigation Tabs
# ---------------------------------------------------------------------------
tab_exec, tab_coll, tab_pred, tab_ml, tab_ai, tab_method = st.tabs(
    [
        "📊 Executive Overview",
        "💰 Financial Collections",
        "🎯 Dropout Prediction & Action List",
        "🧪 Predictive ML Lab",
        "🤖 AI Insights & Strategy",
        "📘 Methodology",
    ]
)

# ===========================================================================
# TAB 1: EXECUTIVE OVERVIEW
# ===========================================================================
with tab_exec:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Enrolled", f"{exec_metrics['total_enrolled']:,}")
    k2.metric("Active Students", f"{exec_metrics['active_count']:,}", delta="On Track")
    k3.metric(
        "Total Dropouts",
        f"{exec_metrics['dropout_count']:,}",
        delta="-Needs Attention",
        delta_color="inverse",
    )
    ret_pct = exec_metrics["retention_rate"] * 100
    k4.metric(
        "Retention Rate",
        f"{ret_pct:.1f}%",
        delta="On Track" if ret_pct >= 75 else "-Below 75% Target",
        delta_color="normal" if ret_pct >= 75 else "inverse",
    )

    c_left, c_right = st.columns(2)
    with c_left:
        st.plotly_chart(
            chart_risk_donut(exec_metrics["risk_tiers"]), use_container_width=True
        )
    with c_right:
        st.plotly_chart(
            chart_dropout_reasons(exec_metrics["dropout_drivers"]),
            use_container_width=True,
        )

    st.subheader("Campus Retention & Dropout Performance")
    st.dataframe(
        exec_metrics["campus_perf"],
        use_container_width=True,
        hide_index=True,
        column_config={
            "Enrolled": st.column_config.NumberColumn(format="%d"),
            "Active": st.column_config.NumberColumn(format="%d"),
            "Dropouts": st.column_config.NumberColumn(format="%d"),
            "Dropout %": st.column_config.ProgressColumn(
                "Dropout %", format="%.1f%%", min_value=0, max_value=100
            ),
        },
    )

# ===========================================================================
# TAB 2: FINANCIAL COLLECTIONS
# ===========================================================================
with tab_coll:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Total Scheduled",
        format_inr_compact(coll_metrics["total_scheduled"]),
        help=format_inr(coll_metrics["total_scheduled"]),
    )
    c2.metric(
        "Total Received",
        format_inr_compact(coll_metrics["total_received"]),
        delta="On Track",
        help=format_inr(coll_metrics["total_received"]),
    )
    c3.metric(
        "Total Outstanding",
        format_inr_compact(coll_metrics["total_outstanding"]),
        delta="-Needs Attention",
        delta_color="inverse",
        help=format_inr(coll_metrics["total_outstanding"]),
    )
    eff_pct = coll_metrics["efficiency"] * 100
    c4.metric(
        "Collection Efficiency",
        f"{eff_pct:.1f}%",
        delta="On Track" if eff_pct >= 90 else "-Below 90% Target",
        delta_color="normal" if eff_pct >= 90 else "inverse",
    )

    f_left, f_right = st.columns(2)
    with f_left:
        st.plotly_chart(
            chart_collections_donut(
                coll_metrics["total_received"], coll_metrics["total_outstanding"]
            ),
            use_container_width=True,
        )
    with f_right:
        st.plotly_chart(
            chart_campus_outstanding(coll_metrics["campus_ledger"]),
            use_container_width=True,
        )

    st.subheader("Campus Outstanding Fees Ledger")
    ledger_display = coll_metrics["campus_ledger"].copy()
    ledger_display["Scheduled (₹)"] = ledger_display["Scheduled"].map(format_inr)
    ledger_display["Received (₹)"] = ledger_display["Received"].map(format_inr)
    ledger_display["Outstanding (₹)"] = ledger_display["Outstanding"].map(format_inr)
    st.dataframe(
        ledger_display[
            [
                "Campus Name",
                "Students",
                "Scheduled (₹)",
                "Received (₹)",
                "Outstanding (₹)",
                "Efficiency %",
            ]
        ],
        use_container_width=True,
        hide_index=True,
        column_config={
            "Efficiency %": st.column_config.NumberColumn(format="%.1f%%"),
        },
    )

# ===========================================================================
# TAB 3: DROPOUT PREDICTION & COUNSELOR ACTION LIST
# ===========================================================================
with tab_pred:
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Active Students", f"{pred_metrics['active_count']:,}")
    p2.metric(
        "High Risk Volume",
        f"{pred_metrics['high_count']:,}",
        delta="-Immediate Intervention",
        delta_color="inverse",
    )
    p3.metric("Medium Risk Volume", f"{pred_metrics['med_count']:,}")
    flag_pct = pred_metrics["high_flag_rate"] * 100
    p4.metric(
        "High Risk Flag Rate",
        f"{flag_pct:.1f}%",
        delta="On Track" if flag_pct <= 5.0 else "-Elevated Risk",
        delta_color="normal" if flag_pct <= 5.0 else "inverse",
    )

    p_left, p_right = st.columns(2)
    with p_left:
        st.plotly_chart(
            chart_risk_drivers(pred_metrics["drivers_df"]), use_container_width=True
        )
    with p_right:
        st.plotly_chart(
            chart_campus_vulnerability(pred_metrics["campus_vuln"]),
            use_container_width=True,
        )

    st.subheader("🎯 Micro-Targeted Counseling Action List")
    st.caption(
        "Actionable student-level intervention queue ranked by Risk Score. "
        "Export directly to CSV for campus counselors and finance teams."
    )

    col_f1, col_f2, col_f3 = st.columns([2, 2, 1])
    with col_f1:
        tier_filter = st.multiselect(
            "Filter by Risk Tier",
            ["High", "Medium", "Low"],
            default=["High", "Medium"],
        )
    with col_f2:
        search_adm = st.text_input("Search Admission No. or Degree", placeholder="e.g. STU-100042...")

    action_df = scored_active[scored_active["risk_tier"].isin(tier_filter)].copy()
    if search_adm.strip():
        q = search_adm.strip().lower()
        action_df = action_df[
            action_df["admission_no"].str.lower().str.contains(q, na=False)
            | action_df["Degree name"].str.lower().str.contains(q, na=False)
        ]

    action_cols = [
        "admission_no",
        "campus",
        "Degree name",
        "course_phase",
        "Overall attendance %",
        "Attendance % for first 90 days after batch launch",
        "fee_paid_ratio",
        "fees_outstanding",
        "risk_score",
        "risk_tier",
        "triggered_drivers",
        "recommended_intervention",
    ]
    action_view = action_df[[c for c in action_cols if c in action_df.columns]].copy()
    action_view["fee_paid_ratio"] = action_view["fee_paid_ratio"] * 100

    with col_f3:
        st.write("")
        st.download_button(
            label="⬇️ Export Queue (CSV)",
            data=action_view.to_csv(index=False).encode("utf-8"),
            file_name="at_risk_student_intervention_queue.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.dataframe(
        action_view,
        use_container_width=True,
        hide_index=True,
        column_config={
            "admission_no": "Admission No.",
            "campus": "Campus",
            "Degree name": "Program",
            "course_phase": "Phase",
            "Overall attendance %": st.column_config.NumberColumn("Attendance %", format="%.1f%%"),
            "Attendance % for first 90 days after batch launch": st.column_config.NumberColumn(
                "First 90d Att %", format="%.1f%%"
            ),
            "fee_paid_ratio": st.column_config.NumberColumn("Fees Paid %", format="%.1f%%"),
            "fees_outstanding": st.column_config.NumberColumn("Outstanding (₹)", format="₹%,.0f"),
            "risk_score": st.column_config.ProgressColumn(
                "Risk Score", format="%d", min_value=0, max_value=100
            ),
            "risk_tier": "Tier",
            "triggered_drivers": "Triggered Drivers",
            "recommended_intervention": "Recommended Intervention",
        },
    )

# ===========================================================================
# TAB 4: PREDICTIVE ML LAB (LOCAL SCIKIT-LEARN — ZERO AI TOKENS)
# ===========================================================================
with tab_ml:
    st.subheader("🧪 Predictive ML Lab: Logistic Regression vs. Random Forest")
    st.caption(
        "Trained 100% locally via scikit-learn on historical student outcomes "
        "(zero API tokens or external calls). Post-dropout fields such as "
        "`dropout_date` and `reason_category` are strictly excluded to prevent target leakage."
    )

    try:
        with st.spinner("Training Logistic Regression & Random Forest on cohort data..."):
            ml_bundle = run_ml_training(df_filtered)

        ml_ctrl1, ml_ctrl2 = st.columns([2, 2])
        with ml_ctrl1:
            selected_model = st.radio(
                "Active Scoring Model",
                ["Random Forest", "Logistic Regression"],
                horizontal=True,
            )
        with ml_ctrl2:
            ml_threshold = st.slider(
                "ML High-Risk Probability Alert Threshold (%)",
                min_value=30,
                max_value=90,
                value=60,
                step=5,
            )

        res = ml_bundle["models"][selected_model]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("ROC-AUC (Test Set)", f"{res['roc_auc']:.3f}")
        m2.metric("Precision", f"{res['precision']*100:.1f}%")
        m3.metric("Recall (Dropouts Caught)", f"{res['recall']*100:.1f}%")
        m4.metric("F1-Score", f"{res['f1']*100:.1f}%")

        st.caption(
            f"Evaluated on a stratified 80/20 holdout split "
            f"({ml_bundle['train_size']:,} train / {ml_bundle['test_size']:,} test records; "
            f"dropout base rate: {ml_bundle['positive_rate']*100:.1f}%)."
        )

        ml_c1, ml_c2 = st.columns(2)
        with ml_c1:
            st.plotly_chart(chart_roc_curves(ml_bundle["models"]), use_container_width=True)
        with ml_c2:
            st.plotly_chart(
                chart_feature_importance(res["feature_importance"], selected_model),
                use_container_width=True,
            )

        # Score active students with selected ML model
        ml_scored = score_active_with_ml(
            scored_active, res["pipeline"], ml_bundle["feature_cols"]
        )

        st.plotly_chart(
            chart_rule_vs_ml_scatter(ml_scored, float(ml_threshold), risk_cfg.high_risk_cutoff),
            use_container_width=True,
        )

        # Hidden Risk Discovery: Low/Medium on fixed rules, High on ML probability
        hidden_risk = ml_scored[
            (ml_scored["risk_tier"] != "High")
            & (ml_scored["ml_dropout_prob"] >= ml_threshold)
        ].copy()

        hr_col1, hr_col2 = st.columns([3, 1])
        with hr_col1:
            st.subheader(f"🔍 Hidden-Risk Discovery ({len(hidden_risk):,} Active Students)")
            st.caption(
                f"Active learners scoring Low/Medium on rigid rules (<{risk_cfg.high_risk_cutoff} pts) "
                f"who still carry ≥{ml_threshold}% predicted dropout probability under {selected_model}."
            )
        with hr_col2:
            st.write("")
            st.download_button(
                label="⬇️ Export Hidden Risk (CSV)",
                data=hidden_risk.to_csv(index=False).encode("utf-8"),
                file_name="ml_hidden_risk_students.csv",
                mime="text/csv",
                use_container_width=True,
            )

        hr_cols = [
            "admission_no",
            "campus",
            "Degree name",
            "course_phase",
            "Overall attendance %",
            "fee_paid_ratio",
            "risk_score",
            "risk_tier",
            "ml_dropout_prob",
            "recommended_intervention",
        ]
        hr_view = hidden_risk[[c for c in hr_cols if c in hidden_risk.columns]].copy()
        if "fee_paid_ratio" in hr_view.columns:
            hr_view["fee_paid_ratio"] = hr_view["fee_paid_ratio"] * 100

        st.dataframe(
            hr_view,
            use_container_width=True,
            hide_index=True,
            column_config={
                "admission_no": "Admission No.",
                "campus": "Campus",
                "Degree name": "Program",
                "course_phase": "Phase",
                "Overall attendance %": st.column_config.NumberColumn("Attendance %", format="%.1f%%"),
                "fee_paid_ratio": st.column_config.NumberColumn("Fees Paid %", format="%.1f%%"),
                "risk_score": "Rule Score",
                "risk_tier": "Rule Tier",
                "ml_dropout_prob": st.column_config.ProgressColumn(
                    "ML Dropout Prob %", format="%.1f%%", min_value=0, max_value=100
                ),
                "recommended_intervention": "Recommended Intervention",
            },
        )
    except ValueError as exc:
        st.warning(str(exc))

# ===========================================================================
# TAB 5: AI INSIGHTS & RETENTION STRATEGY
# ===========================================================================
with tab_ai:
    st.subheader("AI-Driven Insights & Retention Strategy")
    st.caption(
        "Replaces the Google Sheets 'Step 2: Generate Insights' macro with an instant "
        "data-bound executive brief and optional live Gemini API strategy generation."
    )

    ai_col1, ai_col2 = st.columns([3, 2])
    with ai_col1:
        st.markdown("#### Live Cohort Executive Brief (Instant — Zero Tokens)")
        deterministic_md = generate_deterministic_strategy(
            exec_metrics, coll_metrics, pred_metrics
        )
        st.markdown(f'<div class="strategy-box">{deterministic_md}</div>', unsafe_allow_html=True)

    with ai_col2:
        st.markdown("#### ✨ Live Gemini Strategy Generator (Optional)")
        default_secret_key = ""
        try:
            default_secret_key = st.secrets.get("GEMINI_API_KEY", "")
        except Exception:
            default_secret_key = ""

        api_key = st.text_input(
            "Gemini API Key (optional)",
            value=default_secret_key,
            type="password",
            help="Store GEMINI_API_KEY in .streamlit/secrets.toml for automatic cloud deployment.",
        )
        model_choice = st.selectbox(
            "Gemini Model", ["gemini-2.5-flash", "gemini-2.5-pro"], index=0
        )

        if st.button("Generate Custom AI Strategy", type="primary", use_container_width=True):
            if not api_key.strip():
                st.warning("Enter a Gemini API key above to run live LLM synthesis.")
            else:
                with st.spinner("Synthesizing retention strategy with Gemini..."):
                    try:
                        ai_text = generate_gemini_strategy(
                            api_key.strip(),
                            exec_metrics,
                            coll_metrics,
                            pred_metrics,
                            model_name=model_choice,
                        )
                        st.session_state["gemini_strategy_output"] = ai_text
                    except Exception as exc:
                        st.error(f"Gemini API error: {exc}")

        if "gemini_strategy_output" in st.session_state:
            st.markdown("---")
            st.markdown(st.session_state["gemini_strategy_output"])

        with st.expander("Inspect Aggregated JSON Payload sent to AI"):
            st.json(build_summary_payload(exec_metrics, coll_metrics, pred_metrics))

# ===========================================================================
# TAB 6: METHODOLOGY & PROBLEM STATEMENT
# ===========================================================================
with tab_method:
    st.subheader("Problem Statement & Dual-Engine Risk Architecture")
    st.markdown(
        """
        **Core Question:** *How would you use this data to predict dropouts and reduce dropouts?*

        This platform pairs a **transparent 100-point Rule-Based Risk Engine** (for immediate Day-1
        operational accountability) with **local scikit-learn ML models** (Logistic Regression & Random Forest)
        that learn non-linear churn probabilities from historical outcomes.

        #### Engine 1: 100-Point Rule-Based Risk Scoring
        Every currently active student starts at **0** and accumulates points across four primary drivers:
        """
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.info(
        f"**1. Critically Low Attendance (+{risk_cfg.attendance_weight} pts)**\n\n"
        f"Overall attendance strictly below **{risk_cfg.attendance_threshold:.0f}%** — "
        "statistically the strongest immediate churn signal."
    )
    m2.warning(
        f"**2. Severe Fee Defaulting (+{risk_cfg.fee_default_weight} pts)**\n\n"
        f"Students with scheduled dues who have paid less than **{risk_cfg.fee_paid_ratio_threshold*100:.0f}%** — "
        "captures financial friction before withdrawal."
    )
    m3.error(
        f"**3. Vulnerable Course Phase (+{risk_cfg.theory_phase_weight} pts)**\n\n"
        "Active learners currently in the **Theory** phase, where motivation dips prior to practical internships."
    )
    m4.success(
        f"**4. Dropping Engagement (+{risk_cfg.engagement_drop_weight} pts)**\n\n"
        f"Overall attendance has dropped more than **{risk_cfg.engagement_drop_threshold:.0f} percentage points** "
        "below the student's first-90-day baseline."
    )

    st.markdown(
        f"""
        #### Risk Tier Segmentation
        - **High Risk (`>= {risk_cfg.high_risk_cutoff}` pts):** Requires compounding red flags (e.g., severe absenteeism + fee defaulting). Triggers immediate 1-on-1 counselor & finance intervention.
        - **Medium Risk (`{risk_cfg.medium_risk_cutoff}–{risk_cfg.high_risk_cutoff - 1}` pts):** Early warning cohort for mentor check-ins and preventative outreach.
        - **Low Risk (`< {risk_cfg.medium_risk_cutoff}` pts):** Standard periodic monitoring.

        #### Engine 2: Local Machine Learning (Predictive ML Lab)
        - Trained locally on CPU using `scikit-learn` (**zero AI/LLM API tokens**).
        - Uses balanced class weights and an 80/20 stratified holdout split, strictly excluding post-dropout leakage columns (`dropout_date`, `reason_category`, `manual_dropout_reason`).
        - Surfaces **Hidden-Risk** learners who sit below rigid rule cutoffs yet exhibit high statistical dropout probability.
        """
    )
