"""RetentionIQ — Student Retention & Predictive Dropout Intelligence Platform.

Modern SaaS-grade Python + Streamlit portfolio application with native Light & Dark
theme switching, RetentionIQ brand styling, local scikit-learn ML models, and
zero-leakage analytics.
"""

from __future__ import annotations

import base64
from pathlib import Path

import pandas as pd
import streamlit as st

from src.ai_insights import (
    build_summary_payload,
    generate_deterministic_strategy,
    generate_gemini_strategy,
)
from src.charts import (
    PLOTLY_CONFIG,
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

BASE_DIR = Path(__file__).resolve().parent
_LOGO_CANDIDATES = [
    BASE_DIR / "retentioniq_logo.png",
    BASE_DIR / "assets" / "retentioniq_logo.png",
]
LOGO_PATH = next((p for p in _LOGO_CANDIDATES if p.exists()), _LOGO_CANDIDATES[0])

LINKEDIN_URL = "https://www.linkedin.com/in/adittarora/"
LINKEDIN_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" '
    'fill="currentColor" style="vertical-align:-2px;margin-right:6px;">'
    '<path d="M19 0h-14c-2.761 0-5 2.239-5 5v14c0 2.761 2.239 5 5 5h14c2.762 0 5-2.239 '
    '5-5v-14c0-2.761-2.238-5-5-5zm-11 19h-3v-11h3v11zm-1.5-12.268c-.966 0-1.75-.79-1.75-1.764 '
    's.784-1.764 1.75-1.764 1.75.79 1.75 1.764-.783 1.764-1.75 1.764zm13.5 12.268h-3v-5.604 '
    'c0-3.368-4-3.113-4 0v5.604h-3v-11h3v1.765c1.396-2.586 7-2.777 7 2.476v6.759z"/></svg>'
)


def get_logo_base64() -> str:
    if LOGO_PATH.exists():
        return base64.b64encode(LOGO_PATH.read_bytes()).decode("utf-8")
    return ""


# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="RetentionIQ · Student Retention & Predictive Dropout Intelligence",
    page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else "🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

LOGO_B64 = get_logo_base64()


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
# Theme Token Definitions (Light & Dark SaaS Modes)
# ---------------------------------------------------------------------------
THEMES = {
    "light": {
        "color_scheme": "light",
        "canvas": "#F4F7FC",
        "surface": "#FFFFFF",
        "surface_alt": "#F8FAFC",
        "border": "#E2E8F4",
        "input_bg": "#F8FAFC",
        "input_border": "#CBD5E1",
        "text": "#070B1E",
        "text_secondary": "#334155",
        "muted": "#64748B",
        "tab_hover": "#F1F5F9",
        "pill_bg": "#EFF6FF",
        "pill_border": "#BFDBFE",
        "pill_text": "#1D4ED8",
        "linkedin_bg": "#070B1E",
        "linkedin_text": "#FFFFFF",
        "logo_wrap_bg": "transparent",
        "logo_wrap_pad": "0px",
        "card_shadow": "0 2px 12px rgba(7, 11, 30, 0.04)",
        "badge_good_bg": "#ECFDF5",
        "badge_good_fg": "#059669",
        "badge_warn_bg": "#FFFBEB",
        "badge_warn_fg": "#D97706",
        "badge_bad_bg": "#FEF2F2",
        "badge_bad_fg": "#DC2626",
        "badge_info_bg": "#EFF6FF",
        "badge_info_fg": "#0070F3",
        "creator_grad": "linear-gradient(180deg, #F8FAFF 0%, #FFFFFF 100%)",
        "popover_bg": "#FFFFFF",
        "popover_hover": "#EFF6FF",
    },
    "dark": {
        "color_scheme": "dark",
        "canvas": "#0B1120",
        "surface": "#111827",
        "surface_alt": "#1E293B",
        "border": "#243045",
        "input_bg": "#1E293B",
        "input_border": "#3B4A66",
        "text": "#F8FAFC",
        "text_secondary": "#E2E8F0",
        "muted": "#94A3B8",
        "tab_hover": "#1E293B",
        "pill_bg": "rgba(0, 112, 243, 0.16)",
        "pill_border": "rgba(56, 189, 248, 0.35)",
        "pill_text": "#93C5FD",
        "linkedin_bg": "#0A66C2",
        "linkedin_text": "#FFFFFF",
        "logo_wrap_bg": "#FFFFFF",
        "logo_wrap_pad": "6px 14px",
        "card_shadow": "0 4px 20px rgba(0, 0, 0, 0.35)",
        "badge_good_bg": "rgba(16, 185, 129, 0.16)",
        "badge_good_fg": "#34D399",
        "badge_warn_bg": "rgba(245, 158, 11, 0.16)",
        "badge_warn_fg": "#FBBF24",
        "badge_bad_bg": "rgba(239, 68, 68, 0.18)",
        "badge_bad_fg": "#F87171",
        "badge_info_bg": "rgba(0, 112, 243, 0.18)",
        "badge_info_fg": "#60A5FA",
        "creator_grad": "linear-gradient(180deg, #162033 0%, #111827 100%)",
        "popover_bg": "#1E293B",
        "popover_hover": "#334155",
    },
}


def apply_chart_theme(fig, dark_mode: bool):
    """Adapt Plotly chart text, gridlines, and legends cleanly for Dark Mode."""
    if not dark_mode:
        return fig
    fig.update_layout(
        font=dict(color="#F8FAFC"),
        title=dict(font=dict(color="#F8FAFC")),
        legend=dict(font=dict(color="#CBD5E1")),
        xaxis=dict(
            gridcolor="#1E293B",
            tickfont=dict(color="#CBD5E1"),
            title=dict(font=dict(color="#CBD5E1")),
        ),
        yaxis=dict(
            gridcolor="#1E293B",
            tickfont=dict(color="#F1F5F9"),
            title=dict(font=dict(color="#CBD5E1")),
        ),
        coloraxis_colorbar=dict(
            tickfont=dict(color="#CBD5E1"),
            title=dict(font=dict(color="#CBD5E1")),
        ),
        hoverlabel=dict(bgcolor="#0F172A", bordercolor="#334155", font=dict(color="#F8FAFC")),
    )
    try:
        fig.update_traces(textfont=dict(color="#E2E8F0"))
    except Exception:
        pass
    if fig.layout.annotations:
        for ann in fig.layout.annotations:
            ann.font = dict(color="#F8FAFC")
    return fig


# ---------------------------------------------------------------------------
# Sidebar: Control Center, Light/Dark Toggle, Filters, What-If, LinkedIn Card
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-workspace-head">
            <span class="sidebar-workspace-title">Control Center</span>
            <span class="sidebar-workspace-tag">RetentionIQ</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    dark_mode = st.toggle("🌙 Dark Mode", value=False, key="rq_dark_mode")

    st.markdown('<div class="sidebar-section-label">Data Source</div>', unsafe_allow_html=True)
    data_mode = st.radio(
        "Select source",
        ["Bundled Demo Dataset", "Upload CSV / Excel", "Public Google Sheet URL"],
        label_visibility="collapsed",
    )

    df_raw: pd.DataFrame | None = None
    try:
        if data_mode == "Bundled Demo Dataset":
            df_raw = get_default_data()
        elif data_mode == "Upload CSV / Excel":
            uploaded = st.file_uploader("Upload student dataset", type=["csv", "xlsx", "xls"])
            if uploaded is not None:
                df_raw = load_uploaded_file(uploaded)
            else:
                st.caption("Showing bundled dataset until a file is uploaded.")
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
                st.caption("Paste a public link above. Showing bundled dataset.")
                df_raw = get_default_data()
    except Exception as exc:
        st.error(f"Could not load data: {exc}")
        st.stop()

    st.markdown('<div class="sidebar-section-label">Global Cohort Filters</div>', unsafe_allow_html=True)
    all_campuses = sorted(df_raw["campus"].dropna().unique().tolist())
    sel_campuses = st.multiselect("Campus", all_campuses, default=[], placeholder="All campuses")

    all_affiliations = (
        sorted(df_raw["affiliation"].dropna().unique().tolist())
        if "affiliation" in df_raw.columns
        else []
    )
    sel_affiliations = st.multiselect("Affiliation", all_affiliations, default=[], placeholder="All affiliations")

    all_phases = sorted(df_raw["course_phase"].dropna().unique().tolist())
    sel_phases = st.multiselect("Course Phase", all_phases, default=[], placeholder="All phases")

    all_freq = (
        sorted(df_raw["Fee Schedule frequency"].dropna().unique().tolist())
        if "Fee Schedule frequency" in df_raw.columns
        else []
    )
    sel_freq = st.multiselect("Fee Frequency", all_freq, default=[], placeholder="All schedules")

    st.markdown('<div class="sidebar-section-label">Simulation</div>', unsafe_allow_html=True)
    with st.expander("⚙️ What-If Risk Engine", expanded=False):
        st.caption("Tune rule weights & thresholds to stress-test counselor capacity.")
        w_att = st.slider("Low Attendance Weight", 0, 60, 40, step=5)
        w_fee = st.slider("Fee Default Weight", 0, 60, 30, step=5)
        w_theory = st.slider("Theory Phase Weight", 0, 40, 20, step=5)
        w_drop = st.slider("Engagement Drop Weight", 0, 30, 10, step=5)

        t_att = st.slider("Attendance Cutoff (%)", 20, 80, 50, step=5)
        t_fee = st.slider("Fee Paid Cutoff (%)", 20, 90, 60, step=5)
        t_drop = st.slider("Engagement Drop (pp)", 1, 25, 5, step=1)
        high_cut = st.slider("High Risk Cutoff", 50, 95, 70, step=5)
        med_cut = st.slider("Medium Risk Cutoff", 20, high_cut - 5, 40, step=5)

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

    st.markdown(
        f"""
        <div class="creator-card">
            <div class="creator-kicker">Created By</div>
            <div class="creator-name">Adit Arora</div>
            <div class="creator-role">Operations Strategy · Analytics · AI Automation</div>
            <a href="{LINKEDIN_URL}" target="_blank" rel="noopener noreferrer">{LINKEDIN_SVG}Connect on LinkedIn ↗</a>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Inject Dynamic Theme CSS (Light or Dark) — Keeps Sidebar 100% Visible
# ---------------------------------------------------------------------------
T = THEMES["dark" if dark_mode else "light"]

st.markdown(
    f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

        :root {{
            color-scheme: {T['color_scheme']} !important;
            --rq-gradient: linear-gradient(135deg, #0070F3 0%, #2541E8 52%, #6D28D9 100%);
        }}

        html, body, .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stAppViewContainer"] > .main,
        [data-testid="stMain"] {{
            background-color: {T['canvas']} !important;
            color: {T['text']} !important;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        }}

        /* Hide ONLY generic Streamlit top-right buttons (Share, Star, Fork, GitHub, Menu)
           while preserving the left sidebar toggle button! */
        [data-testid="stToolbarActions"],
        [data-testid="stAppDeployButton"],
        [data-testid="stDecoration"],
        [data-testid="stStatusWidget"],
        [data-testid="stMainMenu"],
        #MainMenu,
        footer {{
            display: none !important;
            visibility: hidden !important;
        }}
        header[data-testid="stHeader"] {{
            background-color: transparent !important;
        }}
        header[data-testid="stHeader"] svg,
        [data-testid="stSidebarCollapseButton"] svg,
        [data-testid="collapsedControl"] svg {{
            fill: {T['text']} !important;
            color: {T['text']} !important;
        }}

        .block-container {{
            padding-top: 1.75rem !important;
            padding-bottom: 2.5rem !important;
            padding-left: 2rem !important;
            padding-right: 2rem !important;
            max-width: 1440px !important;
        }}

        /* Global typography contrast */
        .stApp p, .stApp li, .stApp label,
        .stApp h1, .stApp h2, .stApp h3, .stApp h4,
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li,
        [data-testid="stMarkdownContainer"] strong {{
            color: {T['text']} !important;
        }}
        [data-testid="stCaptionContainer"], .stCaption, [data-testid="stCaptionContainer"] p {{
            color: {T['muted']} !important;
        }}

        /* Elevated containers */
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: {T['surface']} !important;
            border: 1px solid {T['border']} !important;
            border-radius: 16px !important;
            box-shadow: {T['card_shadow']} !important;
            padding: 0.35rem 0.45rem !important;
        }}

        /* Sidebar */
        section[data-testid="stSidebar"],
        section[data-testid="stSidebar"] > div {{
            background-color: {T['surface']} !important;
            border-right: 1px solid {T['border']} !important;
        }}
        section[data-testid="stSidebar"] .block-container {{
            padding-top: 1.15rem !important;
            padding-left: 1.2rem !important;
            padding-right: 1.2rem !important;
        }}
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] div[role="radiogroup"] label p {{
            color: {T['text']} !important;
        }}

        /* Inputs, Selectboxes, Multiselects & Dropdown Popovers (Crisp in BOTH Light & Dark) */
        [data-baseweb="select"] > div,
        [data-baseweb="input"] > div,
        [data-baseweb="base-input"] {{
            background-color: {T['input_bg']} !important;
            border: 1px solid {T['input_border']} !important;
            border-radius: 10px !important;
            color: {T['text']} !important;
        }}
        [data-baseweb="select"] span,
        [data-baseweb="select"] div,
        [data-baseweb="select"] input,
        [data-baseweb="input"] input,
        .stTextInput input {{
            color: {T['text']} !important;
            -webkit-text-fill-color: {T['text']} !important;
        }}
        [data-baseweb="select"] input::placeholder,
        .stTextInput input::placeholder {{
            color: {T['muted']} !important;
            -webkit-text-fill-color: {T['muted']} !important;
        }}
        [data-baseweb="select"] svg {{
            fill: {T['muted']} !important;
            color: {T['muted']} !important;
        }}
        /* Multiselect selected chips */
        [data-baseweb="tag"] {{
            background-color: #2541E8 !important;
            color: #FFFFFF !important;
            border-radius: 7px !important;
        }}
        [data-baseweb="tag"] span,
        [data-baseweb="tag"] svg {{
            color: #FFFFFF !important;
            fill: #FFFFFF !important;
        }}
        /* Dropdown popover menu list */
        [data-baseweb="popover"],
        [data-baseweb="popover"] > div,
        [data-baseweb="menu"],
        ul[role="listbox"] {{
            background-color: {T['popover_bg']} !important;
            border: 1px solid {T['input_border']} !important;
            border-radius: 10px !important;
        }}
        ul[role="listbox"] li,
        [role="option"],
        [role="option"] div,
        [role="option"] span {{
            color: {T['text']} !important;
            background-color: transparent !important;
        }}
        ul[role="listbox"] li:hover,
        [role="option"]:hover,
        [aria-selected="true"][role="option"] {{
            background-color: {T['popover_hover']} !important;
            color: {T['text']} !important;
        }}

        /* Expander & Radio */
        div[data-testid="stExpander"] {{
            background-color: {T['surface_alt']} !important;
            border: 1px solid {T['border']} !important;
            border-radius: 12px !important;
        }}
        div[data-testid="stExpander"] summary,
        div[data-testid="stExpander"] summary span,
        div[data-testid="stExpander"] summary p {{
            color: {T['text']} !important;
            font-weight: 600 !important;
        }}
        div[data-testid="stFileUploader"] section {{
            background-color: {T['input_bg']} !important;
            border: 1px dashed {T['input_border']} !important;
            color: {T['text']} !important;
        }}

        .sidebar-workspace-head {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding-bottom: 0.75rem;
            border-bottom: 1px solid {T['border']};
            margin-bottom: 0.75rem;
        }}
        .sidebar-workspace-title {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-weight: 800;
            font-size: 14px;
            color: {T['text']} !important;
        }}
        .sidebar-workspace-tag {{
            font-size: 10px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {T['pill_text']} !important;
            background: {T['pill_bg']};
            border: 1px solid {T['pill_border']};
            padding: 2px 8px;
            border-radius: 999px;
        }}
        .sidebar-section-label {{
            font-size: 10.5px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: {T['muted']} !important;
            margin: 1rem 0 0.4rem 0;
        }}

        /* Top Brand Header */
        .rq-topbar {{
            background: {T['surface']};
            border: 1px solid {T['border']};
            border-radius: 16px;
            overflow: hidden;
            margin-bottom: 1.25rem;
            box-shadow: {T['card_shadow']};
        }}
        .rq-accent-stripe {{
            height: 4px;
            width: 100%;
            background: var(--rq-gradient);
        }}
        .rq-topbar-inner {{
            padding: 1rem 1.65rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 1rem;
        }}
        .rq-logo-badge {{
            background: {T['logo_wrap_bg']};
            padding: {T['logo_wrap_pad']};
            border-radius: 11px;
            display: inline-flex;
            align-items: center;
        }}
        .rq-brand-logo {{
            height: 58px;
            width: auto;
            display: block;
        }}
        .rq-topbar-right {{
            display: flex;
            align-items: center;
            gap: 12px;
            flex-wrap: wrap;
        }}
        .rq-status-pill {{
            display: inline-flex;
            align-items: center;
            gap: 7px;
            background: {T['pill_bg']};
            border: 1px solid {T['pill_border']};
            color: {T['pill_text']} !important;
            padding: 6px 13px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 600;
        }}
        .rq-status-dot {{
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #0070F3;
            box-shadow: 0 0 0 3px rgba(0, 112, 243, 0.25);
            display: inline-block;
        }}
        .linkedin-pill-btn {{
            display: inline-flex;
            align-items: center;
            background: {T['linkedin_bg']};
            color: {T['linkedin_text']} !important;
            text-decoration: none !important;
            padding: 8px 16px;
            border-radius: 10px;
            font-size: 12.5px;
            font-weight: 600;
            transition: all 0.18s ease;
        }}
        .linkedin-pill-btn:hover {{
            background: #0A66C2;
            transform: translateY(-1px);
            box-shadow: 0 4px 14px rgba(10, 102, 194, 0.35);
        }}

        /* KPI Cards */
        .kpi-card {{
            background: {T['surface']};
            border: 1px solid {T['border']};
            border-radius: 15px;
            padding: 1.2rem 1.3rem;
            box-shadow: {T['card_shadow']};
            transition: border-color 0.18s ease, box-shadow 0.18s ease, transform 0.18s ease;
            position: relative;
            overflow: hidden;
            height: 100%;
        }}
        .kpi-card::before {{
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 3px;
            background: var(--rq-gradient);
            opacity: 0;
            transition: opacity 0.18s ease;
        }}
        .kpi-card:hover {{
            border-color: #3B82F6;
            transform: translateY(-1px);
        }}
        .kpi-card:hover::before {{ opacity: 1; }}
        .kpi-top {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.45rem;
        }}
        .kpi-label {{
            font-size: 11px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: {T['muted']} !important;
        }}
        .kpi-icon {{
            width: 32px;
            height: 32px;
            border-radius: 9px;
            background: linear-gradient(135deg, rgba(0, 112, 243, 0.14), rgba(109, 40, 217, 0.18));
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-size: 15px;
        }}
        .kpi-value {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.9rem;
            font-weight: 800;
            color: {T['text']} !important;
            letter-spacing: -0.025em;
            font-variant-numeric: tabular-nums;
            line-height: 1.15;
            margin-bottom: 0.55rem;
        }}
        .kpi-foot {{
            display: flex;
            align-items: center;
            gap: 8px;
            flex-wrap: wrap;
        }}
        .kpi-badge {{
            display: inline-flex;
            align-items: center;
            padding: 2px 9px;
            border-radius: 999px;
            font-size: 11px;
            font-weight: 600;
        }}
        .badge-good {{ background: {T['badge_good_bg']}; color: {T['badge_good_fg']} !important; }}
        .badge-warn {{ background: {T['badge_warn_bg']}; color: {T['badge_warn_fg']} !important; }}
        .badge-bad  {{ background: {T['badge_bad_bg']};  color: {T['badge_bad_fg']} !important; }}
        .badge-info {{ background: {T['badge_info_bg']}; color: {T['badge_info_fg']} !important; }}
        .kpi-sub {{
            font-size: 11.5px;
            color: {T['muted']} !important;
        }}

        /* Pill Tabs */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 8px;
            background-color: {T['surface']} !important;
            padding: 7px !important;
            border-radius: 14px !important;
            border: 1px solid {T['border']} !important;
            margin-bottom: 1.25rem !important;
            box-shadow: {T['card_shadow']} !important;
        }}
        .stTabs [data-baseweb="tab"] {{
            height: 38px !important;
            border-radius: 9px !important;
            padding: 0 18px !important;
            font-size: 0.86rem !important;
            font-weight: 600 !important;
            color: {T['muted']} !important;
            background-color: transparent !important;
            border: none !important;
        }}
        .stTabs [data-baseweb="tab"] p {{
            color: {T['text_secondary']} !important;
        }}
        .stTabs [data-baseweb="tab"]:hover {{
            background-color: {T['tab_hover']} !important;
        }}
        .stTabs [aria-selected="true"] {{
            background: var(--rq-gradient) !important;
            box-shadow: 0 4px 12px rgba(37, 65, 232, 0.3) !important;
        }}
        .stTabs [aria-selected="true"] p {{
            color: #FFFFFF !important;
        }}
        .stTabs [data-baseweb="tab-highlight"],
        .stTabs [data-baseweb="tab-border"] {{
            display: none !important;
        }}

        /* Buttons */
        .stButton > button[kind="primary"],
        .stDownloadButton > button {{
            background: var(--rq-gradient) !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
        }}
        .stDownloadButton > button p,
        .stButton > button[kind="primary"] p {{
            color: #FFFFFF !important;
        }}

        /* Section Typography & Strategy Card */
        .section-heading {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-size: 1.05rem;
            font-weight: 700;
            color: {T['text']} !important;
            margin: 0.2rem 0 0.15rem 0;
        }}
        .section-sub {{
            font-size: 0.83rem;
            color: {T['muted']} !important;
            margin-bottom: 0.75rem;
        }}
        .strategy-card {{
            background: {T['surface']};
            border: 1px solid {T['border']};
            border-left: 4px solid #2541E8;
            border-radius: 14px;
            padding: 1.4rem 1.65rem;
            box-shadow: {T['card_shadow']};
            color: {T['text']} !important;
        }}
        .creator-card {{
            background: {T['creator_grad']};
            border: 1px solid {T['border']};
            border-radius: 12px;
            padding: 0.95rem 1rem;
            margin-top: 1.2rem;
        }}
        .creator-kicker {{
            font-size: 10.5px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: {T['muted']} !important;
        }}
        .creator-name {{
            font-family: 'Plus Jakarta Sans', sans-serif;
            font-weight: 700;
            font-size: 14.5px;
            color: {T['text']} !important;
            margin-top: 2px;
        }}
        .creator-role {{
            font-size: 11.5px;
            color: {T['muted']} !important;
        }}
        .creator-card a {{
            display: inline-flex;
            align-items: center;
            margin-top: 0.65rem;
            background: var(--rq-gradient);
            color: #FFFFFF !important;
            text-decoration: none !important;
            padding: 8px 12px;
            border-radius: 9px;
            font-size: 12px;
            font-weight: 600;
            width: 100%;
            justify-content: center;
        }}
        .saas-footer {{
            margin-top: 2.25rem;
            padding-top: 1rem;
            border-top: 1px solid {T['border']};
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.75rem;
            font-size: 0.82rem;
            color: {T['muted']} !important;
        }}
        .saas-footer a {{
            color: #38BDF8 !important;
            font-weight: 600;
            text-decoration: none;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


def render_kpi_card(
    label: str,
    value: str,
    badge_text: str,
    badge_type: str = "info",
    subtext: str = "",
    icon: str = "●",
    tooltip: str = "",
) -> None:
    """Render a RetentionIQ brand-styled SaaS KPI card."""
    title_attr = f' title="{tooltip}"' if tooltip else ""
    sub_html = f'<span class="kpi-sub">{subtext}</span>' if subtext else ""
    st.markdown(
        f"""
        <div class="kpi-card"{title_attr}>
            <div class="kpi-top">
                <span class="kpi-label">{label}</span>
                <span class="kpi-icon">{icon}</span>
            </div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-foot">
                <span class="kpi-badge badge-{badge_type}">{badge_text}</span>
                {sub_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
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
# Top RetentionIQ Brand Header Bar
# ---------------------------------------------------------------------------
cohort_pill = (
    f"Filtered: {len(df_filtered):,} / {len(df_raw):,} Learners"
    if len(df_filtered) < len(df_raw)
    else f"Live Cohort · {len(df_raw):,} Learners · {df_raw['campus'].nunique()} Campuses"
)
logo_img_html = (
    f'<div class="rq-logo-badge"><img class="rq-brand-logo" src="data:image/png;base64,{LOGO_B64}" alt="RetentionIQ"/></div>'
    if LOGO_B64
    else '<div style="font-family:Plus Jakarta Sans,sans-serif;font-size:1.5rem;font-weight:800;">RetentionIQ</div>'
)

st.markdown(
    f"""
    <div class="rq-topbar">
        <div class="rq-accent-stripe"></div>
        <div class="rq-topbar-inner">
            <div>{logo_img_html}</div>
            <div class="rq-topbar-right">
                <span class="rq-status-pill"><span class="rq-status-dot"></span>{cohort_pill}</span>
                <a class="linkedin-pill-btn" href="{LINKEDIN_URL}" target="_blank" rel="noopener noreferrer">
                    {LINKEDIN_SVG}Built by Adit Arora ↗
                </a>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Main Navigation Tabs
# ---------------------------------------------------------------------------
tab_exec, tab_coll, tab_pred, tab_ml, tab_ai, tab_method = st.tabs(
    [
        "Overview",
        "Collections",
        "Risk & Action Queue",
        "Predictive ML Lab",
        "AI Strategy",
        "Methodology",
    ]
)

# ===========================================================================
# TAB 1: EXECUTIVE OVERVIEW
# ===========================================================================
with tab_exec:
    ret_pct = exec_metrics["retention_rate"] * 100
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card(
            "Total Enrolled",
            f"{exec_metrics['total_enrolled']:,}",
            f"{df_filtered['campus'].nunique()} Campuses",
            "info",
            "Historical & active records",
            "👥",
        )
    with k2:
        render_kpi_card(
            "Active Students",
            f"{exec_metrics['active_count']:,}",
            "▲ Active Base",
            "good",
            f"{ret_pct:.1f}% of enrolled cohort",
            "🎓",
        )
    with k3:
        render_kpi_card(
            "Total Dropouts",
            f"{exec_metrics['dropout_count']:,}",
            "▼ Needs Attention",
            "bad",
            f"{100 - ret_pct:.1f}% cumulative attrition",
            "📉",
        )
    with k4:
        render_kpi_card(
            "Retention Rate",
            f"{ret_pct:.1f}%",
            "▲ On Target" if ret_pct >= 75 else "▼ Below 75% Target",
            "good" if ret_pct >= 75 else "warn",
            "Target benchmark: 75.0%",
            "🎯",
        )

    st.write("")
    c_left, c_right = st.columns(2, gap="medium")
    with c_left:
        with st.container(border=True):
            st.plotly_chart(
                apply_chart_theme(chart_risk_donut(exec_metrics["risk_tiers"]), dark_mode),
                use_container_width=True,
                config=PLOTLY_CONFIG,
            )
    with c_right:
        with st.container(border=True):
            st.plotly_chart(
                apply_chart_theme(chart_dropout_reasons(exec_metrics["dropout_drivers"]), dark_mode),
                use_container_width=True,
                config=PLOTLY_CONFIG,
            )

    with st.container(border=True):
        st.markdown('<div class="section-heading">Campus Retention & Dropout Performance</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">Ranked by cumulative dropout rate across all active and historical enrollments.</div>', unsafe_allow_html=True)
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
    eff_pct = coll_metrics["efficiency"] * 100
    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        render_kpi_card(
            "Total Scheduled",
            format_inr_compact(coll_metrics["total_scheduled"]),
            "Billed to Date",
            "info",
            format_inr(coll_metrics["total_scheduled"]),
            "🧾",
            tooltip=format_inr(coll_metrics["total_scheduled"]),
        )
    with c2:
        render_kpi_card(
            "Total Received",
            format_inr_compact(coll_metrics["total_received"]),
            "▲ Realized",
            "good",
            format_inr(coll_metrics["total_received"]),
            "💳",
            tooltip=format_inr(coll_metrics["total_received"]),
        )
    with c3:
        render_kpi_card(
            "Total Outstanding",
            format_inr_compact(coll_metrics["total_outstanding"]),
            "▼ Receivables",
            "bad",
            format_inr(coll_metrics["total_outstanding"]),
            "⚠️",
            tooltip=format_inr(coll_metrics["total_outstanding"]),
        )
    with c4:
        render_kpi_card(
            "Collection Efficiency",
            f"{eff_pct:.1f}%",
            "▲ On Track" if eff_pct >= 90 else "▼ Below 90% Target",
            "good" if eff_pct >= 90 else "warn",
            "Target benchmark: 90.0%",
            "📈",
        )

    st.write("")
    f_left, f_right = st.columns(2, gap="medium")
    with f_left:
        with st.container(border=True):
            st.plotly_chart(
                apply_chart_theme(
                    chart_collections_donut(
                        coll_metrics["total_received"], coll_metrics["total_outstanding"]
                    ),
                    dark_mode,
                ),
                use_container_width=True,
                config=PLOTLY_CONFIG,
            )
    with f_right:
        with st.container(border=True):
            st.plotly_chart(
                apply_chart_theme(chart_campus_outstanding(coll_metrics["campus_ledger"]), dark_mode),
                use_container_width=True,
                config=PLOTLY_CONFIG,
            )

    with st.container(border=True):
        st.markdown('<div class="section-heading">Campus Outstanding Fees Ledger</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-sub">Complete fee realization breakdown formatted in Indian Rupee grouping.</div>', unsafe_allow_html=True)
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
    flag_pct = pred_metrics["high_flag_rate"] * 100
    p1, p2, p3, p4 = st.columns(4, gap="medium")
    with p1:
        render_kpi_card(
            "Active Evaluated",
            f"{pred_metrics['active_count']:,}",
            "100% Scored",
            "info",
            "Real-time 100-pt engine",
            "⚡",
        )
    with p2:
        render_kpi_card(
            "High Risk Volume",
            f"{pred_metrics['high_count']:,}",
            "▼ Immediate Action",
            "bad",
            f"Score ≥ {risk_cfg.high_risk_cutoff} points",
            "🚨",
        )
    with p3:
        render_kpi_card(
            "Medium Risk Volume",
            f"{pred_metrics['med_count']:,}",
            "● Watchlist",
            "warn",
            f"Score {risk_cfg.medium_risk_cutoff}–{risk_cfg.high_risk_cutoff - 1} points",
            "👀",
        )
    with p4:
        render_kpi_card(
            "High Risk Flag Rate",
            f"{flag_pct:.1f}%",
            "▲ Contained" if flag_pct <= 5.0 else "▼ Elevated",
            "good" if flag_pct <= 5.0 else "bad",
            "Threshold: ≤ 5.0% of active",
            "🛡️",
        )

    st.write("")
    p_left, p_right = st.columns(2, gap="medium")
    with p_left:
        with st.container(border=True):
            st.plotly_chart(
                apply_chart_theme(chart_risk_drivers(pred_metrics["drivers_df"]), dark_mode),
                use_container_width=True,
                config=PLOTLY_CONFIG,
            )
    with p_right:
        with st.container(border=True):
            st.plotly_chart(
                apply_chart_theme(chart_campus_vulnerability(pred_metrics["campus_vuln"]), dark_mode),
                use_container_width=True,
                config=PLOTLY_CONFIG,
            )

    with st.container(border=True):
        st.markdown('<div class="section-heading">Micro-Targeted Counseling Action Queue</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-sub">Prioritized intervention queue pairing each flagged student with driver-specific outreach actions.</div>',
            unsafe_allow_html=True,
        )

        col_f1, col_f2, col_f3 = st.columns([2, 2, 1])
        with col_f1:
            tier_filter = st.multiselect(
                "Filter by Risk Tier",
                ["High", "Medium", "Low"],
                default=["High", "Medium"],
            )
        with col_f2:
            search_adm = st.text_input(
                "Search Admission No. or Program", placeholder="e.g. STU-100042..."
            )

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
                label="⬇️ Export CSV",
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
                "admission_no": "Student ID",
                "campus": "Campus",
                "Degree name": "Program",
                "course_phase": "Phase",
                "Overall attendance %": st.column_config.NumberColumn("Attendance %", format="%.1f%%"),
                "Attendance % for first 90 days after batch launch": st.column_config.NumberColumn(
                    "First 90d %", format="%.1f%%"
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
    try:
        with st.spinner("Training Logistic Regression & Random Forest locally..."):
            ml_bundle = run_ml_training(df_filtered)

        with st.container(border=True):
            ml_ctrl1, ml_ctrl2 = st.columns([2, 2])
            with ml_ctrl1:
                selected_model = st.radio(
                    "Active Scoring Model (100% Local scikit-learn · Zero API Tokens)",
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
        m1, m2, m3, m4 = st.columns(4, gap="medium")
        with m1:
            render_kpi_card(
                "ROC-AUC Score",
                f"{res['roc_auc']:.3f}",
                "▲ Strong Lift" if res["roc_auc"] >= 0.80 else "● Moderate",
                "good" if res["roc_auc"] >= 0.80 else "warn",
                "Held-out 20% test set",
                "📐",
            )
        with m2:
            render_kpi_card(
                "Precision",
                f"{res['precision']*100:.1f}%",
                "Signal Purity",
                "info",
                "True dropouts among flags",
                "🎯",
            )
        with m3:
            render_kpi_card(
                "Recall",
                f"{res['recall']*100:.1f}%",
                "Dropouts Caught",
                "good",
                "Balanced class weighting",
                "🔍",
            )
        with m4:
            render_kpi_card(
                "F1-Score",
                f"{res['f1']*100:.1f}%",
                f"{ml_bundle['train_size']:,} / {ml_bundle['test_size']:,} Split",
                "info",
                "Zero post-dropout leakage",
                "⚖️",
            )

        st.write("")
        ml_c1, ml_c2 = st.columns(2, gap="medium")
        with ml_c1:
            with st.container(border=True):
                st.plotly_chart(
                    apply_chart_theme(chart_roc_curves(ml_bundle["models"]), dark_mode),
                    use_container_width=True,
                    config=PLOTLY_CONFIG,
                )
        with ml_c2:
            with st.container(border=True):
                st.plotly_chart(
                    apply_chart_theme(
                        chart_feature_importance(res["feature_importance"], selected_model),
                        dark_mode,
                    ),
                    use_container_width=True,
                    config=PLOTLY_CONFIG,
                )

        ml_scored = score_active_with_ml(
            scored_active, res["pipeline"], ml_bundle["feature_cols"]
        )

        with st.container(border=True):
            st.plotly_chart(
                apply_chart_theme(
                    chart_rule_vs_ml_scatter(
                        ml_scored, float(ml_threshold), risk_cfg.high_risk_cutoff
                    ),
                    dark_mode,
                ),
                use_container_width=True,
                config=PLOTLY_CONFIG,
            )

        hidden_risk = ml_scored[
            (ml_scored["risk_tier"] != "High")
            & (ml_scored["ml_dropout_prob"] >= ml_threshold)
        ].copy()

        with st.container(border=True):
            hr_col1, hr_col2 = st.columns([3, 1])
            with hr_col1:
                st.markdown(
                    f'<div class="section-heading">Hidden-Risk Discovery ({len(hidden_risk):,} Active Learners)</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="section-sub">Learners scoring Low/Medium on rigid rules (&lt;{risk_cfg.high_risk_cutoff} pts) who carry ≥{ml_threshold}% predicted dropout probability under {selected_model}.</div>',
                    unsafe_allow_html=True,
                )
            with hr_col2:
                st.download_button(
                    label="⬇️ Export Hidden Risk",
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
                    "admission_no": "Student ID",
                    "campus": "Campus",
                    "Degree name": "Program",
                    "course_phase": "Phase",
                    "Overall attendance %": st.column_config.NumberColumn("Attendance %", format="%.1f%%"),
                    "fee_paid_ratio": st.column_config.NumberColumn("Fees Paid %", format="%.1f%%"),
                    "risk_score": "Rule Score",
                    "risk_tier": "Rule Tier",
                    "ml_dropout_prob": st.column_config.ProgressColumn(
                        "ML Prob %", format="%.1f%%", min_value=0, max_value=100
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
    ai_col1, ai_col2 = st.columns([3, 2], gap="medium")
    with ai_col1:
        st.markdown('<div class="section-heading">Live Cohort Executive Brief</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-sub">Instant, data-bound retention synthesis updated automatically with your active filters (zero API tokens).</div>',
            unsafe_allow_html=True,
        )
        deterministic_md = generate_deterministic_strategy(
            exec_metrics, coll_metrics, pred_metrics
        )
        st.markdown(f'<div class="strategy-card">{deterministic_md}</div>', unsafe_allow_html=True)

    with ai_col2:
        with st.container(border=True):
            st.markdown('<div class="section-heading">✨ Live Gemini Strategy Generator</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="section-sub">Optional on-demand LLM synthesis using aggregated cohort KPIs only.</div>',
                unsafe_allow_html=True,
            )
            default_secret_key = ""
            try:
                default_secret_key = st.secrets.get("GEMINI_API_KEY", "")
            except Exception:
                default_secret_key = ""

            api_key = st.text_input(
                "Gemini API Key (optional)",
                value=default_secret_key,
                type="password",
                help="Store GEMINI_API_KEY in Streamlit Cloud Secrets for automatic use.",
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
                st.divider()
                st.markdown(st.session_state["gemini_strategy_output"])

            with st.expander("Inspect Aggregated JSON Payload"):
                st.json(build_summary_payload(exec_metrics, coll_metrics, pred_metrics))

# ===========================================================================
# TAB 6: METHODOLOGY & PROBLEM STATEMENT
# ===========================================================================
with tab_method:
    with st.container(border=True):
        st.markdown('<div class="section-heading">Problem Statement & Dual-Engine Risk Architecture</div>', unsafe_allow_html=True)
        st.markdown(
            """
            **Core Question:** *How do you shift student operations from reactive dropout reporting to proactive, data-driven retention?*

            **RetentionIQ** pairs a **transparent 100-point Rule-Based Risk Engine** (for immediate Day-1
            campus accountability) with **local scikit-learn ML models** (Logistic Regression & Random Forest)
            that learn non-linear churn probabilities from historical outcomes.
            """
        )

    st.write("")
    m1, m2, m3, m4 = st.columns(4, gap="medium")
    with m1:
        render_kpi_card(
            "Low Attendance",
            f"+{risk_cfg.attendance_weight} pts",
            f"< {risk_cfg.attendance_threshold:.0f}% Overall",
            "bad",
            "Strongest immediate churn signal",
            "📅",
        )
    with m2:
        render_kpi_card(
            "Fee Defaulting",
            f"+{risk_cfg.fee_default_weight} pts",
            f"< {risk_cfg.fee_paid_ratio_threshold*100:.0f}% Paid",
            "warn",
            "Captures financial friction early",
            "💳",
        )
    with m3:
        render_kpi_card(
            "Theory Phase",
            f"+{risk_cfg.theory_phase_weight} pts",
            "Vulnerable Stage",
            "info",
            "Pre-internship motivation dip",
            "📚",
        )
    with m4:
        render_kpi_card(
            "Engagement Drop",
            f"+{risk_cfg.engagement_drop_weight} pts",
            f"> {risk_cfg.engagement_drop_threshold:.0f}pp Decline",
            "warn",
            "Drop vs. first-90-day baseline",
            "📉",
        )

    st.write("")
    with st.container(border=True):
        st.markdown(
            f"""
            #### Risk Tier Segmentation & ML Validation
            - **High Risk (`≥ {risk_cfg.high_risk_cutoff}` pts):** Requires compounding red flags (e.g., severe absenteeism + fee defaulting). Triggers immediate 1-on-1 counselor & finance outreach.
            - **Medium Risk (`{risk_cfg.medium_risk_cutoff}–{risk_cfg.high_risk_cutoff - 1}` pts):** Early warning cohort for mentor check-ins and preventative support.
            - **Low Risk (`< {risk_cfg.medium_risk_cutoff}` pts):** Standard periodic monitoring.
            - **Local ML Validation (`scikit-learn`):** Trained on an 80/20 stratified holdout split with balanced class weights and strict target-leakage exclusion (`dropout_date`, `reason_category`, `manual_dropout_reason` removed) to surface **Hidden-Risk** students missed by fixed rules.
            """
        )

# ---------------------------------------------------------------------------
# SaaS Footer with LinkedIn Profile Credit
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="saas-footer">
        <div><strong>RetentionIQ</strong> · Student Retention & Predictive Dropout Intelligence Platform</div>
        <div>
            Designed &amp; engineered by
            <a href="{LINKEDIN_URL}" target="_blank" rel="noopener noreferrer">{LINKEDIN_SVG}Adit Arora</a>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
