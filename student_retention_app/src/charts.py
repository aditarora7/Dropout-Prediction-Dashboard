"""Interactive Plotly charts styled with the executive navy palette (#2B3674)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

NAVY = "#2B3674"
INDIGO = "#4318FF"
TEAL = "#05CD99"
AMBER = "#FFB547"
CORAL = "#EE5D50"
SLATE = "#A3AED0"
BG_TRANSPARENT = "rgba(0,0,0,0)"

BASE_LAYOUT = dict(
    font=dict(family="Inter, Montserrat, sans-serif", color=NAVY, size=12),
    paper_bgcolor=BG_TRANSPARENT,
    plot_bgcolor=BG_TRANSPARENT,
    margin=dict(l=16, r=16, t=44, b=16),
    hoverlabel=dict(bgcolor="white", font_size=12, font_color=NAVY),
)


def chart_risk_donut(risk_tiers: pd.DataFrame) -> go.Figure:
    """Donut chart of Active Student Risk Tier Distribution."""
    color_map = {"High": CORAL, "Medium": AMBER, "Low": TEAL}
    colors = [color_map.get(k, SLATE) for k in risk_tiers["Tier Key"]]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=risk_tiers["Risk Tier"],
                values=risk_tiers["Student Count"],
                hole=0.58,
                marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
                textinfo="percent+value",
                textposition="outside",
                hovertemplate="<b>%{label}</b><br>Students: %{value:,}<br>Share: %{percent}<extra></extra>",
            )
        ]
    )
    total_active = int(risk_tiers["Student Count"].sum())
    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text="Active Student Risk Distribution", font=dict(size=15, color=NAVY)),
        legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
        annotations=[
            dict(
                text=f"<b>{total_active:,}</b><br>Active",
                x=0.5,
                y=0.5,
                font=dict(size=15, color=NAVY),
                showarrow=False,
            )
        ],
        height=370,
    )
    return fig


def chart_dropout_reasons(dropout_drivers: pd.DataFrame, top_n: int = 8) -> go.Figure:
    """Horizontal bar chart of Top Dropout Drivers by Reason Category."""
    plot_df = dropout_drivers.head(top_n).sort_values("Volume", ascending=True)
    colors = [
        SLATE if r == "N/A" else (CORAL if i == len(plot_df) - 1 else INDIGO)
        for i, r in enumerate(plot_df["Reason Category"])
    ]

    fig = go.Figure(
        go.Bar(
            x=plot_df["Volume"],
            y=plot_df["Reason Category"],
            orientation="h",
            marker=dict(color=colors, cornerradius=6),
            text=plot_df["Volume"].map(lambda v: f"{v:,}"),
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Dropouts: %{x:,}<extra></extra>",
        )
    )
    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text="Dropout Volume by Reason Category", font=dict(size=15, color=NAVY)),
        xaxis=dict(title="Dropout Count", showgrid=True, gridcolor="#EDF2F7"),
        yaxis=dict(title="", automargin=True),
        height=370,
    )
    return fig


def chart_collections_donut(received: float, outstanding: float) -> go.Figure:
    """Donut chart comparing Fees Received vs. Outstanding."""
    outstanding_pos = max(outstanding, 0.0)
    fig = go.Figure(
        data=[
            go.Pie(
                labels=["Fees Received", "Fees Outstanding"],
                values=[max(received, 0.0), outstanding_pos],
                hole=0.58,
                marker=dict(colors=[TEAL, CORAL], line=dict(color="#FFFFFF", width=2)),
                textinfo="percent",
                hovertemplate="<b>%{label}</b><br>Amount: ₹%{value:,.0f}<br>Share: %{percent}<extra></extra>",
            )
        ]
    )
    eff = (received / (received + outstanding) * 100) if (received + outstanding) > 0 else 0
    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text="Collection Status (Received vs. Outstanding)", font=dict(size=15, color=NAVY)),
        legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
        annotations=[
            dict(
                text=f"<b>{eff:.1f}%</b><br>Collected",
                x=0.5,
                y=0.5,
                font=dict(size=16, color=NAVY),
                showarrow=False,
            )
        ],
        height=370,
    )
    return fig


def chart_campus_outstanding(campus_ledger: pd.DataFrame, top_n: int = 10) -> go.Figure:
    """Horizontal bar chart of Campuses with Highest Outstanding Fees."""
    plot_df = (
        campus_ledger.sort_values("Outstanding", ascending=False)
        .head(top_n)
        .sort_values("Outstanding", ascending=True)
    )
    plot_df["Outstanding_Cr"] = plot_df["Outstanding"] / 1e7

    fig = go.Figure(
        go.Bar(
            x=plot_df["Outstanding_Cr"],
            y=plot_df["Campus Name"],
            orientation="h",
            marker=dict(color=CORAL, cornerradius=6),
            text=plot_df["Outstanding"].map(lambda v: f"₹{v/1e5:.1f}L"),
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Outstanding: ₹%{customdata:,.0f}<extra></extra>",
            customdata=plot_df["Outstanding"],
        )
    )
    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text=f"Top {top_n} Campuses by Outstanding Fees", font=dict(size=15, color=NAVY)),
        xaxis=dict(title="Outstanding Fees (₹ Crores)", showgrid=True, gridcolor="#EDF2F7"),
        yaxis=dict(title="", automargin=True),
        height=370,
    )
    return fig


def chart_risk_drivers(drivers_df: pd.DataFrame) -> go.Figure:
    """Bar chart showing Primary Risk Driver Incidences among High-Risk Students."""
    plot_df = drivers_df.sort_values("High-Risk Incidences", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=plot_df["High-Risk Incidences"],
            y=plot_df["Risk Driver"],
            orientation="h",
            marker=dict(color=[AMBER, INDIGO, CORAL, NAVY][: len(plot_df)], cornerradius=6),
            text=plot_df["High-Risk Incidences"].map(lambda v: f"{v:,}"),
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>High-Risk Students Flagged: %{x:,}<extra></extra>",
        )
    )
    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text="Driver Impact Analysis (High-Risk Cohort)", font=dict(size=15, color=NAVY)),
        xaxis=dict(title="High-Risk Student Incidences", showgrid=True, gridcolor="#EDF2F7"),
        yaxis=dict(title="", automargin=True),
        height=360,
    )
    return fig


def chart_campus_vulnerability(campus_vuln: pd.DataFrame, top_n: int = 10) -> go.Figure:
    """Bar chart of Campus High-Risk Vulnerability (% High Risk with volume labels)."""
    plot_df = campus_vuln[campus_vuln["High Risk"] > 0].head(top_n).copy()
    if plot_df.empty:
        plot_df = campus_vuln.head(top_n).copy()
    plot_df = plot_df.sort_values("Risk %", ascending=True)

    fig = px.bar(
        plot_df,
        x="Risk %",
        y="Campus Name",
        orientation="h",
        color="High Risk",
        color_continuous_scale=["#FFB547", "#EE5D50", "#B91C1C"],
        text=plot_df.apply(lambda r: f"{r['Risk %']:.1f}% ({int(r['High Risk'])})", axis=1),
        hover_data={"Active": True, "High Risk": True, "Medium Risk": True, "Risk %": ":.1f"},
    )
    fig.update_traces(textposition="outside", marker_cornerradius=6)
    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text="Campus Vulnerability (% High Risk & Volume)", font=dict(size=15, color=NAVY)),
        xaxis=dict(title="High-Risk Rate (%)", showgrid=True, gridcolor="#EDF2F7"),
        yaxis=dict(title="", automargin=True),
        coloraxis_colorbar=dict(title="High Risk<br>Volume"),
        height=360,
    )
    return fig


def chart_roc_curves(models_dict: dict) -> go.Figure:
    """ROC-AUC comparison curve for Logistic Regression vs. Random Forest."""
    fig = go.Figure()
    palette = {"Logistic Regression": INDIGO, "Random Forest": TEAL}

    for name, res in models_dict.items():
        fig.add_trace(
            go.Scatter(
                x=res["fpr"],
                y=res["tpr"],
                mode="lines",
                name=f"{name} (AUC = {res['roc_auc']:.3f})",
                line=dict(color=palette.get(name, NAVY), width=3),
                hovertemplate="FPR: %{x:.2f}<br>TPR: %{y:.2f}<extra></extra>",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline (AUC = 0.500)",
            line=dict(color=SLATE, width=2, dash="dash"),
        )
    )

    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text="Model Validation: ROC Curve Comparison", font=dict(size=15, color=NAVY)),
        xaxis=dict(title="False Positive Rate", showgrid=True, gridcolor="#EDF2F7"),
        yaxis=dict(title="True Positive Rate (Recall)", showgrid=True, gridcolor="#EDF2F7"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
        height=370,
    )
    return fig


def chart_feature_importance(imp_df: pd.DataFrame, model_name: str) -> go.Figure:
    """Horizontal bar chart of aggregated feature importance for the selected ML model."""
    plot_df = imp_df.head(10).sort_values("Share %", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=plot_df["Share %"],
            y=plot_df["Feature"],
            orientation="h",
            marker=dict(color=INDIGO, cornerradius=6),
            text=plot_df["Share %"].map(lambda v: f"{v:.1f}%"),
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Relative Importance: %{x:.1f}%<extra></extra>",
        )
    )
    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text=f"Feature Importance ({model_name})", font=dict(size=15, color=NAVY)),
        xaxis=dict(title="Relative Importance (%)", showgrid=True, gridcolor="#EDF2F7"),
        yaxis=dict(title="", automargin=True),
        height=370,
    )
    return fig


def chart_rule_vs_ml_scatter(
    ml_scored_active: pd.DataFrame, prob_threshold: float, rule_high_cut: int
) -> go.Figure:
    """Scatter comparing Rule-Based Risk Score (0-100) vs. ML Dropout Probability (%)."""
    plot_df = ml_scored_active.copy()
    if len(plot_df) > 1500:
        plot_df = plot_df.sample(1500, random_state=42)

    color_map = {"High": CORAL, "Medium": AMBER, "Low": TEAL}
    fig = px.scatter(
        plot_df,
        x="risk_score",
        y="ml_dropout_prob",
        color="risk_tier",
        color_discrete_map=color_map,
        hover_data={
            "admission_no": True,
            "campus": True,
            "Overall attendance %": ":.1f",
            "risk_score": True,
            "ml_dropout_prob": ":.1f",
        },
        opacity=0.72,
    )
    fig.add_hline(
        y=prob_threshold,
        line_dash="dot",
        line_color=CORAL,
        annotation_text=f"ML Alert Threshold ({prob_threshold:.0f}%)",
        annotation_position="top left",
    )
    fig.add_vline(
        x=rule_high_cut,
        line_dash="dot",
        line_color=NAVY,
        annotation_text=f"Rule High-Risk Cutoff ({rule_high_cut})",
        annotation_position="top right",
    )
    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(
            text="Rule-Based Score vs. ML Dropout Probability (Hidden-Risk Quadrant = Top Left)",
            font=dict(size=15, color=NAVY),
        ),
        xaxis=dict(title="Rule-Based Risk Score (0–100)", showgrid=True, gridcolor="#EDF2F7"),
        yaxis=dict(title="ML Predicted Dropout Probability (%)", showgrid=True, gridcolor="#EDF2F7"),
        legend_title_text="Rule Tier",
        height=400,
    )
    return fig
