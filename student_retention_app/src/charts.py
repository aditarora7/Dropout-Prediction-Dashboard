"""Interactive Plotly charts harmonized with the RetentionIQ brand palette.

Palette derived directly from the RetentionIQ logo:
- Midnight Ink (#070B1E)
- Electric Azure (#0070F3)
- Royal Indigo (#2541E8)
- Vibrant Violet (#6D28D9)
- Semantic accents: Emerald (#10B981), Amber (#F59E0B), Rose (#EF4444)
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

MIDNIGHT = "#070B1E"
STEEL = "#4B5563"
SLATE_400 = "#94A3B8"
ICE_GRID = "#EEF2FA"
ELECTRIC_BLUE = "#0070F3"
ROYAL_INDIGO = "#2541E8"
VIOLET = "#6D28D9"
EMERALD = "#10B981"
AMBER = "#F59E0B"
ROSE = "#EF4444"
BG_TRANSPARENT = "rgba(0,0,0,0)"

BASE_LAYOUT = dict(
    font=dict(family="Inter, Plus Jakarta Sans, -apple-system, sans-serif", color=MIDNIGHT, size=12),
    paper_bgcolor=BG_TRANSPARENT,
    plot_bgcolor=BG_TRANSPARENT,
    margin=dict(l=12, r=20, t=44, b=16),
    hoverlabel=dict(
        bgcolor=MIDNIGHT,
        bordercolor=MIDNIGHT,
        font=dict(size=12, color="#FFFFFF", family="Inter, sans-serif"),
    ),
)

PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}


def chart_risk_donut(risk_tiers: pd.DataFrame) -> go.Figure:
    """Donut chart of Active Student Risk Tier Distribution."""
    color_map = {"High": ROSE, "Medium": AMBER, "Low": ELECTRIC_BLUE}
    colors = [color_map.get(k, SLATE_400) for k in risk_tiers["Tier Key"]]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=risk_tiers["Risk Tier"],
                values=risk_tiers["Student Count"],
                hole=0.65,
                marker=dict(colors=colors, line=dict(color="#FFFFFF", width=3)),
                textinfo="percent",
                textfont=dict(size=12, color=MIDNIGHT),
                textposition="outside",
                hovertemplate="<b>%{label}</b><br>Students: %{value:,}<br>Share: %{percent}<extra></extra>",
            )
        ]
    )
    total_active = int(risk_tiers["Student Count"].sum())
    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text="Active Student Risk Distribution", font=dict(size=14, color=MIDNIGHT)),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.16,
            xanchor="center",
            x=0.5,
            font=dict(size=11, color=STEEL),
        ),
        annotations=[
            dict(
                text=f"<b>{total_active:,}</b><br><span style='color:#64748B;font-size:11px'>Active</span>",
                x=0.5,
                y=0.5,
                font=dict(size=16, color=MIDNIGHT),
                showarrow=False,
            )
        ],
        height=360,
    )
    return fig


def chart_dropout_reasons(dropout_drivers: pd.DataFrame, top_n: int = 8) -> go.Figure:
    """Horizontal bar chart of Top Dropout Drivers by Reason Category."""
    plot_df = dropout_drivers.head(top_n).sort_values("Volume", ascending=True)
    colors = [
        SLATE_400 if r == "N/A" else (VIOLET if i == len(plot_df) - 1 else ELECTRIC_BLUE)
        for i, r in enumerate(plot_df["Reason Category"])
    ]

    fig = go.Figure(
        go.Bar(
            x=plot_df["Volume"],
            y=plot_df["Reason Category"],
            orientation="h",
            marker=dict(color=colors, cornerradius=6),
            text=plot_df["Volume"].map(lambda v: f" {v:,}"),
            textposition="outside",
            textfont=dict(size=11, color=STEEL),
            hovertemplate="<b>%{y}</b><br>Dropouts: %{x:,}<extra></extra>",
        )
    )
    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text="Dropout Volume by Reason Category", font=dict(size=14, color=MIDNIGHT)),
        xaxis=dict(title="", showgrid=True, gridcolor=ICE_GRID, zeroline=False, tickfont=dict(color=STEEL)),
        yaxis=dict(title="", automargin=True, tickfont=dict(color=MIDNIGHT)),
        height=360,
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
                hole=0.65,
                marker=dict(colors=[ELECTRIC_BLUE, VIOLET], line=dict(color="#FFFFFF", width=3)),
                textinfo="percent",
                textfont=dict(size=12, color=MIDNIGHT),
                hovertemplate="<b>%{label}</b><br>Amount: ₹%{value:,.0f}<br>Share: %{percent}<extra></extra>",
            )
        ]
    )
    eff = (received / (received + outstanding) * 100) if (received + outstanding) > 0 else 0
    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text="Collection Status (Received vs. Outstanding)", font=dict(size=14, color=MIDNIGHT)),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.14,
            xanchor="center",
            x=0.5,
            font=dict(size=11, color=STEEL),
        ),
        annotations=[
            dict(
                text=f"<b>{eff:.1f}%</b><br><span style='color:#64748B;font-size:11px'>Collected</span>",
                x=0.5,
                y=0.5,
                font=dict(size=16, color=MIDNIGHT),
                showarrow=False,
            )
        ],
        height=360,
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
            marker=dict(color=ROYAL_INDIGO, cornerradius=6),
            text=plot_df["Outstanding"].map(lambda v: f" ₹{v/1e5:.1f}L"),
            textposition="outside",
            textfont=dict(size=11, color=STEEL),
            hovertemplate="<b>%{y}</b><br>Outstanding: ₹%{customdata:,.0f}<extra></extra>",
            customdata=plot_df["Outstanding"],
        )
    )
    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text=f"Top {top_n} Campuses by Outstanding Fees", font=dict(size=14, color=MIDNIGHT)),
        xaxis=dict(
            title="Outstanding (₹ Crores)",
            showgrid=True,
            gridcolor=ICE_GRID,
            zeroline=False,
            tickfont=dict(color=STEEL),
        ),
        yaxis=dict(title="", automargin=True, tickfont=dict(color=MIDNIGHT)),
        height=360,
    )
    return fig


def chart_risk_drivers(drivers_df: pd.DataFrame) -> go.Figure:
    """Bar chart showing Primary Risk Driver Incidences among High-Risk Students."""
    plot_df = drivers_df.sort_values("High-Risk Incidences", ascending=True)
    bar_colors = [ELECTRIC_BLUE, ROYAL_INDIGO, VIOLET, MIDNIGHT][: len(plot_df)]
    fig = go.Figure(
        go.Bar(
            x=plot_df["High-Risk Incidences"],
            y=plot_df["Risk Driver"],
            orientation="h",
            marker=dict(color=bar_colors, cornerradius=6),
            text=plot_df["High-Risk Incidences"].map(lambda v: f" {v:,}"),
            textposition="outside",
            textfont=dict(size=11, color=STEEL),
            hovertemplate="<b>%{y}</b><br>High-Risk Students Flagged: %{x:,}<extra></extra>",
        )
    )
    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text="Driver Impact Analysis (High-Risk Cohort)", font=dict(size=14, color=MIDNIGHT)),
        xaxis=dict(
            title="High-Risk Incidences",
            showgrid=True,
            gridcolor=ICE_GRID,
            zeroline=False,
            tickfont=dict(color=STEEL),
        ),
        yaxis=dict(title="", automargin=True, tickfont=dict(color=MIDNIGHT)),
        height=350,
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
        color_continuous_scale=["#38BDF8", "#0070F3", "#4F46E5", "#6D28D9"],
        text=plot_df.apply(lambda r: f" {r['Risk %']:.1f}% ({int(r['High Risk'])})", axis=1),
        hover_data={"Active": True, "High Risk": True, "Medium Risk": True, "Risk %": ":.1f"},
    )
    fig.update_traces(textposition="outside", marker_cornerradius=6, textfont=dict(size=11, color=STEEL))
    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text="Campus Vulnerability (% High Risk & Volume)", font=dict(size=14, color=MIDNIGHT)),
        xaxis=dict(
            title="High-Risk Rate (%)",
            showgrid=True,
            gridcolor=ICE_GRID,
            zeroline=False,
            tickfont=dict(color=STEEL),
        ),
        yaxis=dict(title="", automargin=True, tickfont=dict(color=MIDNIGHT)),
        coloraxis_colorbar=dict(title="High Risk", thickness=12, len=0.75),
        height=350,
    )
    return fig


def chart_roc_curves(models_dict: dict) -> go.Figure:
    """ROC-AUC comparison curve for Logistic Regression vs. Random Forest."""
    fig = go.Figure()
    palette = {"Logistic Regression": ELECTRIC_BLUE, "Random Forest": VIOLET}

    for name, res in models_dict.items():
        fig.add_trace(
            go.Scatter(
                x=res["fpr"],
                y=res["tpr"],
                mode="lines",
                name=f"{name} (AUC = {res['roc_auc']:.3f})",
                line=dict(color=palette.get(name, MIDNIGHT), width=3),
                hovertemplate="FPR: %{x:.2f}<br>TPR: %{y:.2f}<extra></extra>",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline (0.500)",
            line=dict(color=SLATE_400, width=1.5, dash="dash"),
        )
    )

    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text="Model Validation: ROC Curve Comparison", font=dict(size=14, color=MIDNIGHT)),
        xaxis=dict(title="False Positive Rate", showgrid=True, gridcolor=ICE_GRID, zeroline=False),
        yaxis=dict(title="True Positive Rate (Recall)", showgrid=True, gridcolor=ICE_GRID, zeroline=False),
        legend=dict(orientation="h", yanchor="bottom", y=-0.24, xanchor="center", x=0.5, font=dict(size=11)),
        height=360,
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
            marker=dict(color=ELECTRIC_BLUE, cornerradius=6),
            text=plot_df["Share %"].map(lambda v: f" {v:.1f}%"),
            textposition="outside",
            textfont=dict(size=11, color=STEEL),
            hovertemplate="<b>%{y}</b><br>Relative Importance: %{x:.1f}%<extra></extra>",
        )
    )
    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(text=f"Feature Importance ({model_name})", font=dict(size=14, color=MIDNIGHT)),
        xaxis=dict(title="Relative Importance (%)", showgrid=True, gridcolor=ICE_GRID, zeroline=False),
        yaxis=dict(title="", automargin=True),
        height=360,
    )
    return fig


def chart_rule_vs_ml_scatter(
    ml_scored_active: pd.DataFrame, prob_threshold: float, rule_high_cut: int
) -> go.Figure:
    """Scatter comparing Rule-Based Risk Score (0-100) vs. ML Dropout Probability (%)."""
    plot_df = ml_scored_active.copy()
    if len(plot_df) > 1500:
        plot_df = plot_df.sample(1500, random_state=42)

    color_map = {"High": ROSE, "Medium": AMBER, "Low": ELECTRIC_BLUE}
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
        line_color=VIOLET,
        annotation_text=f"ML Alert ({prob_threshold:.0f}%)",
        annotation_position="top left",
        annotation_font=dict(color=VIOLET, size=11),
    )
    fig.add_vline(
        x=rule_high_cut,
        line_dash="dot",
        line_color=MIDNIGHT,
        annotation_text=f"Rule High Cutoff ({rule_high_cut})",
        annotation_position="top right",
        annotation_font=dict(color=MIDNIGHT, size=11),
    )
    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(
            text="Rule-Based Score vs. ML Dropout Probability (Top-Left = Hidden Risk)",
            font=dict(size=14, color=MIDNIGHT),
        ),
        xaxis=dict(title="Rule-Based Risk Score (0–100)", showgrid=True, gridcolor=ICE_GRID, zeroline=False),
        yaxis=dict(title="ML Predicted Dropout Probability (%)", showgrid=True, gridcolor=ICE_GRID, zeroline=False),
        legend_title_text="Rule Tier",
        height=390,
    )
    return fig
