"""AI-Driven Insights & Retention Strategy Engine.

Supports both:
1. Live Gemini API generation (via google-genai) using real-time filtered KPIs.
2. Instant deterministic executive briefing (zero-API fallback so the portfolio
   demo always works reliably out-of-the-box).
"""

from __future__ import annotations

import json
from typing import Dict

from src.data_loader import format_inr_compact


def build_summary_payload(
    exec_metrics: Dict, coll_metrics: Dict, pred_metrics: Dict
) -> Dict:
    """Create a compact, privacy-safe aggregated JSON payload for AI analysis."""
    top_drivers = exec_metrics["dropout_drivers"].head(5).to_dict(orient="records")
    worst_campuses = (
        exec_metrics["campus_perf"]
        .query("Enrolled >= 15")
        .head(5)[["Campus Name", "Enrolled", "Dropouts", "Dropout %"]]
        .to_dict(orient="records")
    )
    vuln_campuses = (
        pred_metrics["campus_vuln"]
        .head(5)[["Campus Name", "Active", "High Risk", "Risk %"]]
        .to_dict(orient="records")
    )
    risk_drivers = pred_metrics["drivers_df"][
        ["Risk Driver", "High-Risk Incidences"]
    ].to_dict(orient="records")

    return {
        "executive_kpis": {
            "total_enrolled": exec_metrics["total_enrolled"],
            "active_students": exec_metrics["active_count"],
            "total_dropouts": exec_metrics["dropout_count"],
            "retention_rate_pct": round(exec_metrics["retention_rate"] * 100, 1),
        },
        "collections_kpis": {
            "scheduled_inr": format_inr_compact(coll_metrics["total_scheduled"]),
            "received_inr": format_inr_compact(coll_metrics["total_received"]),
            "outstanding_inr": format_inr_compact(coll_metrics["total_outstanding"]),
            "collection_efficiency_pct": round(coll_metrics["efficiency"] * 100, 1),
        },
        "prediction_kpis": {
            "high_risk_students": pred_metrics["high_count"],
            "medium_risk_students": pred_metrics["med_count"],
            "high_risk_flag_rate_pct": round(pred_metrics["high_flag_rate"] * 100, 1),
        },
        "top_dropout_reasons": top_drivers,
        "highest_dropout_campuses_min15": worst_campuses,
        "highest_vulnerability_campuses": vuln_campuses,
        "high_risk_drivers": risk_drivers,
    }


def generate_deterministic_strategy(
    exec_metrics: Dict, coll_metrics: Dict, pred_metrics: Dict
) -> str:
    """Generate a live, data-bound executive briefing matching the Sheet's AI tab."""
    ret_pct = exec_metrics["retention_rate"] * 100
    active = exec_metrics["active_count"]
    dropouts = exec_metrics["dropout_count"]
    high_cnt = pred_metrics["high_count"]
    med_cnt = pred_metrics["med_count"]
    at_risk_total = high_cnt + med_cnt
    flag_rate = pred_metrics["high_flag_rate"] * 100

    # Top dropout reason & N/A gap
    dd = exec_metrics["dropout_drivers"]
    na_row = dd[dd["Reason Category"] == "N/A"]
    na_vol = int(na_row["Volume"].iloc[0]) if not na_row.empty else 0
    non_na = dd[dd["Reason Category"] != "N/A"].head(3)
    non_na_str = (
        ", ".join(
            f"**{r['Reason Category']}** ({int(r['Volume']):,})"
            for _, r in non_na.iterrows()
        )
        if not non_na.empty
        else "no categorized reasons in this slice"
    )

    # Worst campus (with >= 15 enrolled for statistical relevance)
    cp = exec_metrics["campus_perf"]
    sig_cp = cp[cp["Enrolled"] >= 15]
    worst_campus_line = ""
    if not sig_cp.empty:
        top_c = sig_cp.iloc[0]
        worst_campus_line = (
            f"Campus performance varies sharply—**{top_c['Campus Name']}** exhibits a "
            f"critical dropout rate of **{top_c['Dropout %']:.1f}%** "
            f"({int(top_c['Dropouts']):,} of {int(top_c['Enrolled']):,} enrolled)."
        )

    # Top vulnerable campuses
    cv = pred_metrics["campus_vuln"]
    top_v = cv[cv["High Risk"] > 0].head(3)
    if not top_v.empty:
        vuln_str = ", ".join(
            f"**{r['Campus Name']}** ({r['Risk %']:.1f}% high-risk, {int(r['High Risk'])} students)"
            for _, r in top_v.iterrows()
        )
    else:
        vuln_str = "no campuses currently flagging High-Risk students in this filter"

    # Fee defaulting count among high risk
    drivers = pred_metrics["drivers_df"]
    fee_row = drivers[drivers["Risk Driver"].str.contains("Fee Defaulting", na=False)]
    fee_inc = int(fee_row["High-Risk Incidences"].iloc[0]) if not fee_row.empty else 0

    return f"""### 1. Key Data Insights
- **Retention Baseline:** Current retention stands at **{ret_pct:.1f}%**, with **{dropouts:,}** dropouts against **{active:,}** active students (collection efficiency: **{coll_metrics['efficiency']*100:.1f}%**, outstanding: **{format_inr_compact(coll_metrics['total_outstanding'])}**).
- **Visibility Gap:** **{na_vol:,}** dropout records are logged as **N/A** ({(na_vol/dropouts*100) if dropouts else 0:.1f}% of all churn), limiting root-cause attribution. Mandating structured exit interviews is the single fastest data-quality win.
- **Known Churn Drivers:** Excluding N/A, the primary attrition drivers are {non_na_str}. {worst_campus_line}

### 2. Future Dropout Prediction
- **Immediate Risk Exposure:** The Risk Scoring Engine flags **{at_risk_total:,}** active students at risk—**{high_cnt:,} High Risk** ({flag_rate:.1f}% flag rate) and **{med_cnt:,} Medium Risk**.
- **Geographic Concentration:** Vulnerability is concentrated in {vuln_str}. Without rapid intervention, the institution faces an immediate exposure of **{high_cnt:,}** high-risk learners, with **{med_cnt:,}** medium-risk learners likely to escalate if engagement declines further.

### 3. Targeted Reduction Strategies
1. **Attendance Recovery Program:** Trigger automated counselor alerts when attendance dips below 60%, with mandatory 1-on-1 counseling below 50%.
2. **Proactive Financial Pathways:** With **{fee_inc:,}** high-risk students flagged for fee defaulting, deploy flexible installment plans and financial-aid counseling before payment friction triggers withdrawal.
3. **Campus-Specific Turnaround Audits:** Prioritize the highest-dropout and highest-vulnerability campuses for immediate operational, faculty-engagement, and student-support audits.
4. **Theory-Phase Mentorship:** Pair students in the vulnerable Theory phase with peer mentors and practical labs to sustain motivation before internships begin.
5. **Data Integrity Initiative:** Enforce a mandatory digital exit survey before processing any withdrawal status change to eliminate the **N/A** blind spot.
"""


def generate_gemini_strategy(
    api_key: str,
    exec_metrics: Dict,
    coll_metrics: Dict,
    pred_metrics: Dict,
    model_name: str = "gemini-2.5-flash",
) -> str:
    """Call Google Gemini API to generate a tailored executive retention strategy."""
    from google import genai

    payload = build_summary_payload(exec_metrics, coll_metrics, pred_metrics)
    prompt = f"""You are a Senior Operations & Retention Strategy Director analyzing student retention, financial collections, and dropout risk data.

Based strictly on the following live aggregated metrics JSON, write a sharp, executive-ready retention brief with three sections:
1. **Key Data Insights** (2-3 crisp bullets citing exact figures)
2. **Future Dropout Prediction** (2 bullets on risk exposure and campus concentration)
3. **Targeted Reduction Strategies** (4-5 concrete, driver-specific operational actions with measurable triggers)

Data JSON:
{json.dumps(payload, indent=2)}
"""
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(model=model_name, contents=prompt)
    return response.text or "No response returned by Gemini."
