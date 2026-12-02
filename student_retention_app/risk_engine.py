"""Dynamic 100-point Student Dropout Risk Scoring Engine & KPI Aggregators.

Replicates the exact Google Sheets macro logic with configurable weights and
thresholds for interactive What-If scenario modeling.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RiskConfig:
    """Configurable weights and thresholds for the Risk Scoring Engine."""

    attendance_weight: int = 40
    fee_default_weight: int = 30
    theory_phase_weight: int = 20
    engagement_drop_weight: int = 10

    attendance_threshold: float = 50.0
    fee_paid_ratio_threshold: float = 0.60
    engagement_drop_threshold: float = 5.0

    high_risk_cutoff: int = 70
    medium_risk_cutoff: int = 40


def _build_intervention(row: pd.Series) -> str:
    """Map triggered risk drivers to a concrete, actionable counseling playbook."""
    actions = []
    if row["flag_low_attendance"]:
        actions.append("Mandatory 1-on-1 attendance counseling")
    if row["flag_fee_default"]:
        actions.append("Finance outreach & flexible payment plan")
    if row["flag_dropping_engagement"]:
        actions.append("Academic mentor check-in (re-engagement)")
    if row["flag_theory_phase"] and not actions:
        actions.append("Peer mentorship & theory-phase study support")
    elif row["flag_theory_phase"]:
        actions.append("Theory-phase academic tutoring")

    return " + ".join(actions) if actions else "Standard periodic monitoring"


def _build_driver_summary(row: pd.Series) -> str:
    """Return a readable comma-separated list of active red-flag drivers."""
    drivers = []
    if row["flag_low_attendance"]:
        drivers.append("Low Attendance (<50%)")
    if row["flag_fee_default"]:
        drivers.append("Fee Defaulting")
    if row["flag_theory_phase"]:
        drivers.append("Vulnerable Phase (Theory)")
    if row["flag_dropping_engagement"]:
        drivers.append("Dropping Engagement")
    return ", ".join(drivers) if drivers else "None"


def score_active_students(
    df: pd.DataFrame, config: RiskConfig | None = None
) -> pd.DataFrame:
    """Apply the Risk Scoring Engine to all currently active ('Admitted') students."""
    cfg = config or RiskConfig()
    active = df[df["current_status"] == "Admitted"].copy()

    if active.empty:
        for col in [
            "flag_low_attendance",
            "flag_fee_default",
            "flag_theory_phase",
            "flag_dropping_engagement",
            "risk_score",
            "risk_tier",
            "triggered_drivers",
            "recommended_intervention",
        ]:
            active[col] = pd.Series(dtype="object")
        return active

    att_all = active["Overall attendance %"]
    att_90 = active["Attendance % for first 90 days after batch launch"]
    sched = active["Total fees scheduled till date"]
    rec = active["Total fees received till date"]

    flag_att = att_all < cfg.attendance_threshold
    flag_fee = (sched > 0) & ((rec / sched.replace(0, np.nan)) < cfg.fee_paid_ratio_threshold)
    flag_theory = active["course_phase"].str.lower() == "theory"
    flag_drop = (att_90 - att_all) > cfg.engagement_drop_threshold

    active["flag_low_attendance"] = flag_att
    active["flag_fee_default"] = flag_fee
    active["flag_theory_phase"] = flag_theory
    active["flag_dropping_engagement"] = flag_drop

    active["risk_score"] = (
        flag_att.astype(int) * cfg.attendance_weight
        + flag_fee.astype(int) * cfg.fee_default_weight
        + flag_theory.astype(int) * cfg.theory_phase_weight
        + flag_drop.astype(int) * cfg.engagement_drop_weight
    )

    active["risk_tier"] = np.where(
        active["risk_score"] >= cfg.high_risk_cutoff,
        "High",
        np.where(active["risk_score"] >= cfg.medium_risk_cutoff, "Medium", "Low"),
    )

    active["triggered_drivers"] = active.apply(_build_driver_summary, axis=1)
    active["recommended_intervention"] = active.apply(_build_intervention, axis=1)

    return active.sort_values(
        by=["risk_score", "Overall attendance %", "fees_outstanding"],
        ascending=[False, True, False],
    )


def compute_executive_metrics(df: pd.DataFrame, scored_active: pd.DataFrame) -> Dict:
    """Compute Executive Overview KPIs, dropout drivers, campus ledger, and risk tiers."""
    total_enrolled = len(df)
    active_count = int((df["current_status"] == "Admitted").sum())
    dropout_count = int((df["current_status"] == "Dropout").sum())
    retention_rate = (active_count / total_enrolled) if total_enrolled > 0 else 0.0

    # Top dropout drivers (Dropouts only)
    dropouts = df[df["current_status"] == "Dropout"]
    dropout_drivers = (
        dropouts.groupby("reason_category_clean", dropna=False)
        .size()
        .reset_index(name="Volume")
        .rename(columns={"reason_category_clean": "Reason Category"})
        .sort_values("Volume", ascending=False)
        .reset_index(drop=True)
    )
    if dropout_count > 0:
        dropout_drivers["Share %"] = (dropout_drivers["Volume"] / dropout_count) * 100
    else:
        dropout_drivers["Share %"] = 0.0

    # Campus performance
    campus_perf = (
        df.groupby("campus")
        .agg(
            Enrolled=("admission_no", "count"),
            Dropouts=("current_status", lambda s: int((s == "Dropout").sum())),
        )
        .reset_index()
        .rename(columns={"campus": "Campus Name"})
    )
    campus_perf["Active"] = campus_perf["Enrolled"] - campus_perf["Dropouts"]
    campus_perf["Dropout %"] = np.where(
        campus_perf["Enrolled"] > 0,
        (campus_perf["Dropouts"] / campus_perf["Enrolled"]) * 100,
        0.0,
    )
    campus_perf = campus_perf.sort_values(
        by=["Dropout %", "Dropouts"], ascending=[False, False]
    ).reset_index(drop=True)

    # Risk tier counts
    tier_counts = (
        scored_active["risk_tier"]
        .value_counts()
        .reindex(["High", "Medium", "Low"], fill_value=0)
    )
    risk_tiers = pd.DataFrame(
        {
            "Risk Tier": ["High Risk (>=70)", "Medium Risk (40-69)", "Low Risk (<40)"],
            "Tier Key": ["High", "Medium", "Low"],
            "Student Count": [
                int(tier_counts["High"]),
                int(tier_counts["Medium"]),
                int(tier_counts["Low"]),
            ],
        }
    )

    return {
        "total_enrolled": total_enrolled,
        "active_count": active_count,
        "dropout_count": dropout_count,
        "retention_rate": retention_rate,
        "dropout_drivers": dropout_drivers,
        "campus_perf": campus_perf,
        "risk_tiers": risk_tiers,
    }


def compute_collections_metrics(df: pd.DataFrame) -> Dict:
    """Compute Financial Collections KPIs and Campus Outstanding Fees Ledger."""
    total_scheduled = float(df["Total fees scheduled till date"].sum())
    total_received = float(df["Total fees received till date"].sum())
    total_outstanding = total_scheduled - total_received
    efficiency = (total_received / total_scheduled) if total_scheduled > 0 else 0.0

    campus_ledger = (
        df.groupby("campus")
        .agg(
            Scheduled=("Total fees scheduled till date", "sum"),
            Received=("Total fees received till date", "sum"),
            Students=("admission_no", "count"),
        )
        .reset_index()
        .rename(columns={"campus": "Campus Name"})
    )
    campus_ledger["Outstanding"] = campus_ledger["Scheduled"] - campus_ledger["Received"]
    campus_ledger["Efficiency %"] = np.where(
        campus_ledger["Scheduled"] > 0,
        (campus_ledger["Received"] / campus_ledger["Scheduled"]) * 100,
        0.0,
    )
    campus_ledger = campus_ledger.sort_values(
        by="Efficiency %", ascending=False
    ).reset_index(drop=True)

    return {
        "total_scheduled": total_scheduled,
        "total_received": total_received,
        "total_outstanding": total_outstanding,
        "efficiency": efficiency,
        "campus_ledger": campus_ledger,
    }


def compute_prediction_metrics(
    scored_active: pd.DataFrame, config: RiskConfig | None = None
) -> Dict:
    """Compute Dropout Prediction KPIs, high-risk driver incidences, and campus vulnerability."""
    cfg = config or RiskConfig()
    active_count = len(scored_active)
    high_df = scored_active[scored_active["risk_tier"] == "High"]
    med_df = scored_active[scored_active["risk_tier"] == "Medium"]

    high_count = len(high_df)
    med_count = len(med_df)
    high_flag_rate = (high_count / active_count) if active_count > 0 else 0.0

    # Primary Risk Drivers among High-Risk students (matches sheet's Dropout Prediction Dashboard)
    driver_rows = [
        (
            f"Low Attendance (<{cfg.attendance_threshold:.0f}%)",
            int(high_df["flag_low_attendance"].sum()) if high_count else 0,
            int(scored_active["flag_low_attendance"].sum()) if active_count else 0,
        ),
        (
            f"Fee Defaulting (<{cfg.fee_paid_ratio_threshold*100:.0f}% Paid)",
            int(high_df["flag_fee_default"].sum()) if high_count else 0,
            int(scored_active["flag_fee_default"].sum()) if active_count else 0,
        ),
        (
            "Vulnerable Phase (Theory)",
            int(high_df["flag_theory_phase"].sum()) if high_count else 0,
            int(scored_active["flag_theory_phase"].sum()) if active_count else 0,
        ),
        (
            f"Dropping Engagement (>{cfg.engagement_drop_threshold:.0f}pp Drop)",
            int(high_df["flag_dropping_engagement"].sum()) if high_count else 0,
            int(scored_active["flag_dropping_engagement"].sum()) if active_count else 0,
        ),
    ]
    drivers_df = pd.DataFrame(
        driver_rows,
        columns=["Risk Driver", "High-Risk Incidences", "All Active Incidences"],
    )

    # Vulnerability by Campus
    if active_count > 0:
        campus_vuln = (
            scored_active.groupby("campus")
            .agg(
                Active=("admission_no", "count"),
                High_Risk=("risk_tier", lambda s: int((s == "High").sum())),
                Medium_Risk=("risk_tier", lambda s: int((s == "Medium").sum())),
                Avg_Risk_Score=("risk_score", "mean"),
            )
            .reset_index()
            .rename(
                columns={
                    "campus": "Campus Name",
                    "High_Risk": "High Risk",
                    "Medium_Risk": "Medium Risk",
                    "Avg_Risk_Score": "Avg Score",
                }
            )
        )
        campus_vuln["Risk %"] = (campus_vuln["High Risk"] / campus_vuln["Active"]) * 100
        campus_vuln = campus_vuln.sort_values(
            by=["Risk %", "High Risk"], ascending=[False, False]
        ).reset_index(drop=True)
    else:
        campus_vuln = pd.DataFrame(
            columns=["Campus Name", "Active", "High Risk", "Medium Risk", "Avg Score", "Risk %"]
        )

    return {
        "active_count": active_count,
        "high_count": high_count,
        "med_count": med_count,
        "high_flag_rate": high_flag_rate,
        "drivers_df": drivers_df,
        "campus_vuln": campus_vuln,
    }
