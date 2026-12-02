"""Data ingestion, validation, and preprocessing for the Student Retention App."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "admission_no",
    "campus",
    "current_status",
    "course_phase",
    "Attendance % for first 90 days after batch launch",
    "Overall attendance %",
    "Total fees scheduled till date",
    "Total fees received till date",
]

DATE_COLUMNS = [
    "admission_date",
    "Batch launch date",
    "dropout_date",
    "theory_end_date",
    "batch_end_date",
]

NUMERIC_COLUMNS = [
    "program duration in years",
    "Attendance % for first 90 days after batch launch",
    "Overall attendance %",
    "Total fees scheduled till date",
    "Total fees received till date",
]

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "raw_data.csv"


def _clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names, data types, and derived helper fields."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Uploaded dataset is missing required columns: {', '.join(missing)}"
        )

    for col in DATE_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["Attendance % for first 90 days after batch launch"] = df[
        "Attendance % for first 90 days after batch launch"
    ].fillna(0.0)
    df["Overall attendance %"] = df["Overall attendance %"].fillna(0.0)
    df["Total fees scheduled till date"] = df["Total fees scheduled till date"].fillna(0.0)
    df["Total fees received till date"] = df["Total fees received till date"].fillna(0.0)

    for str_col in [
        "campus",
        "current_status",
        "course_phase",
        "affiliation",
        "Degree name",
        "batch",
        "Fee Schedule frequency",
    ]:
        if str_col in df.columns:
            df[str_col] = df[str_col].fillna("Unspecified").astype(str).str.strip()

    if "reason_category" in df.columns:
        df["reason_category_clean"] = (
            df["reason_category"].fillna("N/A").astype(str).str.strip().replace("", "N/A")
        )
    else:
        df["reason_category_clean"] = "N/A"

    df["admission_no"] = df["admission_no"].astype(str).str.strip()

    # Financial helper columns
    df["fees_outstanding"] = (
        df["Total fees scheduled till date"] - df["Total fees received till date"]
    )
    df["fee_paid_ratio"] = np.where(
        df["Total fees scheduled till date"] > 0,
        df["Total fees received till date"] / df["Total fees scheduled till date"],
        1.0,
    )
    df["attendance_drop_pp"] = (
        df["Attendance % for first 90 days after batch launch"]
        - df["Overall attendance %"]
    )

    return df


def load_bundled_data() -> pd.DataFrame:
    """Load the bundled Raw Data CSV exported from the assignment spreadsheet."""
    if not DEFAULT_DATA_PATH.exists():
        raise FileNotFoundError(f"Default dataset not found at {DEFAULT_DATA_PATH}")
    df = pd.read_csv(DEFAULT_DATA_PATH)
    return _clean_dataframe(df)


def load_uploaded_file(uploaded_file) -> pd.DataFrame:
    """Load a user-uploaded CSV or Excel (.xlsx/.xls) file."""
    filename = uploaded_file.name.lower()
    raw_bytes = uploaded_file.getvalue()

    if filename.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(raw_bytes))
    elif filename.endswith((".xlsx", ".xls")):
        xls = pd.ExcelFile(io.BytesIO(raw_bytes))
        sheet_name = "Raw Data" if "Raw Data" in xls.sheet_names else xls.sheet_names[0]
        df = pd.read_excel(xls, sheet_name=sheet_name)
    else:
        raise ValueError("Unsupported file format. Please upload a .csv or .xlsx file.")

    return _clean_dataframe(df)


def extract_gsheet_csv_url(sheet_url: str, gid: str | None = None) -> Tuple[str, str]:
    """Convert a Google Sheets share link into a direct CSV export URL."""
    match = re.search(r"/spreadsheets/d/([a-zA-Z0-9-_]+)", sheet_url)
    if not match:
        raise ValueError(
            "Invalid Google Sheets URL. Expected format: https://docs.google.com/spreadsheets/d/<ID>/..."
        )
    sheet_id = match.group(1)
    if gid is None:
        gid_match = re.search(r"gid=(\d+)", sheet_url)
        gid = gid_match.group(1) if gid_match else "0"
    export_url = (
        f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv&gid={gid}"
    )
    return sheet_id, export_url


def load_public_gsheet(sheet_url: str) -> pd.DataFrame:
    """Fetch a publicly shared ('Anyone with link') Google Sheet directly as CSV."""
    _, export_url = extract_gsheet_csv_url(sheet_url)
    df = pd.read_csv(export_url)
    return _clean_dataframe(df)


def format_inr(value: float, decimals: int = 0) -> str:
    """Format a number in standard Indian Rupee grouping (e.g., ₹1,02,08,62,486)."""
    if pd.isna(value):
        return "₹0"
    sign = "-" if value < 0 else ""
    abs_val = abs(float(value))
    int_part = int(abs_val)
    frac_part = f"{abs_val - int_part:.{decimals}f}"[1:] if decimals > 0 else ""

    s = str(int_part)
    if len(s) <= 3:
        grouped = s
    else:
        last3 = s[-3:]
        rest = s[:-3]
        parts = []
        while len(rest) > 2:
            parts.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            parts.append(rest)
        grouped = ",".join(reversed(parts)) + "," + last3

    return f"{sign}₹{grouped}{frac_part}"


def format_inr_compact(value: float) -> str:
    """Format large INR values compactly in Crores (Cr) or Lakhs (L)."""
    if pd.isna(value):
        return "₹0"
    sign = "-" if value < 0 else ""
    abs_val = abs(float(value))
    if abs_val >= 1e7:
        return f"{sign}₹{abs_val / 1e7:.2f} Cr"
    if abs_val >= 1e5:
        return f"{sign}₹{abs_val / 1e5:.2f} L"
    return format_inr(value, decimals=0)
