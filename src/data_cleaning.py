"""
Data Cleaning and Quality Assurance Module for Expense Tracker App.

Performs schema validation, text sanitation, type coercion,
and data quality auditing on raw transaction inputs.
"""

from __future__ import annotations

from typing import Tuple, List, Dict, Any
import pandas as pd

REQUIRED_COLUMNS: List[str] = [
    "transaction_id",
    "date",
    "description",
    "amount",
    "category",
]

OPTIONAL_COLUMNS: List[str] = [
    "payment_mode",
    "transaction_type",
]


def validate_schema(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """
    Validate that the input DataFrame contains all required transaction columns.

    Parameters
    ----------
    df : pd.DataFrame
        Input transaction dataset.

    Returns
    -------
    Tuple[bool, List[str]]
        (is_valid, list of missing required column names)
    """
    if not isinstance(df, pd.DataFrame):
        return False, ["Input is not a valid pandas DataFrame"]

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    return (len(missing) == 0), missing


def clean_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean, standardize, and validate raw transaction records.

    Operations performed:
    - Verifies schema against REQUIRED_COLUMNS.
    - Strips leading/trailing whitespace from string fields.
    - Parses and normalizes dates to YYYY-MM-DD.
    - Coerces 'amount' to positive numeric values and rounds to 2 decimals.
    - Fills default values for missing optional fields.
    - Removes duplicate transaction records.

    Parameters
    ----------
    df : pd.DataFrame
        Raw transactions DataFrame.

    Returns
    -------
    pd.DataFrame
        Cleaned and normalized DataFrame.

    Raises
    ------
    ValueError
        If required schema columns are absent.
    """
    is_valid, missing = validate_schema(df)
    if not is_valid:
        raise ValueError(f"Transaction DataFrame is missing required columns: {missing}")

    cleaned = df.copy()

    # 1. Deduplicate by transaction_id if present, else by key tuple
    if "transaction_id" in cleaned.columns and cleaned["transaction_id"].is_unique is False:
        cleaned = cleaned.drop_duplicates(subset=["transaction_id"], keep="first")
    else:
        cleaned = cleaned.drop_duplicates(subset=["date", "description", "amount"], keep="first")

    # 2. String sanitation
    for str_col in ["description", "category", "payment_mode", "transaction_type"]:
        if str_col in cleaned.columns:
            cleaned[str_col] = cleaned[str_col].astype(str).str.strip()

    # 3. Standardize Date (use format="mixed" to support various common date formats)
    cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce", format="mixed")
    cleaned = cleaned.dropna(subset=["date"]).copy()
    cleaned["date"] = cleaned["date"].dt.strftime("%Y-%m-%d")

    # 4. Standardize Numeric Amount (must be numeric and strictly positive)
    cleaned["amount"] = pd.to_numeric(cleaned["amount"], errors="coerce")
    cleaned = cleaned.dropna(subset=["amount"]).copy()
    cleaned["amount"] = cleaned["amount"].abs().round(2)
    cleaned = cleaned[cleaned["amount"] > 0].copy()

    # 5. Optional column defaults
    if "payment_mode" not in cleaned.columns:
        cleaned["payment_mode"] = "Unspecified"
    else:
        cleaned["payment_mode"] = cleaned["payment_mode"].replace({"nan": "Unspecified", "": "Unspecified"})

    if "transaction_type" not in cleaned.columns:
        cleaned["transaction_type"] = "Debit"
    else:
        # Standardize capitalization
        cleaned["transaction_type"] = cleaned["transaction_type"].str.capitalize()
        cleaned["transaction_type"] = cleaned["transaction_type"].apply(
            lambda t: t if t in ["Debit", "Credit"] else "Debit"
        )

    return cleaned.reset_index(drop=True)


def check_data_quality(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Audit data quality metrics for a transaction DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Transaction DataFrame to audit.

    Returns
    -------
    Dict[str, Any]
        Dictionary of data health indicators (row count, missing counts, duplicate counts).
    """
    if df.empty:
        return {
            "total_records": 0,
            "missing_values": {},
            "duplicate_ids": 0,
            "is_empty": True,
        }

    missing_counts = df.isnull().sum().to_dict()
    dup_ids = int(df["transaction_id"].duplicated().sum()) if "transaction_id" in df.columns else 0

    return {
        "total_records": len(df),
        "missing_values": missing_counts,
        "duplicate_ids": dup_ids,
        "is_empty": False,
        "date_min": str(df["date"].min()) if "date" in df.columns else None,
        "date_max": str(df["date"].max()) if "date" in df.columns else None,
    }
