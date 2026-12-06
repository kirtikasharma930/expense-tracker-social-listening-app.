"""
Feature Engineering Module for Expense Tracker App.

Generates temporal attributes, expenditure tier bins, and analytical dimensions
from cleaned transaction records.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_date_features(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """
    Extract calendar and temporal features from the transaction date.

    Generated features:
    - year: int
    - month: int (1-12)
    - month_name: str (e.g. 'January')
    - day: int (1-31)
    - day_of_week: str (e.g. 'Monday')
    - is_weekend: bool (True for Saturday/Sunday)
    - quarter: int (1-4)
    - year_month: str (YYYY-MM) for time-series grouping

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned transaction DataFrame.
    date_col : str, default='date'
        Name of the date column.

    Returns
    -------
    pd.DataFrame
        DataFrame with added temporal columns.
    """
    if df.empty:
        enriched = df.copy()
        for col in ["year", "month", "month_name", "day", "day_of_week", "is_weekend", "quarter", "year_month"]:
            if col not in enriched.columns:
                enriched[col] = pd.Series(dtype="object")
        return enriched

    if date_col not in df.columns:
        raise KeyError(f"Date column '{date_col}' not found in DataFrame.")

    enriched = df.copy()
    dates = pd.to_datetime(enriched[date_col], errors="coerce", format="mixed")

    enriched["year"] = dates.dt.year
    enriched["month"] = dates.dt.month
    enriched["month_name"] = dates.dt.month_name()
    enriched["day"] = dates.dt.day
    enriched["day_of_week"] = dates.dt.day_name()
    enriched["is_weekend"] = dates.dt.dayofweek >= 5
    enriched["quarter"] = dates.dt.quarter
    enriched["year_month"] = dates.dt.strftime("%Y-%m")

    return enriched


def add_spending_tier(df: pd.DataFrame, amount_col: str = "amount") -> pd.DataFrame:
    """
    Classify transactions into spending magnitude tiers.

    Tiers:
    - Low: [0, 25)
    - Moderate: [25, 100)
    - Substantial: [100, 300)
    - High: [300, inf)

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned transaction DataFrame.
    amount_col : str, default='amount'
        Name of transaction amount column.

    Returns
    -------
    pd.DataFrame
        DataFrame with an added 'spending_tier' column.
    """
    if df.empty:
        enriched = df.copy()
        if "spending_tier" not in enriched.columns:
            enriched["spending_tier"] = pd.Series(dtype="category")
        return enriched

    if amount_col not in df.columns:
        raise KeyError(f"Amount column '{amount_col}' not found in DataFrame.")

    enriched = df.copy()
    bins = [-float("inf"), 25.0, 100.0, 300.0, float("inf")]
    labels = ["Low (<$25)", "Moderate ($25-$100)", "Substantial ($100-$300)", "High (>$300)"]

    enriched["spending_tier"] = pd.cut(
        pd.to_numeric(enriched[amount_col], errors="coerce"),
        bins=bins,
        labels=labels,
        right=False,
    )
    return enriched


def enrich_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Orchestrate full feature engineering pipeline.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned transaction DataFrame.

    Returns
    -------
    pd.DataFrame
        Fully enriched DataFrame ready for analytical consumption.
    """
    if df.empty:
        return df.copy()
    enriched = add_date_features(df)
    enriched = add_spending_tier(enriched)
    return enriched


def prepare_ml_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transform transaction records into a structured, numerical feature matrix
    suitable for machine learning algorithms.

    Transformations:
    - Log-transformed amount: log1p(amount) to stabilize variance.
    - Normalized amount: scales amount relative to maximum observed magnitude,
      handling zero or constant values safely.
    - Cyclical temporal encodings: sine and cosine of month and day of week.
    - Binary indicator for weekend.
    - One-hot binary indicator columns for category and payment_mode.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned transaction DataFrame.

    Returns
    -------
    pd.DataFrame
        Purely numerical feature matrix.
    """
    if df.empty or "amount" not in df.columns or "date" not in df.columns:
        return pd.DataFrame()

    features = pd.DataFrame(index=df.index)

    # 1. Log-transformed amount (replace inf with nan then fill with 0.0)
    amounts = pd.to_numeric(df["amount"], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    amounts_abs = amounts.abs()
    features["amount_log"] = np.log1p(amounts_abs)

    # 2. Normalized amount (handle constant amounts, zero amounts, or empty gracefully)
    amt_max = float(amounts_abs.max()) if not amounts_abs.empty else 0.0
    features["amount_norm"] = (amounts_abs / amt_max).round(4) if amt_max > 0 else 0.0

    # 3. Cyclical Temporal Encodings
    dates = pd.to_datetime(df["date"], errors="coerce", format="mixed")
    month = dates.dt.month.fillna(1).astype(int)
    dayofweek = dates.dt.dayofweek.fillna(0).astype(int)

    features["month_sin"] = np.sin(2 * np.pi * month / 12).round(4)
    features["month_cos"] = np.cos(2 * np.pi * month / 12).round(4)
    features["dow_sin"] = np.sin(2 * np.pi * dayofweek / 7).round(4)
    features["dow_cos"] = np.cos(2 * np.pi * dayofweek / 7).round(4)
    features["is_weekend"] = (dayofweek >= 5).astype(float)

    # 4. One-hot encode category if present (fill missing/unseen cleanly)
    if "category" in df.columns:
        cat_clean = df["category"].fillna("Unspecified").astype(str)
        cat_dummies = pd.get_dummies(cat_clean, prefix="cat", dtype=float)
        features = pd.concat([features, cat_dummies], axis=1)

    # 5. One-hot encode payment_mode if present
    if "payment_mode" in df.columns:
        pm_clean = df["payment_mode"].fillna("Unspecified").astype(str)
        pm_dummies = pd.get_dummies(pm_clean, prefix="pm", dtype=float)
        features = pd.concat([features, pm_dummies], axis=1)

    return features

