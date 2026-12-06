"""
Anomaly Detection Module for Expense Tracker App.

Identifies atypical or suspicious expenditure transactions using robust statistical methods
(Interquartile Range - IQR) with planned extension hooks for unsupervised machine learning models.
"""

from __future__ import annotations

from typing import Dict, Any
import numpy as np
import pandas as pd


def detect_anomalies_iqr(
    df: pd.DataFrame,
    amount_col: str = "amount",
    multiplier: float = 1.5,
    by_category: bool = True,
) -> pd.DataFrame:
    """
    Flag statistically outlying transactions using the Interquartile Range (IQR) method.

    A transaction is flagged as an anomaly if its amount exceeds:
        Threshold = Q3 + (multiplier * IQR)

    Parameters
    ----------
    df : pd.DataFrame
        Transaction records.
    amount_col : str, default='amount'
        Column name representing transaction financial values.
    multiplier : float, default=1.5
        IQR multiplier defining outlier fence (1.5 for mild outliers, 3.0 for extreme).
    by_category : bool, default=True
        If True, computes threshold per category; otherwise globally.

    Returns
    -------
    pd.DataFrame
        Copy of input DataFrame augmented with 'is_anomaly' (bool) and 'anomaly_reason' (str).
    """
    if df.empty or amount_col not in df.columns:
        result = df.copy()
        result["is_anomaly"] = False
        result["anomaly_reason"] = "None"
        return result

    result = df.copy()
    result["is_anomaly"] = False
    result["anomaly_reason"] = "Normal"

    # Coerce amounts to numeric to safely handle strings, NaNs, or infs
    numeric_amounts = pd.to_numeric(result[amount_col], errors="coerce")

    # Only inspect debit expenses for high anomalies
    if "transaction_type" in result.columns:
        eval_mask = result["transaction_type"].astype(str).str.lower() == "debit"
    else:
        eval_mask = pd.Series(True, index=result.index)

    if by_category and "category" in result.columns:
        for cat in result.loc[eval_mask, "category"].dropna().unique():
            cat_mask = eval_mask & (result["category"] == cat)
            amounts = numeric_amounts.loc[cat_mask].dropna()

            if len(amounts) >= 4:  # Minimum samples to compute meaningful quartiles
                q1 = float(amounts.quantile(0.25))
                q3 = float(amounts.quantile(0.75))
                iqr = q3 - q1
                threshold = q3 + (multiplier * iqr)

                anomaly_indices = amounts[amounts > threshold].index
                result.loc[anomaly_indices, "is_anomaly"] = True
                for idx in anomaly_indices:
                    val = float(numeric_amounts.loc[idx])
                    result.loc[idx, "anomaly_reason"] = f"Amount ${val:.2f} exceeds {cat} upper fence (${threshold:.2f})"
    else:
        amounts = numeric_amounts.loc[eval_mask].dropna()
        if len(amounts) >= 4:
            q1 = float(amounts.quantile(0.25))
            q3 = float(amounts.quantile(0.75))
            iqr = q3 - q1
            threshold = q3 + (multiplier * iqr)

            anomaly_indices = amounts[amounts > threshold].index
            result.loc[anomaly_indices, "is_anomaly"] = True
            for idx in anomaly_indices:
                val = float(numeric_amounts.loc[idx])
                result.loc[idx, "anomaly_reason"] = f"Amount ${val:.2f} exceeds global spending upper fence (${threshold:.2f})"

    return result


def summarize_anomalies(anomaly_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Produce structured summary metrics for flagged statistical anomalies.

    Parameters
    ----------
    anomaly_df : pd.DataFrame
        DataFrame returned by detect_anomalies_iqr().

    Returns
    -------
    Dict[str, Any]
        Dictionary of anomaly counts, rates, affected categories, and total amount.
    """
    if anomaly_df.empty or "is_anomaly" not in anomaly_df.columns:
        return {
            "total_transactions": 0,
            "anomaly_count": 0,
            "anomaly_rate_pct": 0.0,
            "anomalous_total_amount": 0.0,
            "categories_affected": {},
        }

    total_count = len(anomaly_df)
    anomalies = anomaly_df[anomaly_df["is_anomaly"] == True]
    anomaly_count = len(anomalies)
    rate = round((anomaly_count / total_count * 100.0), 2) if total_count > 0 else 0.0
    total_amt = round(float(anomalies["amount"].sum()), 2) if not anomalies.empty and "amount" in anomalies.columns else 0.0

    cats_affected = {}
    if not anomalies.empty and "category" in anomalies.columns:
        cats_affected = anomalies["category"].value_counts().to_dict()

    return {
        "total_transactions": total_count,
        "anomaly_count": anomaly_count,
        "anomaly_rate_pct": rate,
        "anomalous_total_amount": total_amt,
        "categories_affected": cats_affected,
    }


# =====================================================================
# TECHNICAL EVALUATION: ISOLATION FOREST VS. IQR ANOMALY DETECTION
# =====================================================================
# Method Comparison:
# 1. IQR Method (Active):
#    - Formula: Threshold = Q3 + (multiplier * IQR), evaluated per category.
#    - Deterministic, zero external dependencies, fast (<1ms), highly explainable.
#    - Accurately respects category context (e.g. $120 grocery is normal, $120 coffee is anomalous).
#    - Limitations: Univariate (evaluates amount only), requires >=4 samples per category.
#
# 2. Isolation Forest (Deferred Recommendation):
#    - scikit-learn is not currently installed in the workspace environment.
#    - For synthetic data without labeled ground truth, setting the 'contamination' parameter
#      is arbitrary (e.g., forcing exactly 5% of records to be marked outlier).
#    - Without labeled validation data, model precision/recall cannot be evaluated objectively.
#    - Recommendation: Feature vectors are prepared via `src.feature_engineering.prepare_ml_features()`.
#      Isolation Forest should be introduced in a dedicated ML modeling phase with real or labeled
#      benchmark transaction datasets.
# =====================================================================

