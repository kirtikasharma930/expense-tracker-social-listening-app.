"""
Budget Analysis and Variance Tracking Module for Expense Tracker App.

Compares actual expenditure against category budget allocations, computes variances,
and assesses financial risk status.
"""

from __future__ import annotations

from typing import Dict
import pandas as pd

# Default monthly budget benchmark for sample analysis
DEFAULT_MONTHLY_BUDGET: Dict[str, float] = {
    "Food & Dining": 600.0,
    "Shopping": 350.0,
    "Transportation": 180.0,
    "Bills & Utilities": 300.0,
    "Entertainment": 150.0,
    "Health & Wellness": 120.0,
    "Travel": 250.0,
    "Miscellaneous": 100.0,
}


def compare_budget(
    df: pd.DataFrame,
    budget_targets: Dict[str, float] | None = None,
) -> pd.DataFrame:
    """
    Compare actual expense amounts against budgeted category limits.

    Parameters
    ----------
    df : pd.DataFrame
        Transaction records (containing 'category' and 'amount') or pre-aggregated category table.
    budget_targets : Dict[str, float], optional
        Target budget limits per category. Defaults to DEFAULT_MONTHLY_BUDGET.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns:
        ['category', 'budget', 'actual_spent', 'variance', 'utilization_pct', 'status']
    """
    if budget_targets is None:
        budget_targets = DEFAULT_MONTHLY_BUDGET

    if df.empty or "amount" not in df.columns:
        records = []
        for cat, limit in budget_targets.items():
            records.append({
                "category": cat,
                "budget": round(float(limit), 2),
                "actual_spent": 0.0,
                "variance": round(float(limit), 2),
                "utilization_pct": 0.0,
                "status": "Within Budget",
            })
        return pd.DataFrame(records)

    # Calculate actual spending per category (filtering for debits if present)
    if "transaction_type" in df.columns:
        expenses_df = df[df["transaction_type"].astype(str).str.lower() == "debit"].copy()
    else:
        expenses_df = df.copy()

    if expenses_df.empty:
        records = []
        for cat, limit in budget_targets.items():
            records.append({
                "category": cat,
                "budget": round(float(limit), 2),
                "actual_spent": 0.0,
                "variance": round(float(limit), 2),
                "utilization_pct": 0.0,
                "status": "Within Budget",
            })
        return pd.DataFrame(records)

    expenses_df["amount"] = pd.to_numeric(expenses_df["amount"], errors="coerce").fillna(0.0)

    if "category" in expenses_df.columns:
        expenses_df["category"] = expenses_df["category"].fillna("Uncategorized").astype(str)
        spent_series = expenses_df.groupby("category")["amount"].sum()
    else:
        spent_series = pd.Series({"Uncategorized": float(expenses_df["amount"].sum())})

    records = []
    # Evaluate all budgeted categories as well as any unbudgeted spend categories
    all_categories = sorted(set(list(budget_targets.keys()) + list(spent_series.index)))

    for cat in all_categories:
        budget_amt = float(budget_targets.get(cat, 0.0))
        actual_amt = float(spent_series.get(cat, 0.0))
        variance = budget_amt - actual_amt
        utilization = (actual_amt / budget_amt * 100.0) if budget_amt > 0 else (100.0 if actual_amt > 0 else 0.0)

        if budget_amt > 0:
            if utilization > 100.0:
                status = "Exceeded Budget"
            elif utilization >= 85.0:
                status = "Near Budget"
            else:
                status = "Within Budget"
        else:
            status = "Unbudgeted" if actual_amt > 0 else "Within Budget"

        records.append({
            "category": cat,
            "budget": round(budget_amt, 2),
            "actual_spent": round(actual_amt, 2),
            "variance": round(variance, 2),
            "utilization_pct": round(utilization, 2),
            "status": status,
        })

    result_df = pd.DataFrame(records)
    return result_df.sort_values(by="actual_spent", ascending=False).reset_index(drop=True)


def get_budget_summary(budget_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Extract aggregated budget indicators and alert lists from budget comparison data.

    Parameters
    ----------
    budget_df : pd.DataFrame
        Output DataFrame from compare_budget().

    Returns
    -------
    Dict[str, Any]
        Dictionary of totals, utilization metrics, and categorized lists.
    """
    if budget_df.empty:
        return {
            "total_budget": 0.0,
            "total_spent": 0.0,
            "total_variance": 0.0,
            "overall_utilization_pct": 0.0,
            "exceeded_categories": [],
            "near_limit_categories": [],
            "within_budget_categories": [],
            "unbudgeted_categories": [],
            "has_overrun": False,
        }

    total_budget = float(budget_df["budget"].sum())
    total_spent = float(budget_df["actual_spent"].sum())
    total_var = round(total_budget - total_spent, 2)
    overall_util = round((total_spent / total_budget * 100.0), 2) if total_budget > 0 else 0.0

    exceeded = budget_df[budget_df["status"] == "Exceeded Budget"]["category"].tolist()
    near_limit = budget_df[budget_df["status"] == "Near Budget"]["category"].tolist()
    within = budget_df[budget_df["status"] == "Within Budget"]["category"].tolist()
    unbudgeted = budget_df[budget_df["status"] == "Unbudgeted"]["category"].tolist()

    return {
        "total_budget": round(total_budget, 2),
        "total_spent": round(total_spent, 2),
        "total_variance": total_var,
        "overall_utilization_pct": overall_util,
        "exceeded_categories": exceeded,
        "near_limit_categories": near_limit,
        "within_budget_categories": within,
        "unbudgeted_categories": unbudgeted,
        "has_overrun": len(exceeded) > 0,
    }

