"""
Analytics and Financial KPI Module for Expense Tracker App.

Computes aggregate statistics, category breakdowns, monthly spending trajectories,
and portfolio-level financial health indicators.
"""

from __future__ import annotations

from typing import Dict, Any
import pandas as pd


def calculate_kpis(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Calculate top-line personal finance key performance indicators (KPIs).

    Parameters
    ----------
    df : pd.DataFrame
        Transaction dataset (preferably enriched with feature_engineering).

    Returns
    -------
    Dict[str, Any]
        Dictionary containing total_expenses, total_income, net_savings,
        savings_rate_pct, total_transactions, and avg_expense_amount.
    """
    if df.empty or "amount" not in df.columns:
        return {
            "total_expenses": 0.0,
            "total_income": 0.0,
            "net_savings": 0.0,
            "savings_rate_pct": 0.0,
            "total_transactions": 0,
            "avg_expense_amount": 0.0,
        }

    # Separate debits (expenses) and credits (income)
    if "transaction_type" in df.columns:
        expenses_df = df[df["transaction_type"].astype(str).str.lower() == "debit"]
        income_df = df[df["transaction_type"].astype(str).str.lower() == "credit"]
    else:
        # Default all as expenses if no type column
        expenses_df = df
        income_df = pd.DataFrame()

    exp_amounts = pd.to_numeric(expenses_df["amount"], errors="coerce").dropna()
    inc_amounts = pd.to_numeric(income_df["amount"], errors="coerce").dropna() if not income_df.empty else pd.Series(dtype=float)

    total_expenses = float(exp_amounts.sum()) if not exp_amounts.empty else 0.0
    total_income = float(inc_amounts.sum()) if not inc_amounts.empty else 0.0
    net_savings = total_income - total_expenses
    savings_rate = (net_savings / total_income * 100.0) if total_income > 0 else 0.0

    avg_expense = float(exp_amounts.mean()) if not exp_amounts.empty else 0.0

    return {
        "total_expenses": round(total_expenses, 2),
        "total_income": round(total_income, 2),
        "net_savings": round(net_savings, 2),
        "savings_rate_pct": round(savings_rate, 2),
        "total_transactions": int(len(df)),
        "avg_expense_amount": round(avg_expense, 2),
    }


def category_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute total spend, transaction count, and relative share per expense category.

    Parameters
    ----------
    df : pd.DataFrame
        Transaction dataset.

    Returns
    -------
    pd.DataFrame
        Aggregated summary sorted by total spend descending.
    """
    if df.empty or "category" not in df.columns or "amount" not in df.columns:
        return pd.DataFrame(columns=["category", "total_amount", "count", "percentage"])

    # Filter for debits/expenses only
    if "transaction_type" in df.columns:
        expenses = df[df["transaction_type"].astype(str).str.lower() == "debit"].copy()
    else:
        expenses = df.copy()

    if expenses.empty:
        return pd.DataFrame(columns=["category", "total_amount", "count", "percentage"])

    expenses["amount"] = pd.to_numeric(expenses["amount"], errors="coerce").fillna(0.0)
    expenses["category"] = expenses["category"].fillna("Uncategorized").astype(str)

    agg = (
        expenses.groupby("category", as_index=False)
        .agg(total_amount=("amount", "sum"), count=("amount", "count"))
    )

    grand_total = agg["total_amount"].sum()
    agg["percentage"] = ((agg["total_amount"] / grand_total) * 100.0).round(2) if grand_total > 0 else 0.0
    agg["total_amount"] = agg["total_amount"].round(2)

    return agg.sort_values(by="total_amount", ascending=False).reset_index(drop=True)


def monthly_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate income, expenditure, and net cashflow across calendar months.

    Parameters
    ----------
    df : pd.DataFrame
        Transaction dataset containing 'date' or 'year_month' column.

    Returns
    -------
    pd.DataFrame
        Monthly breakdown indexed chronologically by 'year_month'.
    """
    if df.empty or "amount" not in df.columns or ("year_month" not in df.columns and "date" not in df.columns):
        return pd.DataFrame(columns=["year_month", "expenses", "income", "net_savings"])

    df_copy = df.copy()
    if "year_month" not in df_copy.columns:
        df_copy["year_month"] = pd.to_datetime(df_copy["date"], errors="coerce", format="mixed").dt.strftime("%Y-%m")

    # Drop invalid or NaT year_month
    df_copy = df_copy.dropna(subset=["year_month"]).copy()
    if df_copy.empty:
        return pd.DataFrame(columns=["year_month", "expenses", "income", "net_savings"])

    df_copy["amount"] = pd.to_numeric(df_copy["amount"], errors="coerce").fillna(0.0)

    # Pivot or group by year_month and transaction_type
    if "transaction_type" in df_copy.columns:
        grouped = df_copy.groupby(["year_month", "transaction_type"])["amount"].sum().unstack(fill_value=0.0)
        grouped.columns = [str(col).lower() for col in grouped.columns]
        if "debit" not in grouped.columns:
            grouped["debit"] = 0.0
        if "credit" not in grouped.columns:
            grouped["credit"] = 0.0
        grouped = grouped.rename(columns={"debit": "expenses", "credit": "income"})
    else:
        grouped = df_copy.groupby("year_month")["amount"].sum().to_frame(name="expenses")
        grouped["income"] = 0.0

    grouped["net_savings"] = (grouped["income"] - grouped["expenses"]).round(2)
    grouped["expenses"] = grouped["expenses"].round(2)
    grouped["income"] = grouped["income"].round(2)

    return grouped.reset_index().sort_values("year_month").reset_index(drop=True)


def payment_mode_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize transaction distribution across payment methods.

    Parameters
    ----------
    df : pd.DataFrame
        Transaction dataset with 'payment_mode' column.

    Returns
    -------
    pd.DataFrame
        Payment mode distribution summary.
    """
    if df.empty or "payment_mode" not in df.columns or "amount" not in df.columns:
        return pd.DataFrame(columns=["payment_mode", "total_amount", "count"])

    df_copy = df.copy()
    df_copy["amount"] = pd.to_numeric(df_copy["amount"], errors="coerce").fillna(0.0)
    df_copy["payment_mode"] = df_copy["payment_mode"].fillna("Unspecified").astype(str)

    agg = (
        df_copy.groupby("payment_mode", as_index=False)
        .agg(total_amount=("amount", "sum"), count=("amount", "count"))
    )
    agg["total_amount"] = agg["total_amount"].round(2)
    return agg.sort_values(by="total_amount", ascending=False).reset_index(drop=True)

    agg = (
        df.groupby("payment_mode", as_index=False)
        .agg(total_amount=("amount", "sum"), count=("amount", "count"))
    )
    agg["total_amount"] = agg["total_amount"].round(2)
    return agg.sort_values(by="total_amount", ascending=False).reset_index(drop=True)


def compare_periods(
    df: pd.DataFrame,
    period_a_start: str,
    period_a_end: str,
    period_b_start: str,
    period_b_end: str,
    date_col: str = "date",
    amount_col: str = "amount",
) -> Dict[str, Any]:
    """
    Compare total spending between two calendar periods.

    Parameters
    ----------
    df : pd.DataFrame
        Transaction records.
    period_a_start : str
        Start date of Period A (inclusive, YYYY-MM-DD).
    period_a_end : str
        End date of Period A (inclusive, YYYY-MM-DD).
    period_b_start : str
        Start date of Period B (inclusive, YYYY-MM-DD).
    period_b_end : str
        End date of Period B (inclusive, YYYY-MM-DD).
    date_col : str, default='date'
        Name of date column.
    amount_col : str, default='amount'
        Name of transaction amount column.

    Returns
    -------
    Dict[str, Any]
        Dictionary with period spending totals, absolute change,
        percentage change, and trend direction.
    """
    if df.empty or date_col not in df.columns or amount_col not in df.columns:
        return {
            "period_a_spending": 0.0,
            "period_b_spending": 0.0,
            "absolute_change": 0.0,
            "percentage_change": 0.0,
            "direction": "unchanged",
            "period_a_count": 0,
            "period_b_count": 0,
            "period_a_range": f"{period_a_start} to {period_a_end}",
            "period_b_range": f"{period_b_start} to {period_b_end}",
        }

    # Focus on debit expenses
    if "transaction_type" in df.columns:
        expenses = df[df["transaction_type"].str.lower() == "debit"].copy()
    else:
        expenses = df.copy()

    dates = expenses[date_col].astype(str)

    mask_a = (dates >= str(period_a_start)) & (dates <= str(period_a_end))
    mask_b = (dates >= str(period_b_start)) & (dates <= str(period_b_end))

    spent_a = float(expenses.loc[mask_a, amount_col].sum())
    spent_b = float(expenses.loc[mask_b, amount_col].sum())
    count_a = int(mask_a.sum())
    count_b = int(mask_b.sum())

    abs_change = round(spent_b - spent_a, 2)

    # Safe percentage calculation handling zero baseline
    if spent_a > 0:
        pct_change = round((abs_change / spent_a) * 100.0, 2)
    elif spent_b > 0:
        pct_change = 100.0  # Zero baseline with positive subsequent spending
    else:
        pct_change = 0.0

    if abs_change > 0:
        direction = "increase"
    elif abs_change < 0:
        direction = "decrease"
    else:
        direction = "unchanged"

    return {
        "period_a_spending": round(spent_a, 2),
        "period_b_spending": round(spent_b, 2),
        "absolute_change": abs_change,
        "percentage_change": pct_change,
        "direction": direction,
        "period_a_count": count_a,
        "period_b_count": count_b,
        "period_a_range": f"{period_a_start} to {period_a_end}",
        "period_b_range": f"{period_b_start} to {period_b_end}",
    }


def compare_periods_by_category(
    df: pd.DataFrame,
    period_a_start: str,
    period_a_end: str,
    period_b_start: str,
    period_b_end: str,
    date_col: str = "date",
    amount_col: str = "amount",
    category_col: str = "category",
) -> pd.DataFrame:
    """
    Compare spending per category between two calendar periods.

    Parameters
    ----------
    df : pd.DataFrame
        Transaction records.
    period_a_start : str
        Start date of Period A (YYYY-MM-DD).
    period_a_end : str
        End date of Period A (YYYY-MM-DD).
    period_b_start : str
        Start date of Period B (YYYY-MM-DD).
    period_b_end : str
        End date of Period B (YYYY-MM-DD).
    date_col : str, default='date'
    amount_col : str, default='amount'
    category_col : str, default='category'

    Returns
    -------
    pd.DataFrame
        DataFrame with columns:
        ['category', 'period_a_spent', 'period_b_spent', 'absolute_change', 'percentage_change', 'direction']
    """
    cols = ["category", "period_a_spent", "period_b_spent", "absolute_change", "percentage_change", "direction"]
    if df.empty or category_col not in df.columns or date_col not in df.columns or amount_col not in df.columns:
        return pd.DataFrame(columns=cols)

    # Filter for debits
    if "transaction_type" in df.columns:
        expenses = df[df["transaction_type"].astype(str).str.lower() == "debit"].copy()
    else:
        expenses = df.copy()

    expenses[amount_col] = pd.to_numeric(expenses[amount_col], errors="coerce").fillna(0.0)
    expenses[category_col] = expenses[category_col].fillna("Uncategorized").astype(str)

    dates = expenses[date_col].astype(str)
    mask_a = (dates >= str(period_a_start)) & (dates <= str(period_a_end))
    mask_b = (dates >= str(period_b_start)) & (dates <= str(period_b_end))

    agg_a = expenses[mask_a].groupby(category_col)[amount_col].sum()
    agg_b = expenses[mask_b].groupby(category_col)[amount_col].sum()

    all_cats = sorted(set(list(agg_a.index) + list(agg_b.index)))
    records = []

    for cat in all_cats:
        spent_a = float(agg_a.get(cat, 0.0))
        spent_b = float(agg_b.get(cat, 0.0))
        abs_diff = round(spent_b - spent_a, 2)

        if spent_a > 0:
            pct_diff = round((abs_diff / spent_a) * 100.0, 2)
        elif spent_b > 0:
            pct_diff = 100.0
        else:
            pct_diff = 0.0

        if abs_diff > 0:
            direction = "increase"
        elif abs_diff < 0:
            direction = "decrease"
        else:
            direction = "unchanged"

        records.append({
            "category": cat,
            "period_a_spent": round(spent_a, 2),
            "period_b_spent": round(spent_b, 2),
            "absolute_change": abs_diff,
            "percentage_change": pct_diff,
            "direction": direction,
        })

    result_df = pd.DataFrame(records)
    if not result_df.empty:
        result_df = result_df.sort_values(by="period_b_spent", ascending=False).reset_index(drop=True)
    return result_df


def monthly_trend_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute month-over-month (MoM) expenditure trend metrics.

    Parameters
    ----------
    df : pd.DataFrame
        Transaction records.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns:
        ['year_month', 'expenses', 'income', 'net_savings',
         'mom_expense_change', 'mom_expense_growth_pct', 'direction']
    """
    base_monthly = monthly_analysis(df)
    if base_monthly.empty:
        return pd.DataFrame(columns=[
            "year_month", "expenses", "income", "net_savings",
            "mom_expense_change", "mom_expense_growth_pct", "direction"
        ])

    trend_df = base_monthly.copy()
    trend_df["mom_expense_change"] = 0.0
    trend_df["mom_expense_growth_pct"] = 0.0
    trend_df["direction"] = "baseline"

    for i in range(1, len(trend_df)):
        prev_exp = float(trend_df.iloc[i - 1]["expenses"])
        curr_exp = float(trend_df.iloc[i]["expenses"])
        change = round(curr_exp - prev_exp, 2)

        if prev_exp > 0:
            growth_pct = round((change / prev_exp) * 100.0, 2)
        elif curr_exp > 0:
            growth_pct = 100.0
        else:
            growth_pct = 0.0

        if change > 0:
            direction = "increase"
        elif change < 0:
            direction = "decrease"
        else:
            direction = "unchanged"

        trend_df.at[trend_df.index[i], "mom_expense_change"] = change
        trend_df.at[trend_df.index[i], "mom_expense_growth_pct"] = growth_pct
        trend_df.at[trend_df.index[i], "direction"] = direction

    return trend_df


def generate_spending_insights(
    df: pd.DataFrame,
    budget_targets: Dict[str, float] | None = None,
) -> List[str]:
    """
    Generate deterministic, data-supported analytical observation statements.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned transaction dataset.
    budget_targets : Dict[str, float], optional
        Configured category budget limits.

    Returns
    -------
    List[str]
        List of data-supported insight strings.
    """
    if df.empty or "amount" not in df.columns:
        return ["No transaction data available to generate insights."]

    insights: List[str] = []

    # 1. Overall Cash Flow & Savings Rate
    kpis = calculate_kpis(df)
    if kpis["total_income"] > 0:
        if kpis["net_savings"] >= 0:
            insights.append(
                f"Net cash flow is positive at +${kpis['net_savings']:,.2f} "
                f"with a savings rate of {kpis['savings_rate_pct']:.1f}%."
            )
        else:
            insights.append(
                f"Net cash flow is negative with an expenditure deficit of -${abs(kpis['net_savings']):,.2f}."
            )
    else:
        insights.append(
            f"Total recorded spending across {kpis['total_transactions']} transactions is ${kpis['total_expenses']:,.2f}."
        )

    # 2. Dominant Category Contribution
    cats = category_analysis(df)
    if not cats.empty:
        top_cat = cats.iloc[0]
        insights.append(
            f"Top expenditure category is '{top_cat['category']}' totaling ${top_cat['total_amount']:,.2f} "
            f"({top_cat['percentage']:.1f}% of total spending across {int(top_cat['count'])} transactions)."
        )

    # 3. Monthly Trajectory
    monthly = monthly_analysis(df)
    if len(monthly) >= 2:
        max_month = monthly.loc[monthly["expenses"].idxmax()]
        min_month = monthly.loc[monthly["expenses"].idxmin()]
        insights.append(
            f"Peak spending month was {max_month['year_month']} (${max_month['expenses']:,.2f}), "
            f"while lowest spending month was {min_month['year_month']} (${min_month['expenses']:,.2f})."
        )

    # 4. Highest Single Expense Transaction
    if "transaction_type" in df.columns:
        expenses_only = df[df["transaction_type"].astype(str).str.lower() == "debit"].copy()
    else:
        expenses_only = df.copy()

    if not expenses_only.empty:
        numeric_amounts = pd.to_numeric(expenses_only["amount"], errors="coerce").dropna()
        if not numeric_amounts.empty:
            max_idx = numeric_amounts.idxmax()
            top_txn = expenses_only.loc[max_idx]
            desc = top_txn.get("description", "Unknown")
            cat = top_txn.get("category", "General")
            date = top_txn.get("date", "N/A")
            amt = float(numeric_amounts.loc[max_idx])
            insights.append(
                f"Highest single expense: ${amt:,.2f} at '{desc}' ({cat}) on {date}."
            )

    return insights

