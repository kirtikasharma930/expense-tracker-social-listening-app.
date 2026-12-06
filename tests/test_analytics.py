"""
Unit Tests for Analytics, Budget, Anomaly Detection, and Persistence Modules.
"""

import os
import pandas as pd
import pytest

from src.analytics import (
    calculate_kpis,
    category_analysis,
    monthly_analysis,
    compare_periods,
    compare_periods_by_category,
    monthly_trend_analysis,
    generate_spending_insights,
)
from src.budget_analysis import compare_budget, get_budget_summary
from src.anomaly_detection import detect_anomalies_iqr, summarize_anomalies
from src.feature_engineering import (
    add_date_features,
    add_spending_tier,
    enrich_features,
    prepare_ml_features,
)
from src.database import init_db, save_transactions, load_transactions, clear_transactions


@pytest.fixture
def sample_clean_df():
    """Provides a clean dataset with known values for numerical verification."""
    return pd.DataFrame([
        {
            "transaction_id": "txn_1",
            "date": "2026-09-10",
            "description": "Starbucks",
            "amount": 10.0,
            "category": "Food & Dining",
            "payment_mode": "Debit Card",
            "transaction_type": "Debit",
        },
        {
            "transaction_id": "txn_2",
            "date": "2026-09-15",
            "description": "Trader Joe's",
            "amount": 90.0,
            "category": "Food & Dining",
            "payment_mode": "Credit Card",
            "transaction_type": "Debit",
        },
        {
            "transaction_id": "txn_3",
            "date": "2026-09-20",
            "description": "Amazon Shoes",
            "amount": 100.0,
            "category": "Shopping",
            "payment_mode": "Credit Card",
            "transaction_type": "Debit",
        },
        {
            "transaction_id": "txn_4",
            "date": "2026-09-30",
            "description": "Salary Deposit",
            "amount": 2000.0,
            "category": "Income",
            "payment_mode": "Net Banking",
            "transaction_type": "Credit",
        },
        {
            "transaction_id": "txn_5",
            "date": "2026-10-05",
            "description": "ConEd Electric",
            "amount": 150.0,
            "category": "Bills & Utilities",
            "payment_mode": "Net Banking",
            "transaction_type": "Debit",
        },
    ])


def test_calculate_kpis(sample_clean_df):
    """Verify personal finance KPI computations."""
    kpis = calculate_kpis(sample_clean_df)
    # Total expenses = 10 + 90 + 100 + 150 = 350.0
    assert kpis["total_expenses"] == 350.0
    # Total income = 2000.0
    assert kpis["total_income"] == 2000.0
    # Net savings = 2000 - 350 = 1650.0
    assert kpis["net_savings"] == 1650.0
    # Savings rate = (1650 / 2000) * 100 = 82.5%
    assert kpis["savings_rate_pct"] == 82.5
    # Total transactions = 5
    assert kpis["total_transactions"] == 5
    # Avg expense = 350 / 4 = 87.5
    assert kpis["avg_expense_amount"] == 87.5


def test_category_analysis(sample_clean_df):
    """Verify category breakdown aggregation."""
    cat_df = category_analysis(sample_clean_df)

    # Categories should only include Debits (Food & Dining, Shopping, Bills & Utilities)
    assert len(cat_df) == 3
    # Check Food & Dining total = 10 + 90 = 100
    food_row = cat_df[cat_df["category"] == "Food & Dining"].iloc[0]
    assert food_row["total_amount"] == 100.0
    assert food_row["count"] == 2

    # Percentage sum should equal 100%
    assert pytest.approx(cat_df["percentage"].sum(), 0.1) == 100.0


def test_monthly_analysis(sample_clean_df):
    """Verify monthly aggregation for multiple months."""
    m_df = monthly_analysis(sample_clean_df)
    # September 2026 and October 2026
    assert len(m_df) == 2

    sep_row = m_df[m_df["year_month"] == "2026-09"].iloc[0]
    assert sep_row["expenses"] == 200.0  # 10 + 90 + 100
    assert sep_row["income"] == 2000.0
    assert sep_row["net_savings"] == 1800.0


def test_compare_budget(sample_clean_df):
    """Verify budget variance and status calculation."""
    custom_budget = {
        "Food & Dining": 80.0,      # Spent 100 -> Exceeded
        "Shopping": 200.0,          # Spent 100 -> Within
        "Bills & Utilities": 160.0, # Spent 150 -> Near (150/160 = 93.75%)
    }
    budget_res = compare_budget(sample_clean_df, custom_budget)

    food_status = budget_res[budget_res["category"] == "Food & Dining"]["status"].iloc[0]
    assert food_status == "Exceeded Budget"

    shopping_status = budget_res[budget_res["category"] == "Shopping"]["status"].iloc[0]
    assert shopping_status == "Within Budget"

    util_status = budget_res[budget_res["category"] == "Bills & Utilities"]["status"].iloc[0]
    assert util_status == "Near Budget"


def test_detect_anomalies_iqr():
    """Verify IQR outlier detection flags extreme values."""
    data = pd.DataFrame({
        "transaction_id": [f"t_{i}" for i in range(10)],
        "amount": [15.0, 16.0, 14.5, 15.5, 16.2, 14.8, 15.1, 15.9, 16.5, 550.0],  # 550 is an extreme outlier
        "category": ["Food & Dining"] * 10,
        "transaction_type": ["Debit"] * 10,
    })
    anomaly_df = detect_anomalies_iqr(data, by_category=True)
    assert anomaly_df["is_anomaly"].sum() == 1
    assert anomaly_df.iloc[-1]["is_anomaly"] is True or anomaly_df.iloc[-1]["is_anomaly"] == 1


def test_database_crud(sample_clean_df, tmp_path):
    """Verify SQLite database initialization, persistence, and querying."""
    db_file = str(tmp_path / "test_pytest.db")
    init_db(db_file)

    # Save records
    saved_count = save_transactions(sample_clean_df, db_path=db_file, if_exists="replace")
    assert saved_count == 5

    # Load records
    loaded_df = load_transactions(db_path=db_file)
    assert len(loaded_df) == 5
    assert set(loaded_df["transaction_id"]) == set(sample_clean_df["transaction_id"])

    # Clear records
    clear_transactions(db_path=db_file)
    cleared_df = load_transactions(db_path=db_file)
    assert len(cleared_df) == 0


def test_analytics_edge_cases_empty_and_zero_division():
    """Verify analytics and budget modules safely handle empty data and zero-income division."""
    empty_df = pd.DataFrame()
    kpis = calculate_kpis(empty_df)
    assert kpis["total_transactions"] == 0
    assert kpis["total_expenses"] == 0.0
    assert kpis["savings_rate_pct"] == 0.0

    assert category_analysis(empty_df).empty
    assert monthly_analysis(empty_df).empty

    # Zero income should yield 0.0 savings rate without ZeroDivisionError
    debit_only_df = pd.DataFrame([
        {"transaction_id": "t1", "date": "2026-10-01", "description": "Coffee", "amount": 10.0, "category": "Food & Dining", "transaction_type": "Debit"}
    ])
    kpi_debit = calculate_kpis(debit_only_df)
    assert kpi_debit["savings_rate_pct"] == 0.0
    assert kpi_debit["total_expenses"] == 10.0

    # Unbudgeted category should be labeled 'Unbudgeted'
    b_res = compare_budget(debit_only_df, budget_targets={"Shopping": 50.0})
    unbudgeted_row = b_res[b_res["category"] == "Food & Dining"].iloc[0]
    assert unbudgeted_row["status"] == "Unbudgeted"


def test_compare_periods():
    """Verify period comparison calculations and direction assignment."""
    df = pd.DataFrame([
        {"date": "2026-09-05", "amount": 50.0, "transaction_type": "Debit", "category": "Food"},
        {"date": "2026-09-20", "amount": 50.0, "transaction_type": "Debit", "category": "Shopping"},
        {"date": "2026-10-05", "amount": 150.0, "transaction_type": "Debit", "category": "Food"},
    ])
    # Compare Sept 2026 ($100) vs Oct 2026 ($150) -> increase of $50 (50%)
    res = compare_periods(df, "2026-09-01", "2026-09-30", "2026-10-01", "2026-10-31")
    assert res["period_a_spending"] == 100.0
    assert res["period_b_spending"] == 150.0
    assert res["absolute_change"] == 50.0
    assert res["percentage_change"] == 50.0
    assert res["direction"] == "increase"
    assert res["period_a_count"] == 2
    assert res["period_b_count"] == 1

    # Zero baseline test: Period A has $0, Period B has $100
    res_zero = compare_periods(df, "2026-08-01", "2026-08-31", "2026-09-01", "2026-09-30")
    assert res_zero["period_a_spending"] == 0.0
    assert res_zero["percentage_change"] == 100.0
    assert res_zero["direction"] == "increase"

    # Empty DataFrame test
    res_empty = compare_periods(pd.DataFrame(), "2026-01-01", "2026-01-31", "2026-02-01", "2026-02-28")
    assert res_empty["direction"] == "unchanged"
    assert res_empty["period_a_spending"] == 0.0


def test_compare_periods_by_category():
    """Verify per-category period comparison breakdown."""
    df = pd.DataFrame([
        {"date": "2026-09-05", "amount": 40.0, "transaction_type": "Debit", "category": "Food"},
        {"date": "2026-09-10", "amount": 100.0, "transaction_type": "Debit", "category": "Travel"},
        {"date": "2026-10-05", "amount": 60.0, "transaction_type": "Debit", "category": "Food"},
        {"date": "2026-10-15", "amount": 50.0, "transaction_type": "Debit", "category": "Shopping"},
    ])
    res_df = compare_periods_by_category(df, "2026-09-01", "2026-09-30", "2026-10-01", "2026-10-31")
    assert len(res_df) == 3
    food_row = res_df[res_df["category"] == "Food"].iloc[0]
    assert food_row["period_a_spent"] == 40.0
    assert food_row["period_b_spent"] == 60.0
    assert food_row["absolute_change"] == 20.0
    assert food_row["direction"] == "increase"

    # Travel in period A was 100, period B was 0 -> decrease
    travel_row = res_df[res_df["category"] == "Travel"].iloc[0]
    assert travel_row["period_a_spent"] == 100.0
    assert travel_row["period_b_spent"] == 0.0
    assert travel_row["direction"] == "decrease"


def test_monthly_trend_analysis():
    """Verify month-over-month trend analysis across multiple calendar months."""
    df = pd.DataFrame([
        {"date": "2025-12-10", "amount": 100.0, "transaction_type": "Debit"},
        {"date": "2026-01-15", "amount": 150.0, "transaction_type": "Debit"},
        {"date": "2026-02-10", "amount": 120.0, "transaction_type": "Debit"},
    ])
    trends = monthly_trend_analysis(df)
    assert len(trends) == 3
    # First month is baseline
    assert trends.iloc[0]["direction"] == "baseline"
    assert trends.iloc[0]["mom_expense_change"] == 0.0

    # Second month: 150 - 100 = +50 (+50%)
    assert trends.iloc[1]["mom_expense_change"] == 50.0
    assert trends.iloc[1]["mom_expense_growth_pct"] == 50.0
    assert trends.iloc[1]["direction"] == "increase"

    # Third month: 120 - 150 = -30 (-20%)
    assert trends.iloc[2]["mom_expense_change"] == -30.0
    assert trends.iloc[2]["mom_expense_growth_pct"] == -20.0
    assert trends.iloc[2]["direction"] == "decrease"


def test_generate_spending_insights():
    """Verify deterministic generation of data-supported insight observations."""
    df = pd.DataFrame([
        {"date": "2026-09-01", "description": "Starbucks", "amount": 15.0, "category": "Food", "transaction_type": "Debit"},
        {"date": "2026-09-15", "description": "Amazon Shoes", "amount": 120.0, "category": "Shopping", "transaction_type": "Debit"},
        {"date": "2026-09-30", "description": "Payroll", "amount": 1500.0, "category": "Income", "transaction_type": "Credit"},
    ])
    insights = generate_spending_insights(df)
    assert isinstance(insights, list)
    assert len(insights) >= 3
    # Check that top category Shopping ($120) is noted
    assert any("Shopping" in s for s in insights)
    # Check that highest single expense ($120.00) is noted
    assert any("$120.00" in s for s in insights)

    # Empty dataset
    empty_insights = generate_spending_insights(pd.DataFrame())
    assert len(empty_insights) == 1
    assert "No transaction data" in empty_insights[0]


def test_get_budget_summary():
    """Verify budget summary aggregation and category alert tagging."""
    budget_df = pd.DataFrame([
        {"category": "Food", "budget": 100.0, "actual_spent": 120.0, "variance": -20.0, "utilization_pct": 120.0, "status": "Exceeded Budget"},
        {"category": "Travel", "budget": 200.0, "actual_spent": 180.0, "variance": 20.0, "utilization_pct": 90.0, "status": "Near Budget"},
        {"category": "Misc", "budget": 50.0, "actual_spent": 20.0, "variance": 30.0, "utilization_pct": 40.0, "status": "Within Budget"},
        {"category": "Gifts", "budget": 0.0, "actual_spent": 35.0, "variance": -35.0, "utilization_pct": 100.0, "status": "Unbudgeted"},
    ])
    summary = get_budget_summary(budget_df)
    assert summary["total_budget"] == 350.0
    assert summary["total_spent"] == 355.0
    assert summary["has_overrun"] is True
    assert "Food" in summary["exceeded_categories"]
    assert "Travel" in summary["near_limit_categories"]
    assert "Gifts" in summary["unbudgeted_categories"]

    # Empty budget df
    empty_summary = get_budget_summary(pd.DataFrame())
    assert empty_summary["total_budget"] == 0.0
    assert empty_summary["has_overrun"] is False


def test_summarize_anomalies():
    """Verify statistical anomaly summary metrics extraction."""
    anomaly_df = pd.DataFrame([
        {"amount": 10.0, "category": "Food", "is_anomaly": False},
        {"amount": 450.0, "category": "Food", "is_anomaly": True},
        {"amount": 25.0, "category": "Shopping", "is_anomaly": False},
    ])
    summary = summarize_anomalies(anomaly_df)
    assert summary["total_transactions"] == 3
    assert summary["anomaly_count"] == 1
    assert summary["anomaly_rate_pct"] == 33.33
    assert summary["anomalous_total_amount"] == 450.0
    assert summary["categories_affected"] == {"Food": 1}

    # Empty anomaly df
    empty_summary = summarize_anomalies(pd.DataFrame())
    assert empty_summary["anomaly_count"] == 0


def test_prepare_ml_features():
    """Verify transformation of transactions into numerical feature matrix."""
    df = pd.DataFrame([
        {"transaction_id": "t1", "date": "2026-05-15", "amount": 50.0, "category": "Food", "payment_mode": "Credit Card"},
        {"transaction_id": "t2", "date": "2026-05-16", "amount": 150.0, "category": "Travel", "payment_mode": "Debit Card"},
    ])
    ml_feats = prepare_ml_features(df)
    assert not ml_feats.empty
    assert len(ml_feats) == 2
    # Ensure purely numerical dtypes
    for col in ml_feats.columns:
        assert pd.api.types.is_numeric_dtype(ml_feats[col]), f"Column {col} is not numeric!"
    assert "amount_log" in ml_feats.columns
    assert "month_sin" in ml_feats.columns
    assert "month_cos" in ml_feats.columns
    assert "dow_sin" in ml_feats.columns
    assert "is_weekend" in ml_feats.columns
    # Check dummy columns
    assert "cat_Food" in ml_feats.columns
    assert "cat_Travel" in ml_feats.columns

    # Empty DataFrame check
    empty_ml = prepare_ml_features(pd.DataFrame())
    assert empty_ml.empty


def test_feature_engineering_edge_cases():
    """Verify feature engineering handles empty, single-row, constant amount, and missing category cases."""
    empty_df = pd.DataFrame()
    # Empty DataFrame handling
    date_feats_empty = add_date_features(empty_df)
    assert date_feats_empty.empty
    tier_feats_empty = add_spending_tier(empty_df)
    assert tier_feats_empty.empty
    enrich_empty = enrich_features(empty_df)
    assert enrich_empty.empty

    # Constant amounts in normalization (must yield 1.0 without NaN/inf)
    const_df = pd.DataFrame([
        {"date": "2026-01-01", "amount": 75.0, "category": "Food", "payment_mode": "Cash"},
        {"date": "2026-01-02", "amount": 75.0, "category": "Food", "payment_mode": "Cash"},
    ])
    ml_const = prepare_ml_features(const_df)
    assert (ml_const["amount_norm"] == 1.0).all()
    assert not ml_const.isna().any().any()

    # Zero amounts in normalization (must yield 0.0 without NaN/inf)
    zero_df = pd.DataFrame([
        {"date": "2026-01-01", "amount": 0.0, "category": "Food", "payment_mode": "Cash"},
    ])
    ml_zero = prepare_ml_features(zero_df)
    assert (ml_zero["amount_norm"] == 0.0).all()
    assert not ml_zero.isna().any().any()

    # Missing / NaN category and payment_mode
    nan_cat_df = pd.DataFrame([
        {"date": "2026-01-01", "amount": 25.0, "category": None, "payment_mode": None},
    ])
    ml_nan = prepare_ml_features(nan_cat_df)
    assert not ml_nan.empty
    assert "cat_Unspecified" in ml_nan.columns
    assert "pm_Unspecified" in ml_nan.columns


def test_analytics_missing_columns_and_unparseable_dates():
    """Verify analytics functions handle missing columns, single transactions, and unparseable dates."""
    # Missing amount in calculate_kpis and category_analysis
    no_amt_df = pd.DataFrame([{"category": "Food", "date": "2026-01-01"}])
    kpi_res = calculate_kpis(no_amt_df)
    assert kpi_res["total_expenses"] == 0.0
    cat_res = category_analysis(no_amt_df)
    assert cat_res.empty

    # Missing date in monthly_analysis
    no_date_df = pd.DataFrame([{"amount": 50.0, "category": "Food", "transaction_type": "Debit"}])
    month_res = monthly_analysis(no_date_df)
    assert month_res.empty

    # Unparseable dates in monthly_analysis
    bad_date_df = pd.DataFrame([
        {"date": "not-a-date", "amount": 50.0, "category": "Food", "transaction_type": "Debit"},
        {"date": "2026-02-15", "amount": 30.0, "category": "Food", "transaction_type": "Debit"},
    ])
    month_bad = monthly_analysis(bad_date_df)
    assert len(month_bad) == 1
    assert month_bad.iloc[0]["year_month"] == "2026-02"

    # Single-transaction dataset insights
    single_df = pd.DataFrame([
        {"date": "2026-05-01", "description": "Coffee Shop", "amount": 5.50, "category": "Food", "transaction_type": "Debit"}
    ])
    insights = generate_spending_insights(single_df)
    assert len(insights) >= 2
    assert any("Coffee Shop" in s for s in insights)

    # Missing amount in compare_periods_by_category
    no_amt_periods = compare_periods_by_category(no_amt_df, "2026-01-01", "2026-01-31", "2026-02-01", "2026-02-28")
    assert no_amt_periods.empty


def test_budget_analysis_edge_cases():
    """Verify budget comparison handles missing category, zero budget, and zero spending."""
    # Missing category in transaction DataFrame (spend is grouped under Uncategorized)
    no_cat_df = pd.DataFrame([{"date": "2026-01-01", "amount": 40.0, "transaction_type": "Debit"}])
    b_res = compare_budget(no_cat_df, budget_targets={"Food": 100.0})
    uncat_row = b_res[b_res["category"] == "Uncategorized"]
    assert not uncat_row.empty
    assert uncat_row.iloc[0]["status"] == "Unbudgeted"

    # Category with 0.0 budget and positive spend
    zero_budget_res = compare_budget(
        pd.DataFrame([{"date": "2026-01-01", "amount": 60.0, "category": "Misc", "transaction_type": "Debit"}]),
        budget_targets={"Misc": 0.0}
    )
    misc_row = zero_budget_res[zero_budget_res["category"] == "Misc"].iloc[0]
    assert misc_row["status"] == "Unbudgeted"
    assert misc_row["utilization_pct"] == 100.0

    # Overspending vs underspending statuses
    spend_df = pd.DataFrame([
        {"date": "2026-01-01", "amount": 150.0, "category": "Over", "transaction_type": "Debit"},
        {"date": "2026-01-02", "amount": 20.0, "category": "Under", "transaction_type": "Debit"},
    ])
    status_res = compare_budget(spend_df, budget_targets={"Over": 100.0, "Under": 100.0})
    assert status_res[status_res["category"] == "Over"].iloc[0]["status"] == "Exceeded Budget"
    assert status_res[status_res["category"] == "Under"].iloc[0]["status"] == "Within Budget"


def test_anomaly_detection_edge_cases():
    """Verify anomaly detection handles missing amount, string amounts, and small datasets."""
    # Missing amount column
    no_amt_df = pd.DataFrame([{"category": "Food", "transaction_type": "Debit"}])
    anom_no_amt = detect_anomalies_iqr(no_amt_df)
    assert not anom_no_amt["is_anomaly"].any()

    # String amounts mixed with numbers (must not raise TypeError in quantile)
    str_amt_df = pd.DataFrame([
        {"amount": "corrupt_data", "category": "Food", "transaction_type": "Debit"},
        {"amount": 10.0, "category": "Food", "transaction_type": "Debit"},
        {"amount": 12.0, "category": "Food", "transaction_type": "Debit"},
        {"amount": 11.0, "category": "Food", "transaction_type": "Debit"},
        {"amount": 500.0, "category": "Food", "transaction_type": "Debit"},
    ])
    anom_str = detect_anomalies_iqr(str_amt_df, by_category=True)
    assert anom_str.iloc[-1]["is_anomaly"] is True or anom_str.iloc[-1]["is_anomaly"] == 1

    # Small dataset (< 4 rows per category, IQR not evaluated)
    small_df = pd.DataFrame([
        {"amount": 10.0, "category": "Food", "transaction_type": "Debit"},
        {"amount": 999.0, "category": "Food", "transaction_type": "Debit"},
    ])
    anom_small = detect_anomalies_iqr(small_df, by_category=True)
    assert not anom_small["is_anomaly"].any()
