"""
Unit Tests for Data Cleaning and Validation Module.
"""

import pandas as pd
import pytest

from src.data_cleaning import (
    validate_schema,
    clean_transactions,
    check_data_quality,
    REQUIRED_COLUMNS,
)


@pytest.fixture
def sample_raw_transactions():
    """Provides a realistic sample raw DataFrame with formatting quirks."""
    return pd.DataFrame([
        {
            "transaction_id": "txn_001",
            "date": "2026-10-01",
            "description": "  Starbucks Coffee #102  ",
            "amount": -5.75,
            "category": " Food & Dining ",
            "payment_mode": "Credit Card",
            "transaction_type": "debit",
        },
        {
            "transaction_id": "txn_002",
            "date": "2026/10/02",
            "description": "Amazon Purchase",
            "amount": "45.90",
            "category": "Shopping",
            "payment_mode": "",
            "transaction_type": "DEBIT",
        },
        {
            "transaction_id": "txn_003",
            "date": "2026-10-05",
            "description": "Payroll Direct Deposit",
            "amount": 2500.00,
            "category": "Income",
            "payment_mode": "Net Banking",
            "transaction_type": "credit",
        },
        # Duplicate record of txn_001
        {
            "transaction_id": "txn_001",
            "date": "2026-10-01",
            "description": "Starbucks Coffee #102",
            "amount": 5.75,
            "category": "Food & Dining",
            "payment_mode": "Credit Card",
            "transaction_type": "Debit",
        },
    ])


def test_validate_schema_success(sample_raw_transactions):
    """Test that schema validation passes when all required columns are present."""
    is_valid, missing = validate_schema(sample_raw_transactions)
    assert is_valid is True
    assert len(missing) == 0


def test_validate_schema_failure():
    """Test that schema validation detects missing required columns."""
    bad_df = pd.DataFrame({"transaction_id": ["txn_1"], "amount": [10.0]})
    is_valid, missing = validate_schema(bad_df)
    assert is_valid is False
    assert "date" in missing
    assert "description" in missing
    assert "category" in missing


def test_clean_transactions_strips_whitespace_and_normalizes(sample_raw_transactions):
    """Verify that text fields are stripped and types standardized."""
    cleaned = clean_transactions(sample_raw_transactions)

    # Duplicates removed (was 4, should now be 3)
    assert len(cleaned) == 3

    # Check whitespace stripping
    first_row = cleaned.iloc[0]
    assert first_row["description"] == "Starbucks Coffee #102"
    assert first_row["category"] == "Food & Dining"

    # Amount should be absolute float
    assert first_row["amount"] == 5.75
    assert isinstance(first_row["amount"], float)

    # Transaction type capitalized
    assert first_row["transaction_type"] == "Debit"


def test_clean_transactions_handles_unspecified_payment_mode(sample_raw_transactions):
    """Verify empty payment mode is converted to 'Unspecified'."""
    cleaned = clean_transactions(sample_raw_transactions)
    assert cleaned.iloc[1]["payment_mode"] == "Unspecified"


def test_check_data_quality(sample_raw_transactions):
    """Verify data quality reporting dictionary."""
    quality_report = check_data_quality(sample_raw_transactions)
    assert quality_report["total_records"] == 4
    assert quality_report["is_empty"] is False
    assert quality_report["duplicate_ids"] == 1


def test_clean_transactions_drops_invalid_amounts_and_dates():
    """Verify non-numeric or zero amounts and invalid dates are safely dropped."""
    df = pd.DataFrame([
        {"transaction_id": "t1", "date": "2026-10-01", "description": "Valid", "amount": 25.0, "category": "Shopping"},
        {"transaction_id": "t2", "date": "2026-10-02", "description": "Zero Amt", "amount": 0.0, "category": "Shopping"},
        {"transaction_id": "t3", "date": "2026-10-03", "description": "String Amt", "amount": "invalid", "category": "Shopping"},
        {"transaction_id": "t4", "date": "not-a-date", "description": "Bad Date", "amount": 10.0, "category": "Shopping"},
    ])
    cleaned = clean_transactions(df)
    assert len(cleaned) == 1
    assert cleaned.iloc[0]["transaction_id"] == "t1"


def test_clean_transactions_preserves_caller_dataframe():
    """Verify clean_transactions does not mutate the input DataFrame."""
    df = pd.DataFrame([
        {"transaction_id": "t1", "date": "2026-10-01", "description": "  Spaced  ", "amount": -15.0, "category": "Food & Dining"}
    ])
    original_df = df.copy(deep=True)
    _ = clean_transactions(df)
    pd.testing.assert_frame_equal(df, original_df)

