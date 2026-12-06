"""
Synthetic Data Generator Module for Expense Tracker App.

Generates reproducible, realistic mock expense records for development,
demonstration, and exploratory data analysis without exposing private financial data.
"""

from __future__ import annotations

import datetime
from typing import List, Dict, Any
import numpy as np
import pandas as pd

# Category profiles mapping categories to representative merchants, typical amount ranges, and default type
CATEGORY_PROFILES: Dict[str, Dict[str, Any]] = {
    "Food & Dining": {
        "merchants": ["Starbucks", "McDonald's", "Whole Foods", "Trader Joe's", "Chipotle", "Uber Eats", "Subway"],
        "min_amount": 4.50,
        "max_amount": 120.00,
        "type": "Debit",
    },
    "Shopping": {
        "merchants": ["Amazon", "Target", "Walmart", "Best Buy", "Zara", "Nike", "Home Depot"],
        "min_amount": 15.00,
        "max_amount": 350.00,
        "type": "Debit",
    },
    "Transportation": {
        "merchants": ["Uber", "Lyft", "Shell Oil", "Chevron", "MTA Transit", "BP Gas", "Metro Pass"],
        "min_amount": 2.75,
        "max_amount": 65.00,
        "type": "Debit",
    },
    "Bills & Utilities": {
        "merchants": ["ConEdison Electric", "AT&T Wireless", "Verizon", "Netflix", "Spotify", "Internet Service"],
        "min_amount": 12.99,
        "max_amount": 220.00,
        "type": "Debit",
    },
    "Entertainment": {
        "merchants": ["AMC Theatres", "Steam Games", "Ticketmaster", "PlayStation Store", "Cinema City"],
        "min_amount": 15.00,
        "max_amount": 140.00,
        "type": "Debit",
    },
    "Health & Wellness": {
        "merchants": ["CVS Pharmacy", "Walgreens", "Planet Fitness", "Dental Clinic", "GNC Supplements"],
        "min_amount": 10.00,
        "max_amount": 180.00,
        "type": "Debit",
    },
    "Travel": {
        "merchants": ["Delta Airlines", "Airbnb", "Marriott Hotels", "Expedia", "Hertz Car Rental"],
        "min_amount": 85.00,
        "max_amount": 750.00,
        "type": "Debit",
    },
    "Income": {
        "merchants": ["Employer Direct Deposit", "Consulting Client Wire", "Freelance Payment", "Investment Dividend"],
        "min_amount": 500.00,
        "max_amount": 4500.00,
        "type": "Credit",
    },
    "Miscellaneous": {
        "merchants": ["ATM Cash Withdrawal", "Bank Monthly Service Fee", "Post Office", "Dry Cleaning"],
        "min_amount": 3.00,
        "max_amount": 100.00,
        "type": "Debit",
    },
}

PAYMENT_MODES: List[str] = ["Credit Card", "Debit Card", "Cash", "UPI", "Net Banking"]


def generate_synthetic_expenses(
    n_records: int = 200,
    seed: int = 42,
    start_date: str = "2026-01-01",
    end_date: str = "2026-10-28",
) -> pd.DataFrame:
    """
    Generate a reproducible pandas DataFrame of synthetic expense records.

    Parameters
    ----------
    n_records : int, default=200
        Total number of transaction records to generate.
    seed : int, default=42
        Random seed for reproducibility.
    start_date : str, default="2026-01-01"
        Earliest transaction date (YYYY-MM-DD).
    end_date : str, default="2026-10-28"
        Latest transaction date (YYYY-MM-DD).

    Returns
    -------
    pd.DataFrame
        DataFrame conforming to the standard transaction data dictionary.
    """
    rng = np.random.default_rng(seed)

    start_dt = datetime.datetime.strptime(start_date, "%Y-%m-%d").date()
    end_dt = datetime.datetime.strptime(end_date, "%Y-%m-%d").date()
    date_range_days = (end_dt - start_dt).days
    if date_range_days <= 0:
        raise ValueError("end_date must be strictly after start_date")

    categories = list(CATEGORY_PROFILES.keys())
    # Assign higher probabilities to frequent everyday expense categories
    cat_weights = [0.28, 0.18, 0.14, 0.10, 0.08, 0.06, 0.04, 0.07, 0.05]
    # Normalize weights
    cat_weights = np.array(cat_weights) / sum(cat_weights)

    records: List[Dict[str, Any]] = []

    for i in range(1, n_records + 1):
        cat = rng.choice(categories, p=cat_weights)
        profile = CATEGORY_PROFILES[cat]
        merchant = rng.choice(profile["merchants"])

        # Generate realistic amount within category bounds (log-normal distribution)
        min_amt, max_amt = profile["min_amount"], profile["max_amount"]
        raw_amt = rng.uniform(min_amt, max_amt)
        amount = round(float(raw_amt), 2)

        # Random date within range
        day_offset = int(rng.integers(0, date_range_days + 1))
        txn_date = start_dt + datetime.timedelta(days=day_offset)

        # Payment mode
        if profile["type"] == "Credit":
            payment_mode = "Net Banking"
        else:
            payment_mode = str(rng.choice(PAYMENT_MODES, p=[0.45, 0.30, 0.10, 0.10, 0.05]))

        records.append({
            "transaction_id": f"txn_{i:04d}",
            "date": txn_date.isoformat(),
            "description": merchant,
            "amount": amount,
            "category": cat,
            "payment_mode": payment_mode,
            "transaction_type": profile["type"],
        })

    df = pd.DataFrame(records)
    # Sort chronologically
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    return df

