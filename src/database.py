"""
Database Persistence and SQLite Helper Module for Expense Tracker App.

Provides connection management, schema initialization, and CRUD operations
for storing and retrieving transaction records locally using SQLite.
"""

from __future__ import annotations

import os
import sqlite3
from typing import Optional
import pandas as pd

DEFAULT_DB_PATH = os.path.join("data", "expenses.db")


def get_connection(db_path: str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """
    Establish a connection to the SQLite database.

    Parameters
    ----------
    db_path : str
        Path to the SQLite database file.

    Returns
    -------
    sqlite3.Connection
    """
    os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str = DEFAULT_DB_PATH) -> None:
    """
    Initialize SQLite database schema and create transactions table if not present.

    Parameters
    ----------
    db_path : str
        Path to SQLite database file.
    """
    create_table_sql = """
    CREATE TABLE IF NOT EXISTS transactions (
        transaction_id TEXT PRIMARY KEY,
        date TEXT NOT NULL,
        description TEXT NOT NULL,
        amount REAL NOT NULL,
        category TEXT NOT NULL,
        payment_mode TEXT DEFAULT 'Unspecified',
        transaction_type TEXT DEFAULT 'Debit',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    """
    conn = get_connection(db_path)
    try:
        with conn:
            conn.execute(create_table_sql)
    finally:
        conn.close()


def save_transactions(
    df: pd.DataFrame,
    db_path: str = DEFAULT_DB_PATH,
    if_exists: str = "append",
) -> int:
    """
    Persist a DataFrame of transactions to SQLite.

    Parameters
    ----------
    df : pd.DataFrame
        Transactions to save.
    db_path : str
        Target SQLite database file path.
    if_exists : str, default='append'
        Behavior if table exists: 'append', 'replace', or 'fail'.

    Returns
    -------
    int
        Number of rows persisted.
    """
    if df.empty:
        return 0

    init_db(db_path)

    # Keep only persistent database columns
    db_cols = ["transaction_id", "date", "description", "amount", "category", "payment_mode", "transaction_type"]
    cols_to_save = [c for c in db_cols if c in df.columns]

    conn = get_connection(db_path)
    try:
        df[cols_to_save].to_sql(
            "transactions",
            conn,
            if_exists=if_exists,
            index=False,
        )
    finally:
        conn.close()
    return len(df)


def load_transactions(db_path: str = DEFAULT_DB_PATH) -> pd.DataFrame:
    """
    Load all transactions from SQLite database into a pandas DataFrame.

    Parameters
    ----------
    db_path : str
        Target SQLite database path.

    Returns
    -------
    pd.DataFrame
        DataFrame of stored transactions, or empty DataFrame if database is empty or uninitialized.
    """
    if not os.path.exists(db_path):
        return pd.DataFrame()

    conn = get_connection(db_path)
    try:
        query = "SELECT * FROM transactions ORDER BY date DESC"
        df = pd.read_sql_query(query, conn)
        return df
    except Exception:
        return pd.DataFrame()
    finally:
        conn.close()


def clear_transactions(db_path: str = DEFAULT_DB_PATH) -> None:
    """
    Truncate all stored records from the transactions table.

    Parameters
    ----------
    db_path : str
        Path to SQLite database file.
    """
    if os.path.exists(db_path):
        conn = get_connection(db_path)
        try:
            with conn:
                conn.execute("DELETE FROM transactions;")
        finally:
            conn.close()
