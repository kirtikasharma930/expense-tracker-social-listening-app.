# 📖 Data Dictionary: Expense Tracker Transactions

This document defines the schema, field specifications, data types, and constraints for transaction datasets used across ingestion, feature engineering, and analytics modules in the **Expense Tracker App**.

---

## 1. Primary Transaction Schema

| Column Name | Data Type | Nullable | Description | Constraints / Valid Values | Example |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `transaction_id` | String | No | Unique identifier for each transaction | Non-empty UUID or string format | `txn_1001` |
| `date` | Date (`YYYY-MM-DD`) | No | The calendar date on which the transaction occurred | Valid ISO-8601 date, $\le$ current date | `2026-10-15` |
| `description` | String | No | Merchant name or description of the transaction | 1 to 255 characters | `Starbucks Coffee #402` |
| `amount` | Float | No | Transaction financial value | Non-zero float (rounded to 2 decimal places) | `14.50` |
| `category` | String | No | Primary expense category assigned or predicted | One of the standard category taxonomy values | `Food & Dining` |
| `payment_mode` | String | Yes | Payment instrument utilized | `Credit Card`, `Debit Card`, `Cash`, `UPI`, `Net Banking` | `Credit Card` |
| `transaction_type` | String | No | Direction of fund movement | `Debit` (expense) or `Credit` (income/refund) | `Debit` |

---

## 2. Standard Category Taxonomy

Transactions are categorized into the following predefined classes:

| Category Name | Scope and Inclusions | Common Merchant Examples |
| :--- | :--- | :--- |
| **Food & Dining** | Restaurants, cafes, food delivery, groceries | Starbucks, DoorDash, Trader Joe's, McDonald's |
| **Shopping** | Retail, apparel, electronics, general merchandise | Amazon, Target, Walmart, Best Buy |
| **Transportation** | Fuel, ride-hailing, public transit, tolls, parking | Uber, Lyft, Shell, Chevron, MTA Transit |
| **Bills & Utilities** | Recurring utilities, telecoms, subscriptions | ConEdison, AT&T, Netflix, Spotify |
| **Entertainment** | Movies, gaming, sporting events, hobbies | AMC Theatres, Steam, Ticketmaster |
| **Health & Wellness**| Medical care, pharmacies, fitness | CVS Pharmacy, Planet Fitness, Walgreens |
| **Travel** | Airlines, hotels, car rentals | Delta Airlines, Airbnb, Marriott Hotels |
| **Income** | Salary, freelance payments, dividend deposits | Direct Deposit, Consulting Wire |
| **Miscellaneous** | Bank fees, ATM withdrawals, uncategorized expenses | ATM Withdrawal, Maintenance Fee |

---

## 3. Derived & Feature-Engineered Fields

When passing data through `src/feature_engineering.py`, the following auxiliary columns are produced:

| Column Name | Data Type | Description | Source / Derivation |
| :--- | :--- | :--- | :--- |
| `year` | Integer | Calendar year of transaction | Extracted from `date` |
| `month` | Integer | Calendar month (1–12) | Extracted from `date` |
| `month_name` | String | Name of the month (e.g., `October`) | Extracted from `date` |
| `day_of_week` | String | Day name (e.g., `Monday`) | Extracted from `date` |
| `is_weekend` | Boolean | True if Saturday or Sunday | Extracted from `date` |
| `spending_tier` | String | Binned spending level (`Micro`, `Moderate`, `Substantial`, `High`) | Derived from `amount` quantiles |
| `is_anomaly` | Boolean | Flag indicating unusual transaction behavior | Flagged by `src/anomaly_detection.py` |

