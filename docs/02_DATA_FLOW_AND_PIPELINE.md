# 🔄 Data Flow and Pipeline Architecture

## 1. End-to-End Data Pipeline Flow

```
[Raw Transaction Input]
  (CSV / Bank Statement / User Entry)
               │
               ▼
[Validation & Sanitization]
  (Schema validation, null handling, type casting)
               │
               ▼
[Text Cleaning & Normalization]
  (Lowercase, remove transaction IDs, strip special characters)
               │
               ▼
[Feature Engineering / Vectorization]
  (TF-IDF / Subword Tokenization / Numeric & Temporal Features)
               │
               ▼
[ML Inference: Category Prediction & Confidence Estimation]
  (Model predicts category; flags low-confidence predictions for user review)
               │
               ▼
[Persistence Layer]
  (Structured storage into SQLite / DuckDB database)
               │
               ▼
[Analytics & Forecasting Aggregator]
  (Group-by aggregations, monthly burn rate, time-series projections)
               │
               ▼
[Visualization & User Interface]
  (Charts, summary metrics, alert triggers)
```

---

## 2. Step-by-Step Data Flow Breakdown

### Step 1: Ingestion
- Input arrives as unstructured or semi-structured data:
  - Columns typically present: `Date`, `Description`, `Amount`, `Transaction_Type` (Debit/Credit).
- A schema validator ensures all mandatory attributes exist and formats are compliant.

### Step 2: Preprocessing & Normalization
- **Date Standardization**: ISO-8601 format (`YYYY-MM-DD`).
- **Amount Standardization**: Sign normalization (debits negative or categorized explicitly, positive for credits/income).
- **Text Cleansing**: Regex patterns strip reference strings (e.g., `POS REF 9283049`, `TXN-00234`, state suffixes).

### Step 3: Feature Extraction & Vectorization
- Textual representations extracted using n-gram tokenization and TF-IDF or embedding layers.
- Temporal attributes derived: `day_of_week`, `day_of_month`, `is_weekend`, `month`.
- Numerical scales applied to transaction amounts.

### Step 4: Machine Learning Inference
- Vectorized input is passed into the trained classification model.
- Model produces a probability distribution over target categories:
  $$P(\text{Category} = c \mid \mathbf{x})$$
- If $\max P(c) < \tau$ (confidence threshold, e.g., 0.65), transaction is tagged with `flag_needs_review = True`.

### Step 5: Database Persistence
- Transactions are stored with metadata: `id`, `date`, `raw_description`, `clean_description`, `amount`, `predicted_category`, `confirmed_category`, `confidence_score`, `created_at`.

### Step 6: Analytical Transformations & Querying
- Rolling 30-day spending averages.
- Category breakdown proportions (Pies, Donut, Sankey diagram flows).
- Month-over-month trend analysis.

