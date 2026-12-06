# Expense Tracker and Real-Time Social Listening App

A privacy-first personal finance analytics and real-time social listening platform built with Python, pandas, SQLite, and Streamlit. The application automates financial transaction validation, spending analytics, budget variance tracking, statistical anomaly detection, and near-real-time YouTube comment sentiment monitoring in a unified interactive dashboard.

---

## Table of Contents
1. [Executive Overview](#1-executive-overview)
2. [Problem Statement and Objectives](#2-problem-statement-and-objectives)
3. [System Architecture and Data Flow](#3-system-architecture-and-data-flow)
4. [Implemented Capabilities](#4-implemented-capabilities)
5. [Repository Structure](#5-repository-structure)
6. [Technology Stack](#6-technology-stack)
7. [Dataset Schema and Privacy Policy](#7-dataset-schema-and-privacy-policy)
8. [Installation and Environment Setup](#8-installation-and-environment-setup)
9. [Running the Application](#9-running-the-application)
10. [Automated Testing](#10-automated-testing)
11. [Dashboard Screenshots](#11-dashboard-screenshots)
12. [API Limitations and Technical Boundaries](#12-api-limitations-and-technical-boundaries)
13. [Roadmap](#13-roadmap)

---

## 1. Executive Overview

For technical reviewers and project managers, this repository delivers two integrated analytical workflows inside a single modular codebase:

1. **Personal Finance Analytics Engine**: Ingests transaction records (synthetic demo data, user CSV bank statements, or local SQLite persistence), normalizes schemas, computes financial KPIs, tracks category budgets, highlights statistical outliers, and prepares standardized numerical feature matrices for machine learning.
2. **Real-Time Social Listening and Sentiment Module**: Connects to YouTube Data API v3 (plus manual feedback and a clearly labeled synthetic demo stream) to ingest comments with pagination and deduplication, classify sentiment (`Positive`, `Negative`, `Neutral`), track sentiment trends over time, extract top keywords and recurring negative themes, and generate evidence-backed recommendations.

All core analytics run locally with zero cloud storage of personal banking records.

---

## 2. Problem Statement and Objectives

### Business and User Challenges
- **Fragmented Financial Visibility**: Raw bank statements lack structured category breakdowns, month-over-month burn rates, and budget threshold alerts.
- **Manual Outlier Review**: Spotting unusually high charges across hundreds of transactions is slow without automated statistical screening.
- **Unstructured Feedback Streams**: Product teams and creators receive continuous comment streams without automated tracking of negative sentiment spikes or recurring complaints.
- **Data Privacy Risks**: Many commercial tools require external cloud access to sensitive financial records.

### Core Objectives
- Standardize ingestion, schema validation, and deterministic cleaning for heterogeneous transaction inputs.
- Provide reproducible financial KPIs, period-over-period comparisons, and multi-year chronological trend tracking.
- Flag statistical expenditure outliers using explainable per-category Interquartile Range (IQR) bounds.
- Support isolated near-real-time social listening on specific YouTube videos while keeping API keys secure in `.env` and preventing duplicate comment ingestion.

---

## 3. System Architecture and Data Flow

```text
+-----------------------------------------------------------------------------+
|                           Streamlit Presentation Layer                      |
|  Tab 1: Spending Analytics | Tab 2: Budget Tracking | Tab 3: Anomalies      |
|  Tab 4: Data Explorer & ML | Tab 5: Real-Time Social Listening & Sentiment  |
+-------------------------------------+---------------------------------------+
                                      |
          +---------------------------+---------------------------+
          v                                                       v
+-----------------------------------+   +-------------------------------------+
|   Financial Analytics Pipeline    |   |  Social Listening & Sentiment Flow  |
| - src/data_generator.py           |   | - src/youtube_ingestion.py (API v3) |
| - src/data_cleaning.py            |   | - src/sentiment.py (Classifier)     |
| - src/feature_engineering.py      |   | - SQLite WAL Store (sentiment.db)   |
| - src/analytics.py                |   | - Keywords & Negative Theme Mining  |
| - src/budget_analysis.py          |   | - Trend & Recommendation Engine     |
| - src/anomaly_detection.py        |   +-------------------------------------+
| - src/database.py (expenses.db)   |
+-----------------------------------+
```

For detailed architectural diagrams, mathematical notes, and validation logs, see [`docs/README.md`](docs/README.md).

---

## 4. Implemented Capabilities

### Financial Analytics (Tabs 1 to 4)
- **Data Sources and Filtering**: Supports reproducible synthetic transaction generation, custom CSV bank statement uploads, and local SQLite persistence, paired with dynamic sidebar filters for category, transaction type (`Debit` / `Credit`), and date range.
- **KPI Overview and Insights**: Calculates total expenses, total income, net savings, savings rate percentage, transaction counts, and deterministic data-backed observations.
- **Spending Analytics and Trends**: Computes category totals and percentage shares, payment mode breakdowns, multi-year `YYYY-MM` monthly cashflow trajectories, month-over-month (MoM) growth metrics, and custom Period A vs. Period B comparisons.
- **Budget Variance Tracking**: Compares actual spending against configured category limits and classifies status as `Within Budget`, `Near Budget`, `Exceeded Budget`, or `Unbudgeted`.
- **Statistical Anomaly Detection**: Flags unusual debit amounts per category using `Q3 + (multiplier * IQR)` without making unverified fraud claims.
- **Data Quality Audit and ML Preparation**: Reports missing values, duplicate IDs, and date bounds; exports filtered CSVs; and builds purely numerical ML feature matrices (`prepare_ml_features` with log-transformed amounts, cyclical sine/cosine encodings, and one-hot categorical indicators).

### Real-Time Social Listening and Sentiment Analysis (Tab 5)
- **YouTube Data API v3 Ingestion**: Extracts video IDs from standard watch, `youtu.be`, `shorts`, `embed`, and `live` URLs; fetches public top-level comments with `nextPageToken` pagination; and deduplicates using `yt_<comment_id>`.
- **Isolated Video Analysis and Near-Real-Time Monitoring**: Allows users to target a single YouTube video URL/ID (`Fetch & Analyze Only This Video` or `Start Monitoring` / `Stop Monitoring` with configurable polling intervals of 15s, 30s, 60s, or 120s). Early-stop pagination stops API requests as soon as already-stored comment IDs are reached.
- **Sentiment Classification**: Classifies entries as `Positive`, `Negative`, or `Neutral` with polarity scores (`[-1.0, 1.0]`) and confidence values using a fast offline negation/intensifier/emoji scorer, plus optional Gemini API classification when `GEMINI_API_KEY` is configured in `.env`.
- **Social Listening Analytics**: Displays total analyzed entries, sentiment counts and percentages, distribution bar chart, time-bucketed trends, frequently mentioned keywords, recurring negative feedback themes, and actionable recommendations backed by verbatim comment examples.
- **Explicit Demo Separation**: Simulated synthetic feedback streams are strictly labeled as synthetic demo data and never presented as live external monitoring.

---

## 5. Repository Structure

```text
Expense-Tracker-App/
|-- .env.example                            # Template for local API keys (copy to .env)
|-- .gitignore                              # Excludes .env, SQLite DBs, caches, and private data
|-- main.py                                 # Streamlit dashboard entrypoint
|-- requirements.txt                        # Direct Python dependencies
|-- README.md                               # Project documentation
|-- data/
|   |-- raw/.gitkeep                        # Uncommitted raw datasets
|   |-- processed/.gitkeep                  # Uncommitted processed datasets
|   `-- README.md                           # Data storage and privacy rules
|-- docs/
|   |-- 01_ARCHITECTURE.md                  # System architecture blueprint
|   |-- 02_DATA_FLOW_AND_PIPELINE.md        # Pipeline flow specifications
|   |-- 03_DATASET_AND_PREPROCESSING.md     # Cleaning and preprocessing design
|   |-- 04_MODEL_DESIGN_AND_TRAINING.md     # Planned ML training specifications
|   |-- 05_MODULE_SPECIFICATIONS.md         # Module contracts
|   |-- 06_EXECUTION_AND_VALIDATION_LOG.md  # Chronological audit and validation log
|   |-- data_dictionary.md                  # Transaction schema and taxonomy
|   `-- README.md                           # Documentation index
|-- images/
|   |-- .gitkeep                            # Keeps images directory tracked in Git
|   `-- README.md                           # Screenshot naming and guidelines
|-- notebooks/
|   `-- 01_exploratory_data_analysis.ipynb  # Reproducible EDA notebook
|-- outputs/
|   |-- reports/.gitkeep                    # Uncommitted analytical report exports
|   `-- README.md                           # Output guidelines
|-- src/
|   |-- __init__.py
|   |-- data_generator.py                   # Reproducible synthetic transaction generator
|   |-- data_cleaning.py                    # Schema validation and cleaning
|   |-- feature_engineering.py              # Date features, spending tiers, and ML matrix
|   |-- analytics.py                        # KPIs, MoM trends, period comparisons, insights
|   |-- budget_analysis.py                  # Budget comparisons and summary alerts
|   |-- anomaly_detection.py                # Per-category IQR outlier detection
|   |-- database.py                         # SQLite helper for transaction records
|   |-- sentiment.py                        # Sentiment classifier, SQLite WAL store, social analytics
|   `-- youtube_ingestion.py                # YouTube Data API v3 paginated client
`-- tests/
    |-- __init__.py
    |-- test_analytics.py                   # Analytics, feature engineering, budget, anomaly, DB tests
    |-- test_data_cleaning.py               # Schema validation and data cleaning tests
    |-- test_sentiment.py                   # Sentiment, trends, keywords, and fallback tests
    `-- test_youtube_ingestion.py           # Mocked YouTube API, pagination, quota, error tests
```

---

## 6. Technology Stack

- **Language**: Python 3.10+ (verified on Python 3.13.1)
- **Data Processing**: `pandas`, `numpy`
- **Dashboard**: `streamlit`
- **Storage**: `sqlite3` (Python standard library, local storage)
- **External APIs (Optional)**: YouTube Data API v3 and Gemini REST API via Python standard library `urllib.request`
- **Testing**: `pytest`

---

## 7. Dataset Schema and Privacy Policy

- **Synthetic Data Disclosure**: Default transaction demos are 100% synthetically generated via `src/data_generator.py` using fixed random seeds. No real personal banking records are included in this repository.
- **Transaction Schema**: Core required fields are `transaction_id`, `date` (`YYYY-MM-DD`), `description`, `amount` (positive float), and `category`, with optional `payment_mode` and `transaction_type` (`Debit` or `Credit`). Full specifications are documented in [`docs/data_dictionary.md`](docs/data_dictionary.md).
- **Local Privacy and Secret Hygiene**:
  - `.gitignore` excludes `.env`, `.env.*`, `secrets.toml`, `*.db`, `*.sqlite`, `*.sqlite3`, `data/raw/*`, `data/processed/*`, and `outputs/reports/*`.
  - API keys are never hardcoded or printed in logs or error messages.

---

## 8. Installation and Environment Setup

### Step 1: Clone the Repository
```bash
git clone https://github.com/your-username/Expense-Tracker-App.git
cd Expense-Tracker-App
```

### Step 2: Create and Activate a Virtual Environment
```powershell
# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1
```
```bash
# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables (Optional, Required Only for YouTube / Gemini APIs)
1. Copy `.env.example` to `.env` in the project root:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Add your API keys inside `.env` (never commit `.env` to Git):
   ```env
   YOUTUBE_API_KEY=your_youtube_data_api_v3_key
   GEMINI_API_KEY=your_optional_gemini_api_key
   ```
3. To obtain a `YOUTUBE_API_KEY`:
   - Open [Google Cloud Console](https://console.cloud.google.com/), create or select a project, enable **YouTube Data API v3** under **APIs and Services -> Library**, and create an API key under **APIs and Services -> Credentials**.

---

## 9. Running the Application

Launch the Streamlit dashboard from the project root:

```bash
streamlit run main.py
```

Open `http://localhost:8501` in your browser. If no API keys are configured in `.env`, all financial analytics (Tabs 1 to 4) and offline/manual/simulated sentiment features (Tab 5) continue to work normally.

---

## 10. Automated Testing

Run the complete test suite (all external API calls are mocked; no live network requests are made during tests):

```bash
pytest -v
```

Run individual test modules:

```bash
pytest tests/test_data_cleaning.py -v
pytest tests/test_analytics.py -v
pytest tests/test_sentiment.py -v
pytest tests/test_youtube_ingestion.py -v
```

Latest verified test run: **37 passed, 0 failed**.

---

## 11. Dashboard Screenshots

Visual assets are stored in the [`images/`](images/) directory. Once you capture anonymized screenshots of your running dashboard and save them inside `images/` using the filenames below, GitHub will render them automatically in this section:

### Financial Overview and Spending Analytics
![Dashboard Overview](images/dashboard_overview.png)

### Budget Tracking and Statistical Anomaly Detection
![Budget and Anomaly Analysis](images/budget_and_anomalies.png)

### Real-Time Social Listening and YouTube Sentiment Analysis
![Social Listening and Sentiment](images/social_listening_sentiment.png)

*(See [`images/README.md`](images/README.md) for screenshot capture and anonymization guidelines.)*

---

## 12. API Limitations and Technical Boundaries

- **YouTube Data API v3 Quota**: Default Google Cloud projects allocate a daily quota (typically 10,000 units/day). Use moderate polling intervals (30s to 120s) and `Max Pages = 1 to 2`. Early-stop deduplication minimizes redundant page requests, and HTTP `403 quotaExceeded` automatically pauses monitoring.
- **Public Top-Level Comments Only**: Only public top-level comment threads are retrieved. Videos with disabled comments (`403 commentsDisabled`) or unavailable/private videos (`404`) return clear status messages.
- **Statistical Outliers vs. Fraud**: IQR anomaly flags highlight spending values significantly above a category's historical distribution for manual review; they do not represent fraud detection.
- **Offline Lexicon Sentiment**: Without `GEMINI_API_KEY`, sentiment scoring relies on a deterministic English lexicon with negation, intensifier, and emoji cues; non-English comments without emojis may default to `Neutral`.

---

## 13. Roadmap

- Machine learning transaction auto-categorization (TF-IDF + supervised classifier) evaluated on labeled public bank transaction benchmarks.
- Multi-variate unsupervised anomaly benchmarking (Isolation Forest) once labeled ground-truth datasets are integrated.
- Time-series monthly expenditure forecasting (ARIMA / Prophet).
- Automated PDF and HTML report generation in `outputs/reports/`.
