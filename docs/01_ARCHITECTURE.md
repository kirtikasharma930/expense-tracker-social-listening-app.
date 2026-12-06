# 🏛️ System Architecture

## 1. Overview
The **Expense Tracker App** is an intelligent personal finance platform designed to automate transaction categorization, detect anomalies, forecast budget trajectories, and provide interactive financial analytics using Data Science and Machine Learning.

---

## 2. High-Level Architecture Diagram

```
+---------------------------------------------------------------------------------+
|                               Presentation Layer                                |
|  [ Interactive Dashboard / Streamlit or FastAPI UI / CLI / Web Interface ]      |
+---------------------------------------+-----------------------------------------+
                                        |
                                        v
+---------------------------------------------------------------------------------+
|                               Application Layer                                 |
|  - Transaction Management Service     - Budget & Alerting Engine                |
|  - Analytics & Reporting Engine       - Model Serving Pipeline                  |
+---------------------------------------+-----------------------------------------+
                                        |
                 +----------------------+----------------------+
                 |                                             |
                 v                                             v
+----------------------------------+          +-----------------------------------+
|         Data Science & ML        |          |         Data Access Layer         |
| - Text Preprocessing & Embeddings|          | - Transaction Repository          |
| - Expense Categorizer Model      |          | - Budget & Goals Repository       |
| - Spending Forecaster (Time-Ser.)|          | - SQLite / DuckDB / Parquet / CSV |
| - Anomaly / Outlier Detector     |          | - Feature Store                   |
+----------------------------------+          +-----------------------------------+
```

---

## 3. Core Architectural Layers

### A. Ingestion & Preprocessing Layer
- **Input Channels**: Manual entry, CSV/Excel bank export uploads, receipt text parsing.
- **Normalization**: Date standardization, currency parsing, text canonicalization (removing merchant transaction codes, stop words, regex-based cleaning).

### B. Machine Learning & Inference Layer
- **Auto-Categorizer**: Multi-class text classification model (e.g., TF-IDF + Classifier, DistilBERT, or lightweight embeddings) mapping transaction descriptions (e.g., "UBER *TRIP 123", "STARBUCKS #402") into standard expense categories (Food, Travel, Utilities, Entertainment, Health, Shopping, etc.).
- **Forecaster**: Time-series engine (ARIMA / Prophet / Exponential Smoothing) projecting end-of-month expenditure.
- **Anomaly Detection**: Isolation Forests / Statistical z-score outlier detection for unusual transaction amounts or frequencies.

### C. Storage & Data Persistence Layer
- Local, self-contained persistence using SQLite / DuckDB / Parquet for high performance, local data privacy, and zero-configuration setup.

### D. Presentation & Reporting Layer
- Fast, interactive UI dashboard featuring drill-down visualizations, category distribution, cash-flow trends, and manual override capabilities.

---

## 4. Design Principles
- **Modularity**: Loose coupling between data processing, ML inference, and user interface.
- **Privacy First**: Local execution; sensitive financial records do not leave the host machine.
- **Explainability**: Clear metrics on why a transaction was categorized, along with confidence scores.
- **Extensibility**: Pluggable models allowing seamless upgrades to more complex transformer or neural architectures.

