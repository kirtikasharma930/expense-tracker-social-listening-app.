# 📈 Outputs & Analytical Reports

This directory stores machine-generated reports, analytical summaries, and exported financial artifacts produced by the Expense Tracker application.

---

## Directory Structure

* `outputs/reports/`: Contains generated analytical reports (CSV, PDF, or HTML summaries of monthly spending, category breakdowns, and detected transaction anomalies).

---

## Retention and Versioning Rules

1. **Automated Generation**: Reports in `outputs/reports/` are dynamically created through `src/analytics.py` and `src/budget_analysis.py`.
2. **Git Tracking**: Generated report outputs are ignored via `.gitignore` to prevent cluttering git history with runtime run artifacts.
3. **Reproducibility**: Any report can be re-generated on demand by executing the analytics pipeline or exporting directly from the Streamlit dashboard.

