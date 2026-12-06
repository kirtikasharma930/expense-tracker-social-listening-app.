# 📊 Data Management & Storage Guidelines

This directory houses transaction datasets used by the **Expense Tracker App**.

---

## Directory Breakdown

* `data/raw/`: Contains original, immutable transaction files (e.g., raw bank CSV exports, user input files, and uncleaned synthetic generation batches).
* `data/processed/`: Contains normalized, cleaned, and feature-engineered datasets that have been processed through `src/data_cleaning.py` and `src/feature_engineering.py`.

---

## 🔒 Data Privacy & Publishing Rules

1. **Zero Real Financial Data in Git**: Under no circumstances should real personal bank statements, account identifiers, credit card details, or identifiable merchant interactions be committed to version control.
2. **Git Tracking Configuration**: All files inside `data/raw/` and `data/processed/` are excluded by default in `.gitignore` (except `.gitkeep` and documentation).
3. **Synthetic Datasets Only**: For demonstrations, automated testing, and portfolio showcases, use the reproducible synthetic transaction generator located at [`src/data_generator.py`](../src/data_generator.py).
4. **Reproducibility**: Any data placed in `data/processed/` must be reproducible by running the ingestion and cleaning scripts on the corresponding raw data.

