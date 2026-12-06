# 📦 Module Specifications and Software Architecture

## 1. Directory & Package Layout

```
expense-tracker/
├── docs/                             # Dedicated technical documentation hub
│   ├── README.md
│   ├── 01_ARCHITECTURE.md
│   ├── 02_DATA_FLOW_AND_PIPELINE.md
│   ├── 03_DATASET_AND_PREPROCESSING.md
│   ├── 04_MODEL_DESIGN_AND_TRAINING.md
│   ├── 05_MODULE_SPECIFICATIONS.md
│   └── 06_EXECUTION_AND_VALIDATION_LOG.md
│
├── data/                             # Data storage (raw, processed, sample statements)
│   ├── raw/
│   └── processed/
│
├── models/                           # Serialized models, vectorizers, encoders
│
├── src/                              # Core application source code
│   ├── __init__.py
│   ├── config.py                     # Global constants, paths, categories
│   ├── data/                         # Data ingestion, generation, cleaning
│   │   ├── __init__.py
│   │   ├── cleaner.py                # Regex-based text normalization
│   │   ├── generator.py              # Synthetic transaction dataset generator
│   │   └── validator.py              # Pydantic schema validation
│   ├── features/                     # Feature extraction & vectorization
│   │   ├── __init__.py
│   │   └── build_features.py         # TF-IDF, temporal & numeric features
│   ├── models/                       # ML models: training, inference, metrics
│   │   ├── __init__.py
│   │   ├── train.py                  # Model training pipeline
│   │   ├── predict.py                # Inference engine with confidence scoring
│   │   └── evaluate.py               # Performance reports & confusion matrix
│   ├── db/                           # Persistence layer (SQLite)
│   │   ├── __init__.py
│   │   ├── database.py               # DB connection & table management
│   │   └── repository.py             # CRUD operations for transactions
│   ├── analytics/                    # Financial analytics & forecasting
│   │   ├── __init__.py
│   │   ├── aggregations.py           # Monthly burn, category breakdowns
│   │   └── forecaster.py             # Time-series budget projection
│   └── ui/                           # User interface
│       ├── __init__.py
│       └── app.py                    # Streamlit interactive dashboard
│
├── tests/                            # Comprehensive automated tests
│   ├── test_cleaner.py
│   ├── test_features.py
│   ├── test_models.py
│   └── test_db.py
│
├── requirements.txt                  # Python dependencies
└── main.py                           # CLI entrypoint
```

---

## 2. Detailed Module Responsibilities

### `src.config`
- Defines directory paths (`DATA_DIR`, `MODELS_DIR`, `DOCS_DIR`).
- Defines immutable category mappings, confidence thresholds, and default hyper-parameters.

### `src.data.cleaner`
- Implements `TransactionCleaner`:
  - Methods: `clean_description(text: str) -> str`, `normalize_amount(amount: float, txn_type: str) -> float`.
  - Strips noisy tokens, special symbols, merchant IDs, and geographic tags.

### `src.data.validator`
- Pydantic models: `TransactionInput`, `TransactionRecord`, `BatchTransactionRequest`.
- Ensures type enforcement and boundary validation (non-zero amounts, valid date strings).

### `src.features.build_features`
- Implements `FeaturePipeline`:
  - Combines `TfidfVectorizer(ngram_range=(1, 3))` for text with custom feature unions for numerical and date signals.

### `src.models.train`
- `ModelTrainer`:
  - Orchestrates stratified cross-validation, hyperparameter grid search, model fitting, and serialization of artifacts.

### `src.models.predict`
- `TransactionClassifier`:
  - Loads trained artifacts and provides `predict_one(description: str, amount: float) -> PredictionResult`.
  - Produces predicted label and softmax confidence score.

### `src.db.repository`
- `TransactionRepository`:
  - Manages SQLite database interactions: `insert_transaction()`, `insert_batch()`, `get_all_transactions()`, `get_by_date_range()`, `update_category()`.

### `src.analytics.aggregations`
- Provides financial aggregation functions: monthly spending totals, category percentages, day-of-week trends.

