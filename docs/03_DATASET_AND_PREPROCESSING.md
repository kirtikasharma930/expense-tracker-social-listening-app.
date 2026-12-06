# 📊 Dataset Specifications & Preprocessing Pipeline

## 1. Target Taxonomies & Categories

The classification engine maps transactions to a structured, mutually exclusive hierarchy:

| Category ID | Category Name | Typical Transaction Keywords / Merchants |
| :--- | :--- | :--- |
| `CAT_FOOD` | **Food & Dining** | Restaurants, Cafes, Grocery stores, Food delivery (DoorDash, UberEats, Starbucks, Subway) |
| `CAT_SHOP` | **Shopping** | Retail, Clothing, Electronics, E-commerce (Amazon, Target, Walmart, Zara) |
| `CAT_TRANS` | **Transportation** | Fuel, Public transit, Ride-sharing, Parking, Tolls (Uber, Lyft, Shell, Chevron, MTA) |
| `CAT_UTIL` | **Bills & Utilities** | Electricity, Water, Internet, Mobile network, Subscriptions (Netflix, Spotify, AT&T, ConEd) |
| `CAT_ENT` | **Entertainment** | Movies, Concerts, Games, Sporting events (Cinemark, Steam, Ticketmaster) |
| `CAT_HLTH` | **Health & Wellness** | Pharmacies, Clinics, Dental, Gym memberships (CVS, Walgreens, Planet Fitness) |
| `CAT_TRVL` | **Travel** | Airlines, Hotels, Car rentals, Booking platforms (Delta, Airbnb, Expedia, Marriott) |
| `CAT_INC` | **Income & Salary** | Payroll, Direct deposits, Dividends, Freelance transfers (Employer direct deposit, Wire transfer) |
| `CAT_MISC` | **Miscellaneous / Fees** | Bank service fees, ATM withdrawals, Uncategorized transfers |

---

## 2. Dataset Schema (Data Dictionary)

| Column Name | Data Type | Nullable | Description | Example |
| :--- | :--- | :--- | :--- | :--- |
| `transaction_id` | String / UUID | No | Unique transaction identifier | `txn_9a8f23bc` |
| `date` | Date (YYYY-MM-DD) | No | Date when the transaction occurred | `2026-10-15` |
| `raw_description` | String | No | Original merchant or bank narration | `WM SUPERCENTER #1234 BENTONVILLE AR` |
| `clean_description`| String | No | Sanitized, normalized merchant description | `walmart supercenter` |
| `amount` | Float | No | Transaction value in local currency | `54.20` |
| `transaction_type` | String | No | `DEBIT` or `CREDIT` | `DEBIT` |
| `category` | String | No | Ground truth or confirmed category label | `Shopping` |

---

## 3. Text Preprocessing Pipeline

1. **Lowercasing**: Uniform case representation.
2. **Special Character & Numeric Code Removal**: Strip phone numbers, terminal IDs, reference hashes (`#\d+`, `\b\d{4,}\b`, `\*+`).
3. **Location Stripping**: Remove US state abbreviations or zip codes often appended to merchant descriptions (e.g., `NY`, `CA 94103`).
4. **Tokenization & Stopword Pruning**: Remove noise terms (`inc`, `llc`, `pos`, `debit`, `card purchase`).
5. **Whitespace Normalization**: Strip excess spaces and tabs.

---

## 4. Train / Validation / Test Splitting Protocol

- **Split Ratio**: 70% Train, 15% Validation, 15% Test.
- **Stratification**: Stratified sampling ensures minority classes (e.g., `CAT_HLTH`, `CAT_TRVL`) maintain proportional representation across splits.
- **Leakage Prevention**: Feature scaling and vectorizer vocabularies are strictly fit on the training split and applied via transform to validation/test sets.

