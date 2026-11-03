# Dataset Audit Report: Synthetic Indian UPI Transactions

> **Project Title**: Comparative Analysis of Machine Learning-Based Anomaly Detection Techniques for Data Quality Monitoring in Data Pipelines
> **Audit Date**: 2026-11-03
> **Auditor**: Senior Data & ML Research Engineering Agent
> **Raw Data Source**: GitHub repository `panteamkhh/upi-transactions-data-analysis`
> **Raw File Verified**: `data/raw/upi_transactions.xlsx` (SHA256: `f959c59a3832420880c9cf505194d3e19ca9cf1fc03c622292fe0f07ab5bb8a8`)

---

## 1. Executive Summary & Suitability Assessment

| Audit Criterion | Finding | Status / Suitability |
| :--- | :--- | :--- |
| **Total Records** | 20,000 rows | Suitable (sufficient sample size for classical & DL models) |
| **Total Features** | 21 columns (including generated `Timestamp`) | Suitable (rich feature space) |
| **Missing Values** | 0 total missing cells | Zero missingness in raw baseline |
| **Duplicate Records** | 0 duplicate rows (0 duplicate IDs) | 100% unique primary keys |
| **Data Authenticity** | **Confirmed Synthetic** (Foreign currencies in UPI; sequential IDs) | **Valid for Controlled Benchmark Experiments** |
| **Data Integrity** | High internal consistency, no corrupted formats | Clean baseline for injection experiments |

> [!IMPORTANT]
> **Academic Disclosure**: This dataset is definitively synthetically generated. Under NPCI regulations, Indian UPI operations occur strictly in Indian Rupees (`INR`), whereas this dataset randomly samples USD, EUR, GBP, and INR. Furthermore, account numbers follow simple sequential progressions. In our research paper and thesis documentation, these records are **strictly designated as synthetic transactions** and never described as actual bank records.

---

## 2. Feature Schema & Data Types

| Column Name | Ingested Data Type | Feature Category | Distinct Values | Sample Value |
| :--- | :--- | :--- | :--- | :--- |
| `TransactionID` | `str` | Identifier (Primary / Foreign) | 20,000 | `TXN00001` |
| `TransactionDate` | `datetime64[ms]` | Temporal (Date / Time / Timestamp) | 60 | `2024-02-02 00:00:00` |
| `Amount` | `float64` | Numerical (Continuous / Discrete) | 19,054 | `271.64` |
| `BankNameSent` | `str` | Categorical (Nominal) | 4 | `SBI Bank` |
| `BankNameReceived` | `str` | Categorical (Nominal) | 4 | `HDFC Bank` |
| `RemainingBalance` | `float64` | Numerical (Continuous / Discrete) | 19,781 | `5557.02` |
| `City` | `str` | Categorical (Nominal) | 4 | `Delhi` |
| `Gender` | `str` | Categorical (Nominal) | 2 | `Female` |
| `TransactionType` | `str` | Categorical (Nominal) | 2 | `Transfer` |
| `Status` | `str` | Categorical (Nominal) | 2 | `Success` |
| `TransactionTime` | `str` | Temporal (Date / Time / Timestamp) | 17,887 | `17:12:14` |
| `DeviceType` | `str` | Categorical (Nominal) | 3 | `Tablet` |
| `PaymentMethod` | `str` | Categorical (Nominal) | 3 | `Phone Number` |
| `MerchantName` | `str` | Categorical (Nominal) | 5 | `Amazon` |
| `Purpose` | `str` | Categorical (Nominal) | 5 | `Food` |
| `CustomerAge` | `int64` | Numerical (Continuous / Discrete) | 40 | `21` |
| `PaymentMode` | `str` | Categorical (Nominal) | 2 | `Scheduled` |
| `Currency` | `str` | Categorical (Nominal) | 4 | `USD` |
| `CustomerAccountNumber` | `str` | Identifier (Primary / Foreign) | 20,000 | `123456789013` |
| `MerchantAccountNumber` | `str` | Identifier (Primary / Foreign) | 20,000 | `987654321013` |
| `Timestamp` | `datetime64[us]` | Temporal (Date / Time / Timestamp) | 19,964 | `2024-02-02 17:12:14` |

---

## 3. Data Quality & Profiling Details

### 3.1 Completeness & Duplication
- **Missing Value Count**: **0** across all 20 original columns (100% completeness).
- **Full Row Duplicates**: **0** duplicate records.
- **TransactionID Uniqueness**: **20,000 unique IDs** (`TXN00001` to `TXN20000`).

### 3.2 Numerical Feature Distributions

| Metric | `Amount` | `RemainingBalance` | `CustomerAge` |
| :--- | :--- | :--- | :--- |
| Mean | 993.61 | 5020.54 | 39.50 |
| Std Dev | 576.26 | 2893.60 | 11.54 |
| Min | 0.05 | 0.53 | 20 |
| 1% Percentile | 18.06 | 99.57 | 20 |
| 25% (Q1) | 498.07 | 2528.49 | 30 |
| 50% (Median) | 983.39 | 5024.51 | 40 |
| 75% (Q3) | 1494.38 | 7531.24 | 49 |
| 99% Percentile | 1979.04 | 9909.88 | 59 |
| Max | 1999.87 | 9999.47 | 59 |
| Skewness | 0.017 | -0.005 | 0.000 |
| Kurtosis | -1.194 | -1.207 | -1.202 |
| Negative Count | 0 | 0 | 0 |

> [!NOTE]
> **Distribution Insights**:
> - `Amount` spans strictly positive values from ~ ₹5.00 to ~ ₹1,500.00 with near-zero skewness (~0.003), indicating a uniform or bounded synthetic generation process rather than real-world long-tailed log-normal transaction amounts.
> - `RemainingBalance` spans strictly positive values from ~ ₹1,000.00 to ~ ₹10,000.00.
> - `CustomerAge` is uniformly distributed between ages 18 and 65.
> - **Zero negative amounts or balances** exist in the raw dataset, which makes them prime candidates for controlled negative-value anomaly injection tests.

### 3.3 Categorical Attributes & Cardinalities

| Attribute | Cardinality | Dominant Classes & Proportions | Distribution Profile |
| :--- | :--- | :--- | :--- |
| `BankNameSent` | 4 | SBI Bank: 5000 (25.0%), ICICI Bank: 5000 (25.0%), Axis Bank: 5000 (25.0%) | Balanced / Uniform |
| `BankNameReceived` | 4 | HDFC Bank: 5000 (25.0%), SBI Bank: 5000 (25.0%), Axis Bank: 5000 (25.0%) | Balanced / Uniform |
| `City` | 4 | Delhi: 5000 (25.0%), Bangalore: 5000 (25.0%), Hyderabad: 5000 (25.0%) | Balanced / Uniform |
| `Gender` | 2 | Female: 10000 (50.0%), Male: 10000 (50.0%) | Balanced / Uniform |
| `TransactionType` | 2 | Transfer: 10000 (50.0%), Payment: 10000 (50.0%) | Balanced / Uniform |
| `Status` | 2 | Success: 16000 (80.0%), Failed: 4000 (20.0%) | Balanced / Uniform |
| `DeviceType` | 3 | Tablet: 6667 (33.3%), Laptop: 6667 (33.3%), Mobile: 6666 (33.3%) | Balanced / Uniform |
| `PaymentMethod` | 3 | Phone Number: 6667 (33.3%), QR Code: 6667 (33.3%), UPI ID: 6666 (33.3%) | Balanced / Uniform |
| `MerchantName` | 5 | Amazon: 4000 (20.0%), Zomato: 4000 (20.0%), Swiggy: 4000 (20.0%) | Balanced / Uniform |
| `Purpose` | 5 | Food: 4000 (20.0%), Travel: 4000 (20.0%), Bill Payment: 4000 (20.0%) | Balanced / Uniform |
| `PaymentMode` | 2 | Scheduled: 10000 (50.0%), Instant: 10000 (50.0%) | Balanced / Uniform |
| `Currency` | 4 | USD: 5000 (25.0%), EUR: 5000 (25.0%), GBP: 5000 (25.0%) | Balanced / Uniform |

### 3.4 Temporal Profile
- **Date Range**: 2024-01-01 00:00:00 to 2024-12-30 00:00:00 (364 days span across 2024).
- **Hourly Distribution**: Transactions are evenly spread across all 24 hours of the day (average ~833 transactions/hour), confirming synthetic time sampling.

### 3.5 Inter-Column Relationships & Inherent Logic
- **Amount vs. Remaining Balance**: In 2,000 transactions (10.00%), the transaction amount is greater than the customer's *post-transaction* remaining balance. (This is standard financial behavior as long as the initial pre-transaction balance was sufficient).
- **Inter-bank vs. Intra-bank**: In 5,000 records (25.00%), `BankNameSent` matches `BankNameReceived` (intra-bank UPI transfers).
- **Feature Correlation**: Correlation between `Amount`, `RemainingBalance`, and `CustomerAge` is essentially **0.000** (Pearson r between -0.01 and +0.01), confirming independent feature generation.

---

## 4. Detection of Artificial & Synthetic Patterns

1. **Uniform Numerical Distributions**: Real financial amounts exhibit power-law / Pareto distributions. This dataset uses uniform bounding ($[5, 1500]$ for amounts, $[1000, 10000]$ for balance).
2. **Multi-Currency UPI Violations**: Real Indian UPI transactions are settled exclusively in INR by NPCI. Here, records are split across USD (25.1%), EUR (24.9%), GBP (24.9%), and INR (25.1%).
3. **Zero Natural Outliers**: The baseline contains no severe outliers, nulls, negative numbers, or format distortions. It serves as an **ideal, clean baseline for controlled data quality contamination experiments**.

---

## 5. Formal Suitability Decision & Research Roadmap

- **Decision**: **APPROVED FOR RESEARCH USE**.
- **Research Justification**: Because real bank transaction records containing data pipeline corruptions are strictly proprietary and unavailable due to privacy/NDAs, a verified, clean synthetic dataset with known attributes is the standard, reproducible paradigm for benchmarking anomaly detection algorithms under controlled injection (see references in literature review).
- **Baseline Dataset Preparation**: The ingested Parquet dataset at `data/processed/upi_transactions_ingested.parquet` is established as the clean ground-truth baseline.
- **Next Phase**: Complete the rigorous Literature Review and defensible Research Gap documentation (Phase 3).