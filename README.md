# Comparative Analysis of Machine Learning-Based Anomaly Detection Techniques for Data Quality Monitoring in Data Pipelines 

[![Python 3.11+](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-ee4c2c.svg)](https://pytorch.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.4+-f89939.svg)](https://scikit-learn.org/)

An end-to-end, reproducible M.Tech research project benchmarking classical and deep learning anomaly detection techniques for automated data quality monitoring in financial payment data pipelines.

---

## 1. Research Overview

* **Title**: Comparative Analysis of Machine Learning-Based Anomaly Detection Techniques for Data Quality Monitoring in Data Pipelines
* **Domain**: Indian UPI Transaction Data (Synthetic Benchmark, 20,000 Records, 20 Features)
* **Core Models**:
  1. **Isolation Forest** (Random Partitioning Trees, Scikit-learn)
  2. **Local Outlier Factor (LOF)** (Density-Based Novelty Detection, Scikit-learn)
  3. **Deep Autoencoder** (Multi-Layer Perceptron Bottleneck Neural Network, PyTorch)
* **Data Quality Anomaly Archetypes**:
  - **Type A**: Numerical Extreme Values ($15\times$ to $50\times$ scale)
  - **Type B**: Domain Business Rule Violations (negative amounts or balances)
  - **Type C**: Multivariate Logical Contradictions (inter-attribute semantic mismatch)
* **Benchmark Scope**: 5 independent random seeds $\times$ 3 contamination regimes (1%, 5%, 10%) = 45 full experimental evaluations.

---

## 2. Key Research Findings

1. **Top Overall Detection Efficacy**: **Local Outlier Factor (LOF)** achieved the highest performance across all contamination levels ($F_1 = 0.647 \pm 0.007$, $\text{PR-AUC} = 0.773 \pm 0.007$ at 10% contamination), outperforming both the Autoencoder and Isolation Forest with extreme statistical significance (Friedman $\chi^2 = 30.0, p < 0.001$; pairwise Wilcoxon $p = 6.10 \times 10^{-5}$).
2. **Deep Autoencoder Efficacy & Throughput**: The PyTorch Autoencoder achieved strong competitive accuracy ($F_1 = 0.603 \pm 0.014$, $\text{PR-AUC} = 0.685 \pm 0.010$) and demonstrated the **fastest inference throughput** ($0.044\text{ s}$ per 3,000 records, $\approx 68,000\text{ records/s}$).
3. **Isolation Forest Limitation**: Random axis-aligned partitioning across 45 one-hot encoded features diluted isolation depth, resulting in poor detection ($F_1 = 0.127$, recall $\approx 10\%$).
4. **The Need for Hybrid Pipelines**: While LOF and Autoencoders reliably captured severe numerical extremes and negative value violations ($>95\%$ recall), subtle multivariate contradictions proved intractable for all unsupervised models ($\le 16.4\%$ recall), proving that production pipelines require **hybrid architectures** combining declarative rule engines (e.g. Deequ) with ML density estimators.

---

## 3. Project Directory Structure

```
upi_data_quality_project/
│
├── configs/
│   └── experiment_config.yaml         # Centralized configuration (seeds, splits, hyperparameters)
│
├── data/
│   ├── raw/
│   │   └── upi_transactions.xlsx      # Original raw dataset (preserved read-only)
│   └── processed/
│       ├── upi_transactions_ingested.parquet  # Normalized ingested dataset
│       └── upi_transactions_ingested.csv
│
├── literature/
│   ├── literature_review.md           # Systematic literature review and comparison matrix
│   ├── research_gap.md                # Defensible research gap formulation
│   └── references.bib                 # Verified BibTeX academic references
│
├── notebooks/
│   ├── 01_dataset_exploration.ipynb   # Exploratory data analysis and audit
│   ├── 02_data_preprocessing.ipynb    # Leakage-free preprocessing demonstration
│   ├── 03_anomaly_injection.ipynb     # Controlled anomaly generation and audit log
│   ├── 04_model_implementation.ipynb  # Model training and threshold calibration
│   └── 05_model_evaluation.ipynb      # Metrics calculation and statistical analysis
│
├── reports/
│   ├── dataset_audit.md               # Rigorous dataset audit and synthetic verification
│   ├── experiment_report.md           # Comprehensive benchmark report with full metrics
│   ├── final_research_paper.md        # Publication-grade academic paper (17 sections)
│   └── presentation_summary.md        # Thesis defense and presentation slides summary
│
├── results/
│   ├── metrics/
│   │   ├── detailed_experiment_results.csv   # All 45 independent evaluation runs
│   │   ├── model_comparison_summary.csv      # Mean +/- std across random seeds
│   │   ├── rule_baseline_verification.csv    # Rule-based validation baseline results
│   │   └── statistical_tests.json            # Friedman & Wilcoxon statistical tests
│   ├── plots/
│   │   ├── perf_by_corruption_level.png      # F1 and PR-AUC curves
│   │   ├── recall_by_anomaly_category.png    # Recall by Type A, B, and C
│   │   ├── efficiency_tradeoff.png           # Pareto latency vs. F1 trade-off
│   │   ├── confusion_matrices_5pct.png       # Confusion matrix heatmaps
│   │   ├── eda_numerical_distributions.png   # EDA distribution plots
│   │   ├── eda_correlation_matrix.png        # Feature correlations
│   │   └── eda_categorical_breakdown.png     # Categorical distributions
│   └── predictions/                          # Audit logs and sample model prediction parquets
│
├── src/
│   ├── data_ingestion.py              # Ingestion, schema normalization, and lineage hashing
│   ├── data_validation.py             # Deterministic rule engine baseline
│   ├── preprocessing.py               # Leakage-free StandardScaler and OneHotEncoder
│   ├── anomaly_injection.py           # Controlled anomaly injection and audit logging
│   ├── isolation_forest.py            # Isolation Forest anomaly detector
│   ├── lof.py                         # Local Outlier Factor (Novelty) anomaly detector
│   ├── autoencoder.py                 # PyTorch Deep Autoencoder detector
│   ├── evaluation.py                  # Metrics suite & non-parametric statistical tests
│   ├── visualisation.py               # Publication-grade plotting module
│   ├── pipeline_runner.py             # Master orchestration pipeline
│   └── generate_notebooks.py          # Script generating reproducible Jupyter notebooks
│
├── tests/
│   └── test_pipeline.py               # Automated unit and integration test suite
│
├── pyproject.toml                     # Python packaging configuration
├── requirements.txt                   # Verified dependency pins
└── README.md                          # Project documentation
```

---

## 4. Installation & Execution

### Prerequisites
* Python 3.11, 3.12, or 3.13 (64-bit)
* Windows, Linux, or macOS

### Step 1: Clone and Set Up Virtual Environment
```bash
git clone https://github.com/your-username/upi-data-quality-anomaly-detection.git
cd upi-data-quality-anomaly-detection

# Create virtual environment
python -m venv .venv

# Activate virtual environment
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Run the Complete Research Benchmark Pipeline
```bash
python -m src.pipeline_runner
```
*This command executes the full automated pipeline:*
1. Ingests raw UPI dataset and persists normalized Parquet records.
2. Runs the deterministic rule-based verification baseline.
3. Fits preprocessors strictly on clean training partitions.
4. Trains Isolation Forest, LOF, and PyTorch Autoencoders across 5 random seeds.
5. Calibrates decision thresholds at the 95th percentile of clean validation scores.
6. Evaluates models on controlled test anomalies at 1%, 5%, and 10% contamination.
7. Performs Friedman ANOVA and pairwise Wilcoxon hypothesis testing.
8. Generates all publication-ready figures and stores metrics in `results/`.

### Step 4: Run the Unit & Integration Test Suite
```bash
python -m unittest tests/test_pipeline.py
```

---

## 5. Summary Results Table

| Contamination Rate | Model | Precision | Recall | $F_1$-Score | FPR | ROC-AUC | PR-AUC | Train Time (s) | Inference Time (s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1%** | **Isolation Forest** | $0.019 \pm 0.006$ | $0.093 \pm 0.028$ | $0.031 \pm 0.010$ | $0.050 \pm 0.002$ | $0.499 \pm 0.019$ | $0.016 \pm 0.003$ | **$0.75\text{ s}$** | $0.064\text{ s}$ |
| | **Local Outlier Factor** | **$0.128 \pm 0.010$** | **$0.693 \pm 0.055$** | **$0.216 \pm 0.012$** | $0.047 \pm 0.002$ | **$0.959 \pm 0.005$** | **$0.652 \pm 0.029$** | $1.03\text{ s}$ | $0.187\text{ s}$ |
| | **Autoencoder** | $0.111 \pm 0.011$ | $0.593 \pm 0.028$ | $0.190 \pm 0.018$ | **$0.048 \pm 0.002$** | $0.932 \pm 0.009$ | $0.556 \pm 0.025$ | $17.27\text{ s}$ | **$0.044\text{ s}$** |
| **5%** | **Isolation Forest** | $0.091 \pm 0.023$ | $0.099 \pm 0.024$ | $0.095 \pm 0.023$ | $0.051 \pm 0.002$ | $0.499 \pm 0.012$ | $0.082 \pm 0.015$ | **$0.75\text{ s}$** | $0.071\text{ s}$ |
| | **Local Outlier Factor** | **$0.430 \pm 0.017$** | **$0.685 \pm 0.016$** | **$0.528 \pm 0.019$** | $0.047 \pm 0.002$ | **$0.957 \pm 0.002$** | **$0.724 \pm 0.007$** | $1.03\text{ s}$ | $0.178\text{ s}$ |
| | **Autoencoder** | $0.406 \pm 0.020$ | $0.620 \pm 0.021$ | $0.491 \pm 0.022$ | **$0.047 \pm 0.002$** | $0.937 \pm 0.005$ | $0.644 \pm 0.016$ | $17.27\text{ s}$ | **$0.056\text{ s}$** |
| **10%** | **Isolation Forest** | $0.175 \pm 0.023$ | $0.100 \pm 0.018$ | $0.127 \pm 0.018$ | $0.052 \pm 0.002$ | $0.505 \pm 0.013$ | $0.156 \pm 0.009$ | **$0.75\text{ s}$** | $0.067\text{ s}$ |
| | **Local Outlier Factor** | **$0.617 \pm 0.008$** | **$0.681 \pm 0.023$** | **$0.647 \pm 0.007$** | $0.047 \pm 0.002$ | **$0.955 \pm 0.002$** | **$0.773 \pm 0.007$** | $1.03\text{ s}$ | $0.170\text{ s}$ |
| | **Autoencoder** | $0.593 \pm 0.017$ | $0.613 \pm 0.015$ | $0.603 \pm 0.014$ | **$0.046 \pm 0.002$** | $0.937 \pm 0.003$ | $0.685 \pm 0.010$ | $17.27\text{ s}$ | **$0.044\text{ s}$** |

---

## 6. Academic Citation

```bibtex
@mastersthesis{upi_data_quality_benchmark_2026,
  author  = {M.Tech Research Scholar},
  title   = {Comparative Analysis of Machine Learning-Based Anomaly Detection Techniques for Data Quality Monitoring in Data Pipelines},
  school  = {Department of Computer Science and Engineering},
  year    = {2026},
  type    = {M.Tech Research Thesis}
}
```

