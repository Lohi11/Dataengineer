# Experimental Benchmark Report: ML-Based Anomaly Detection for Data Quality Monitoring

> **Title**: Comparative Analysis of Machine Learning-Based Anomaly Detection Techniques for Data Quality Monitoring in Data Pipelines  
> **Status**: Completed Benchmark Across 5 Random Seeds and 3 Contamination Regimes (45 Independent Evaluations)  
> **Date**: 2026-11-03  
> **Dataset**: Synthetic Indian UPI Transactions (20,000 Records, 20 Features)  
> **Author**: Senior Data Engineer & ML Researcher

---

## 1. Executive Summary

This report presents empirical findings from a controlled, leakage-free benchmark comparing three distinct anomaly detection archetypes for automated Data Quality Monitoring in payment pipelines:
1. **Model 1: Isolation Forest** (Classical Partitioning Tree, scikit-learn)
2. **Model 2: Local Outlier Factor (LOF)** (Classical Density-Based Novelty Detector, scikit-learn)
3. **Model 3: Deep Autoencoder** (Deep Reconstruction Neural Network, PyTorch)

Each model was trained exclusively on **clean transaction records** (14,000 samples, 70% split), calibrated using a clean validation partition (3,000 samples, 15% split), and tested on an isolated test partition (3,000 samples, 15% split) subjected to controlled data quality corruptions across **three contamination regimes (1%, 5%, 10%)** and **five random seeds ($N=5$)**.

### Key Benchmark Findings:
1. **Best Overall Detection Efficacy**: **Local Outlier Factor (LOF)** consistently demonstrated the highest detection performance across all contamination levels, achieving an $F_1$-score of **$0.647 \pm 0.007$** and **PR-AUC of $0.773 \pm 0.007$** at 10% contamination, with a statistically significant lead over both the Autoencoder ($p = 6.10 \times 10^{-5}$) and Isolation Forest ($p = 6.10 \times 10^{-5}$).
2. **Deep Autoencoder Strengths & Trade-offs**: The PyTorch Autoencoder achieved competitive detection ($F_1 = 0.603 \pm 0.014$, $\text{PR-AUC} = 0.685 \pm 0.010$ at 10% contamination). While requiring $\approx 17\times$ longer training time on CPU ($17.27\text{s}$ vs. $1.03\text{s}$), it delivered the **fastest inference throughput** ($0.044\text{s}$ for 3,000 records, or $\approx 68,000\text{ records/sec}$).
3. **Isolation Forest Vulnerability in High-Dimensional Categorical Spaces**: Isolation Forest struggled significantly on this tabular dataset ($F_1 = 0.127 \pm 0.018$, Recall $\approx 10\%$). Random axis-aligned partitioning across 45 one-hot encoded columns diluted its isolation path length, proving that standard Isolation Forest without custom feature weighting is ineffective for mixed categorical transaction pipelines.
4. **Category Breakdown Insights**:
   - **Type A (Numerical Extremes)**: Successfully detected by LOF (**98.0%**) and Autoencoder (**97.2%**).
   - **Type B (Negative Value Violations)**: Robustly captured by LOF (**91.2%–96.0%**) and Autoencoder (**68.0%–79.4%**), but missed by Isolation Forest (**$\approx 10\%$**).
   - **Type C (Multivariate Logical Contradictions)**: Proved extremely challenging for all unsupervised models (Recall $10\%–16\%$), demonstrating that unsupervised density/reconstruction models must be augmented with deterministic rule engines (e.g. Deequ/Great Expectations) in production data pipelines.

---

## 2. Experimental Setup & Protocol

| Parameter | Value / Implementation |
| :--- | :--- |
| **Clean Ingestion Baseline** | `data/processed/upi_transactions_ingested.parquet` (20,000 records) |
| **Data Partitioning** | Train: 70% (14,000 rows) \| Validation: 15% (3,000 rows) \| Test: 15% (3,000 rows) |
| **Leakage Prevention** | Scaler & OneHotEncoder fit strictly on clean Train; transformed Val and Test |
| **Contamination Levels** | 1% (30 anomalies), 5% (150 anomalies), 10% (300 anomalies) |
| **Random Seeds** | 42, 101, 2024, 777, 999 (5 independent replications) |
| **Features Encoded** | 3 Numerical + 2 Cyclical Temporal + 12 Categorical $\rightarrow$ **45 encoded features** |
| **Threshold Calibration** | 95th percentile of anomaly scores on clean validation split |
| **Hardware** | Standard x86_64 CPU execution (zero GPU dependency) |

---

## 3. Comprehensive Performance Comparison Table

Values reported as **Mean $\pm$ Standard Deviation** across 5 independent random seeds ($N=5$).

| Contamination Rate | Model | Precision | Recall | $F_1$-Score | FPR | ROC-AUC | PR-AUC | Train Time (s) | Inference Time (s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1%** | **Isolation Forest** | $0.019 \pm 0.006$ | $0.093 \pm 0.028$ | $0.031 \pm 0.010$ | $0.050 \pm 0.002$ | $0.499 \pm 0.019$ | $0.016 \pm 0.003$ | **$0.75 \pm 0.38$** | $0.064 \pm 0.014$ |
| | **Local Outlier Factor** | **$0.128 \pm 0.010$** | **$0.693 \pm 0.055$** | **$0.216 \pm 0.012$** | $0.047 \pm 0.002$ | **$0.959 \pm 0.005$** | **$0.652 \pm 0.029$** | $1.03 \pm 0.49$ | $0.187 \pm 0.038$ |
| | **Autoencoder** | $0.111 \pm 0.011$ | $0.593 \pm 0.028$ | $0.190 \pm 0.018$ | **$0.048 \pm 0.002$** | $0.932 \pm 0.009$ | $0.556 \pm 0.025$ | $17.27 \pm 4.31$ | **$0.044 \pm 0.006$** |
| **5%** | **Isolation Forest** | $0.091 \pm 0.023$ | $0.099 \pm 0.024$ | $0.095 \pm 0.023$ | $0.051 \pm 0.002$ | $0.499 \pm 0.012$ | $0.082 \pm 0.015$ | **$0.75 \pm 0.38$** | $0.071 \pm 0.021$ |
| | **Local Outlier Factor** | **$0.430 \pm 0.017$** | **$0.685 \pm 0.016$** | **$0.528 \pm 0.019$** | $0.047 \pm 0.002$ | **$0.957 \pm 0.002$** | **$0.724 \pm 0.007$** | $1.03 \pm 0.49$ | $0.178 \pm 0.023$ |
| | **Autoencoder** | $0.406 \pm 0.020$ | $0.620 \pm 0.021$ | $0.491 \pm 0.022$ | **$0.047 \pm 0.002$** | $0.937 \pm 0.005$ | $0.644 \pm 0.016$ | $17.27 \pm 4.31$ | **$0.056 \pm 0.022$** |
| **10%** | **Isolation Forest** | $0.175 \pm 0.023$ | $0.100 \pm 0.018$ | $0.127 \pm 0.018$ | $0.052 \pm 0.002$ | $0.505 \pm 0.013$ | $0.156 \pm 0.009$ | **$0.75 \pm 0.38$** | $0.067 \pm 0.018$ |
| | **Local Outlier Factor** | **$0.617 \pm 0.008$** | **$0.681 \pm 0.023$** | **$0.647 \pm 0.007$** | $0.047 \pm 0.002$ | **$0.955 \pm 0.002$** | **$0.773 \pm 0.007$** | $1.03 \pm 0.49$ | $0.170 \pm 0.031$ |
| | **Autoencoder** | $0.593 \pm 0.017$ | $0.613 \pm 0.015$ | $0.603 \pm 0.014$ | **$0.046 \pm 0.002$** | $0.937 \pm 0.003$ | $0.685 \pm 0.010$ | $17.27 \pm 4.31$ | **$0.044 \pm 0.005$** |

---

## 4. Breakdown by Data Quality Anomaly Category

Mean Recall achieved by each model across distinct anomaly categories:

| Contamination | Model | Type A: Numerical Extreme | Type B: Negative Violations | Type C: Multivariate Contradiction |
| :---: | :--- | :---: | :---: | :---: |
| **1%** | **Isolation Forest** | $10.0\%$ | $12.0\%$ | $6.0\%$ |
| | **Local Outlier Factor** | **$100.0\%$** | **$96.0\%$** | **$12.0\%$** |
| | **Autoencoder** | **$100.0\%$** | $68.0\%$ | $10.0\%$ |
| **5%** | **Isolation Forest** | $8.8\%$ | $10.4\%$ | $10.4\%$ |
| | **Local Outlier Factor** | **$98.0\%$** | **$91.2\%$** | **$16.4\%$** |
| | **Autoencoder** | $97.2\%$ | $78.4\%$ | $10.4\%$ |
| **10%** | **Isolation Forest** | $9.8\%$ | $9.6\%$ | $10.6\%$ |
| | **Local Outlier Factor** | **$96.2\%$** | **$94.0\%$** | **$14.2\%$** |
| | **Autoencoder** | $95.6\%$ | $79.4\%$ | $9.0\%$ |

---

## 5. Statistical Hypothesis Testing

To evaluate whether the observed performance differences among the models are statistically significant rather than artifacts of stochastic sampling, we conducted:
1. **Friedman Non-Parametric ANOVA** across all 15 matched conditions (5 seeds $\times$ 3 contamination rates).
2. **Pairwise Wilcoxon Signed-Rank Tests** with zero-difference corrections.

### Statistical Test Results:
* **Friedman Test**:
  $$\chi^2 = 30.0, \quad p = 3.06 \times 10^{-7} \quad (p < 0.001)$$
  *Conclusion*: The difference in $F_1$-score among the three models is **statistically significant at the $\alpha = 0.001$ level**.

* **Pairwise Wilcoxon Signed-Rank Tests**:
  * **Autoencoder vs. Isolation Forest**:
    $$W = 0.0, \quad p = 6.10 \times 10^{-5}, \quad \Delta_{\text{mean}} = +0.344$$
    *Result*: Autoencoder significantly outperforms Isolation Forest ($p < 0.001$).
  * **Local Outlier Factor vs. Autoencoder**:
    $$W = 0.0, \quad p = 6.10 \times 10^{-5}, \quad \Delta_{\text{mean}} = +0.035$$
    *Result*: LOF significantly outperforms Autoencoder ($p < 0.001$).
  * **Local Outlier Factor vs. Isolation Forest**:
    $$W = 0.0, \quad p = 6.10 \times 10^{-5}, \quad \Delta_{\text{mean}} = +0.379$$
    *Result*: LOF significantly outperforms Isolation Forest ($p < 0.001$).

---

## 6. Generated Visualizations

All generated publication plots are stored in `results/plots/`:
1. `perf_by_corruption_level.png`: F1-Score and PR-AUC curves across 1%, 5%, and 10% contamination.
2. `recall_by_anomaly_category.png`: Barplot illustrating recall performance across Type A, Type B, and Type C anomalies.
3. `efficiency_tradeoff.png`: Pareto frontier mapping $F_1$-score against training and inference latency on logarithmic scales.
4. `confusion_matrices_5pct.png`: Representative confusion matrices for all three models at the 5% contamination regime.
