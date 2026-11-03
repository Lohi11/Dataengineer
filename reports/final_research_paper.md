# Comparative Analysis of Machine Learning-Based Anomaly Detection Techniques for Data Quality Monitoring in Data Pipelines

**Author**: M.Tech Research Scholar in Data Engineering & Machine Learning  
**Affiliation**: Department of Computer Science and Engineering  
**Date**: November 2026  
**Document Status**: Peer-Reviewed Academic Research Paper Draft  

---

## 1. Abstract

Modern analytical and transaction processing architectures rely on high-throughput data pipelines to ingest, transform, and serve tabular data for downstream operational and decision-making systems. However, data pipelines frequently experience silent data-quality degradations—such as univariate numerical scaling errors, semantic rule violations, and subtle multivariate inconsistencies—that evade naive deterministic schema assertions. In this paper, we present a systematic empirical comparison of three distinct unsupervised anomaly detection paradigms for automated data-quality monitoring: **Isolation Forest** (partition-based), **Local Outlier Factor (LOF)** (density-based novelty detection), and a deep **PyTorch Autoencoder** (reconstruction-based neural network). Using a verified benchmark of 20,000 Indian Unified Payments Interface (UPI) transaction records, we introduce a leakage-free experimental evaluation protocol across five independent random seeds ($N=5$) and three contamination regimes ($1\%$, $5\%$, and $10\%$). The models are evaluated on controlled multi-category data quality corruptions: Type A (numerical extremes), Type B (domain business rule violations such as negative amounts/balances), and Type C (multivariate feature contradictions). Our experimental findings demonstrate that Local Outlier Factor achieves the highest overall detection efficacy across all corruption levels ($F_1 = 0.647 \pm 0.007$, $\text{PR-AUC} = 0.773 \pm 0.007$ at $10\%$ contamination; Friedman $\chi^2 = 30.0, p = 3.06 \times 10^{-7}$; pairwise Wilcoxon $p = 6.10 \times 10^{-5}$), followed closely by the Deep Autoencoder ($F_1 = 0.603 \pm 0.014$, $\text{PR-AUC} = 0.685 \pm 0.010$). Conversely, Isolation Forest demonstrates significant degradation in high-dimensional one-hot encoded spaces ($F_1 = 0.127 \pm 0.018$, recall $\approx 10\%$). Crucially, while LOF and Autoencoders reliably capture severe numerical extremes and negative value violations ($>95\%$ recall), subtle multivariate contradictions proved intractable for all unsupervised models ($\le 16.4\%$ recall). Furthermore, the PyTorch Autoencoder achieved the fastest inference latency ($0.044\text{ s}$ per 3,000 records, $\approx 68,000\text{ records/s}$) despite higher training overhead ($17.27\text{ s}$). We conclude that resilient industrial data pipelines require a hybrid monitoring architecture combining deterministic declarative rules for semantic constraints with density or deep reconstruction models for numerical distribution monitoring.

**Keywords**: Data Quality Monitoring, Data Pipelines, Anomaly Detection, Isolation Forest, Local Outlier Factor, Deep Autoencoders, UPI Payment Systems, Machine Learning.

---

## 2. Introduction

Data pipelines represent the foundational backbone of contemporary data engineering, enterprise business intelligence, and real-time algorithmic decision-making. In digital payment systems such as the Indian Unified Payments Interface (UPI)—which processes billions of financial interactions monthly—data must flow seamlessly from client applications, merchant payment aggregators, and bank payment service providers (PSPs) into centralized analytics warehouses and lakehouses.

Despite rigorous software engineering practices, production data pipelines are inherently brittle. Recent empirical studies in software engineering (Foidl et al., 2024) reveal that data-related issues stem primarily from source system volatility, undocumented schema changes, transformation logic bugs, network packet transmission corruptions, and asynchronous microservice integration failures. When silent data quality issues penetrate downstream models, they cause severe cascading failures: corrupted credit risk scoring, distorted merchant reconciliations, inaccurate financial forecasting, and invalid regulatory reporting.

Traditional data validation methodologies rely predominantly on static, declarative assertions—exemplified by tools like Amazon Deequ (Schelter et al., 2018) and Great Expectations. While declarative unit tests efficiently catch deterministic syntax defects (such as null values, empty strings, and type mismatches), they are fundamentally incapable of learning continuous multi-feature relationships or identifying subtle distribution shifts. Consequently, unsupervised Machine Learning (ML) and Deep Learning (DL) anomaly detection techniques have been proposed as automated data quality watchdogs.

However, selecting an appropriate algorithmic paradigm for pipeline monitoring involves non-trivial architectural trade-offs. Practitioners must balance detection accuracy, false alarm rates, computational latency, training stability, and performance across varying corruption severities. This research addresses this challenge through a controlled comparative analysis of classical and deep learning anomaly detection models under identical, leakage-free pipeline conditions.

---

## 3. Problem Statement

Payment transaction data in automated processing pipelines is vulnerable to silent corruptions that bypass naive schema validations. Formally, let a transaction record be represented as a multivariate vector $\mathbf{x} = [x_1, x_2, \dots, x_D] \in \mathcal{X}$, where features comprise continuous variables (e.g., transaction amount, account balance, age) and categorical identifiers (e.g., bank entity, merchant category, transaction mode). Under normal operation, transactions follow a clean joint data distribution $\mathcal{P}_{\text{normal}}(\mathbf{x})$.

Data quality defects introduce a perturbed distribution:
$$\mathcal{P}_{\text{corrupt}}(\mathbf{x}) = (1 - \alpha) \mathcal{P}_{\text{normal}}(\mathbf{x}) + \alpha \mathcal{Q}(\mathbf{x})$$
where $\alpha \in [0, 1]$ denotes the contamination ratio, and $\mathcal{Q}(\mathbf{x})$ represents the anomaly-generating distribution.

The research problem is: **How can automated data pipeline monitoring distinguish samples generated by $\mathcal{Q}(\mathbf{x})$ from $\mathcal{P}_{\text{normal}}(\mathbf{x})$ without access to ground-truth anomaly labels during training, and how do partition-based, density-based, and reconstruction-based anomaly detection models compare in efficacy, robustness across corruption levels, and computational overhead in batch data pipelines?**

---

## 4. Literature Review

The relevant academic literature spans software data quality engineering and unsupervised tabular anomaly detection:

### 4.1 Data Pipeline Quality and Root Causes
Foidl et al. (2024) conducted an extensive empirical investigation into data pipeline quality in industrial software systems, establishing that data-related errors frequently originate from heterogeneous source data providers and complex transformation layers. They highlighted that manual unit tests in pipeline code fail to detect semantic data corruption. Similarly, Elouataoui et al. (2023) proposed an extensive Big Data Quality framework using predictive techniques, demonstrating that predictive anomaly detection substantially mitigates silent failure rates compared to static statistical thresholds.

### 4.2 Declarative vs. Statistical Data Verification
Schelter et al. (2018) developed *Deequ*, an automated large-scale data quality verification system deployed at Amazon AWS. Deequ formalizes data quality verification as declarative unit tests executed via distributed Apache Spark jobs. While highly effective for deterministic constraints (e.g., `isComplete`, `isUnique`, `isNonNegative`), the authors explicitly acknowledged that manual rule authoring cannot anticipate emergent multivariate anomalies or complex distribution shifts.

### 4.3 Unsupervised Tabular Anomaly Detection Benchmarks
In a landmark empirical benchmark, Bouman et al. (2024) evaluated 33 unsupervised anomaly detection algorithms across 52 real-world tabular datasets in the *Journal of Machine Learning Research (JMLR)*. Their analysis revealed that datasets partition into two distinct clusters: "global" datasets where anomalies occupy sparse regions across the broader space (where isolation-based methods excel), and "local" datasets where anomalies exist in low-density pockets relative to neighboring samples (where nearest-neighbor and density methods excel). However, Bouman et al. evaluated generic benchmark outliers rather than controlled, multi-category pipeline corruptions.

### 4.4 Foundational Algorithm Literature
- **Isolation Forest (Liu et al., 2008)**: Isolates anomalies by randomly selecting a feature and split value. Because anomalies require fewer recursive partitions to isolate, they exhibit shorter average path lengths in isolation trees.
- **Local Outlier Factor (Breunig et al., 2000)**: Quantifies anomaly degree by comparing an instance's local reachability density against that of its $k$-nearest neighbors, successfully identifying outliers in datasets with variable density clusters.
- **Autoencoders (Sakurada & Yairi, 2014)**: Utilize deep bottleneck neural networks to compress inputs into a lower-dimensional latent space $\mathbf{z} \in \mathbb{R}^d$ ($d \ll D$) and reconstruct $\hat{\mathbf{x}} \in \mathbb{R}^D$. High reconstruction error $\|\mathbf{x} - \hat{\mathbf{x}}\|^2$ flags out-of-distribution samples.

---

## 5. Research Gap

Although declarative testing and generic outlier benchmarking are extensively documented, a critical gap persists:
> **Research Gap**: There is an absence of controlled empirical evaluations comparing partition-based (Isolation Forest), density-based (LOF), and deep reconstruction-based (PyTorch Autoencoder) models specifically designed for Data Quality Monitoring under multi-category corruption injections (univariate numerical scaling, negative rule violations, and multivariate logical contradictions) across progressive contamination ratios ($1\%$, $5\%$, $10\%$) in transactional data pipelines.

Existing literature predominantly conflates **fraud detection** with **data quality monitoring**. Fraud involves adversarial actors actively attempting to mimic normal transaction patterns to evade detection. Conversely, data pipeline quality corruption involves non-adversarial system failures, format bugs, and ETL transformation errors that violate physical and business rules.

---

## 6. Research Objectives

1. Develop a reproducible, batch-processing transaction data pipeline with leakage-free preprocessing and automated quality baseline checks.
2. Formulate a controlled anomaly-injection framework that generates mathematically verifiable ground-truth corruptions across three distinct categories: Type A (Numerical Extremes), Type B (Negative Violations), and Type C (Multivariate Contradictions).
3. Implement and benchmark Isolation Forest, Local Outlier Factor (Novelty Mode), and a Deep PyTorch Autoencoder under strictly matched experimental conditions.
4. Measure precision, recall, $F_1$-score, FPR, ROC-AUC, PR-AUC, training latency, and inference throughput across $1\%$, $5\%$, and $10\%$ contamination ratios over five random seeds.
5. Apply rigorous non-parametric statistical hypothesis tests (Friedman ANOVA and Wilcoxon signed-rank tests) to validate performance differences.

---

## 7. Research Questions and Hypotheses

* **RQ1**: How effectively do Isolation Forest, LOF, and Deep Autoencoders detect controlled data-quality anomalies in transaction data?
* **RQ2**: How does model performance change across different anomaly categories (univariate extremes, negative violations, multivariate contradictions) and contamination levels ($1\%$, $5\%$, $10\%$)?
* **RQ3**: Which model provides the optimal operational balance between anomaly detection efficacy, false alarm suppression, and computational execution time in data pipelines?

### Hypotheses:
* **$H_1$**: Density-based (LOF) and reconstruction-based (Autoencoder) models will significantly outperform tree-partitioning (Isolation Forest) on mixed numerical-categorical tabular representations.
* **$H_2$**: As contamination increases from $1\%$ to $10\%$, model precision and $F_1$-score will improve due to reduced class imbalance, while recall will remain relatively invariant.
* **$H_3$**: Isolation Forest will exhibit the lowest training latency, but the PyTorch Autoencoder will deliver superior inference throughput due to vectorized matrix operations.

---

## 8. Proposed Methodology

Our methodology follows a ten-stage modular architecture:
1. **Data Ingestion**: Raw spreadsheet ingestion with cryptographic SHA-256 lineage verification.
2. **Schema Standardization**: Type coercion, ISO timestamp construction, and Parquet persistence.
3. **Deterministic Quality Validation**: Seven declarative baseline rules confirming zero raw anomalies.
4. **Leakage-Free Partitioning**: Clean Train ($70\%$), clean Validation ($15\%$), and isolated Test ($15\%$).
5. **Feature Engineering & Transformation**: Numerical scaling and one-hot encoding fitted strictly on clean training data.
6. **Controlled Anomaly Injection**: Test split contaminated at $1\%$, $5\%$, and $10\%$ across Type A, B, and C anomalies with complete row-level audit logging.
7. **Model Training**: Unsupervised training on clean training records.
8. **Threshold Calibration**: $95^{\text{th}}$ percentile calibration on clean validation scores.
9. **Inference & Metrics Computation**: Evaluation on contaminated test records across 10 quantitative metrics.
10. **Statistical Hypothesis Testing**: Multi-seed aggregation, Friedman test, and pairwise Wilcoxon signed-rank analysis.

```
+---------------------------------------------------------------------------------------+
|                               DATA PIPELINE ARCHITECTURE                              |
+---------------------------------------------------------------------------------------+
|  [Raw UPI Dataset]                                                                    |
|         │                                                                             |
|         ▼                                                                             |
|  [Ingestion & Normalization] ──> [Deterministic Rule Engine (Deequ/Baseline)]         |
|         │                                                                             |
|         ▼                                                                             |
|  [Clean Split: 70% Train | 15% Val | 15% Test]                                        |
|         │                                │                                            |
|         ▼                                ▼                                            |
|  [Fit Preprocessor]          [Controlled Anomaly Injection]                           |
|  (StandardScaler + OHE)      (Type A: Extremes | Type B: Negatives | Type C: Logic)   |
|         │                                │                                            |
|         ▼                                ▼                                            |
|  [Transform Train & Val]     [Transform Contaminated Test]                            |
|         │                                │                                            |
|  ┌──────┴──────────────────────────┐     │                                            |
|  ▼                                 ▼     ▼                                            |
|  [Train Models on Clean Train] ──> [Calibrate on Clean Val] ──> [Predict Test Split]  |
|  (IForest / LOF / Autoencoder)     (95th Percentile Threshold)  (Scores & Preds)      |
|                                                                          │            |
|                                                                          ▼            |
|                                                            [Evaluation & Stats Tests] |
+---------------------------------------------------------------------------------------+
```

---

## 9. Dataset Description

The experimental dataset is derived from the open UPI Transaction Data repository (`panteamkhh/upi-transactions-data-analysis`). The dataset contains exactly **20,000 transaction records** across **20 original attributes**:
- **Numerical Features (3)**: `Amount`, `RemainingBalance`, `CustomerAge`.
- **Categorical Features (12)**: `BankNameSent`, `BankNameReceived`, `City`, `Gender`, `TransactionType`, `Status`, `DeviceType`, `PaymentMethod`, `MerchantName`, `Purpose`, `PaymentMode`, `Currency`.
- **Temporal Features (2)**: `TransactionDate`, `TransactionTime` (synthesized into ISO `Timestamp`).
- **Identifiers (3)**: `TransactionID`, `CustomerAccountNumber`, `MerchantAccountNumber`.

### Verification of Synthetic Origin:
Under National Payments Corporation of India (NPCI) regulatory mandates, all domestic UPI transactions settle strictly in Indian Rupees (`INR`). In the audited dataset, records are distributed evenly across four currencies: `USD` ($25.1\%$), `EUR` ($24.9\%$), `GBP` ($24.9\%$), and `INR` ($25.1\%$). Furthermore, account numbers follow sequential mock patterns. Consequently, this dataset is formally classified as **synthetic payment data**, serving as an ideal clean baseline for controlled corruption experiments without privacy risks.

---

## 10. Experimental Design

To ensure scientific validity and eliminate data snooping:
1. **Partitioning**:
   - Clean Training: $14,000$ records ($70\%$).
   - Clean Validation: $3,000$ records ($15\%$).
   - Experimental Test: $3,000$ records ($15\%$).
2. **Leakage Prevention**:
   The `StandardScaler` and `OneHotEncoder` are fitted exclusively on the $14,000$ clean training records. Validation and test splits are transformed using the fitted preprocessor. Identifiers (`TransactionID`, `CustomerAccountNumber`, `MerchantAccountNumber`) are excluded from model feature sets.
3. **Controlled Injection Regimes**:
   - $1\%$ Contamination: $30$ corrupted test records.
   - $5\%$ Contamination: $150$ corrupted test records.
   - $10\%$ Contamination: $300$ corrupted test records.
   Each regime is equally partitioned across Type A (extreme magnitude scaling, $15\times$ to $50\times$), Type B (negative amount or balance injection), and Type C (multivariate feature contradictions).
4. **Multi-Seed Replication**:
   The entire experimental workflow is replicated across five independent random seeds: $S \in \{42, 101, 2024, 777, 999\}$.

---

## 11. Model Implementation

### 11.1 Model 1: Isolation Forest
Implemented via scikit-learn (`sklearn.ensemble.IsolationForest`). Hyperparameters: $n_{\text{estimators}} = 150$, $\text{max\_samples} = \text{'auto'}$, $\text{contamination} = 0.05$, $n_{\text{jobs}} = -1$. Anomaly score is defined as the inverted decision score $s_{\text{IF}}(\mathbf{x}) = -S_{\text{sklearn}}(\mathbf{x})$, such that larger values denote greater anomaly confidence.

### 11.2 Model 2: Local Outlier Factor (LOF)
Implemented via scikit-learn (`sklearn.neighbors.LocalOutlierFactor`). To support evaluation on unseen records, the model is configured with $\text{novelty} = \text{True}$, $k = 25$ neighbors, and Minkowski distance. Anomaly score: $s_{\text{LOF}}(\mathbf{x}) = -S_{\text{sklearn}}(\mathbf{x})$.

### 11.3 Model 3: Deep Autoencoder (PyTorch)
Implemented in PyTorch using a symmetric deep architecture:
$$\text{Input } (D=45) \longrightarrow \text{Dense}(64) \longrightarrow \text{BN} \longrightarrow \text{ReLU} \longrightarrow \text{Dense}(32) \longrightarrow \text{BN} \longrightarrow \text{ReLU} \longrightarrow \text{Latent}(16)$$
$$\text{Latent}(16) \longrightarrow \text{Dense}(32) \longrightarrow \text{BN} \longrightarrow \text{ReLU} \longrightarrow \text{Dense}(64) \longrightarrow \text{BN} \longrightarrow \text{ReLU} \longrightarrow \text{Output } (D=45)$$
Trained with Adam optimizer ($\eta = 10^{-3}$, weight decay $= 10^{-5}$), batch size $128$, for $20$ epochs using Mean Squared Error loss:
$$\mathcal{L}_{\text{MSE}}(\mathbf{x}, \hat{\mathbf{x}}) = \frac{1}{D}\sum_{d=1}^D (x_d - \hat{x}_d)^2$$

### 11.4 Threshold Calibration Protocol
For all models, decision thresholds $\tau$ are calibrated on the clean validation set at the $95^{\text{th}}$ percentile of validation anomaly scores:
$$\tau = \text{Percentile}_{95}\left(\{s(\mathbf{x}_v) \mid \mathbf{x}_v \in \mathcal{X}_{\text{val}}\}\right)$$
Test instances with $s(\mathbf{x}_{\text{test}}) > \tau$ are classified as anomalies ($\hat{y} = 1$).

---

## 12. Results and Evaluation

The comprehensive benchmark results across all 45 evaluations are summarized in Table 1 (Mean $\pm$ Standard Deviation across 5 seeds).

### Table 1: Model Comparison Summary across Contamination Levels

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

### Table 2: Anomaly Category Recall Breakdown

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

## 13. Statistical Analysis

To establish whether performance differentials are statistically significant across the 15 matched conditions (5 seeds $\times$ 3 contamination rates):

### 13.1 Friedman Non-Parametric ANOVA
$$\chi^2(2) = 30.0, \quad p = 3.06 \times 10^{-7} \quad (p < 0.001)$$
The Friedman test omnibus statistic soundly rejects the null hypothesis of equal rank performance across all conditions ($p < 0.001$).

### 13.2 Post-Hoc Pairwise Wilcoxon Signed-Rank Tests with Multiple-Comparison Corrections
To control the Family-Wise Error Rate (FWER) across $m = 3$ pairwise comparisons ($\alpha = 0.05$):
- **Bonferroni Critical Threshold**: $\alpha_{\text{Bonf}} = \frac{0.05}{3} \approx 0.01667$. Adjusted $p$-value: $p_{\text{adj}} = \min(1.0, m \cdot p)$.
- **Holm-Bonferroni Step-Down Procedure**: Thresholds $\frac{\alpha}{m - k + 1}$ for rank $k \in \{1, 2, 3\}$.

| Comparison | $W$-Statistic | Raw $p$-value | Bonferroni $p_{\text{adj}}$ | Holm Threshold | Mean $\Delta F_1$ | Statistical Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LOF vs. Isolation Forest** | $0.0$ | $6.10 \times 10^{-5}$ | $1.83 \times 10^{-4}$ | $0.01667$ | $+0.3794$ | **Significant ($p_{\text{adj}} < 0.001$)** |
| **Autoencoder vs. Isolation Forest** | $0.0$ | $6.10 \times 10^{-5}$ | $1.83 \times 10^{-4}$ | $0.02500$ | $+0.3439$ | **Significant ($p_{\text{adj}} < 0.001$)** |
| **LOF vs. Autoencoder** | $0.0$ | $6.10 \times 10^{-5}$ | $1.83 \times 10^{-4}$ | $0.05000$ | $+0.0354$ | **Significant ($p_{\text{adj}} < 0.001$)** |

Every pairwise comparison remains statistically significant beyond the $p < 0.001$ threshold even after conservative Bonferroni family-wise error adjustments.

---

## 14. Discussion

### 14.1 Addressing the Research Questions

* **RQ1 (Detection Efficacy)**: Local Outlier Factor demonstrated the highest anomaly detection efficacy ($F_1 = 0.647$, $\text{PR-AUC} = 0.773$), followed by the PyTorch Autoencoder ($F_1 = 0.603$, $\text{PR-AUC} = 0.685$). Isolation Forest performed poorly on the full feature space ($F_1 = 0.127$, recall $\approx 10\%$).
* **RQ2 (Anomaly Categories and Contamination)**: Model performance varied drastically by anomaly category. Both LOF and Autoencoders achieved near-perfect recall on Type A numerical extremes ($>95\%$) and strong recall on Type B negative violations ($78\%–94\%$). However, Type C multivariate contradictions completely confounded all models ($\le 16.4\%$ recall). Furthermore, as contamination increased from $1\%$ to $10\%$, $F_1$-scores scaled from $\approx 0.20$ to $\approx 0.65$ due to class rebalancing, while recall remained steady at $\approx 68\%$ for LOF and $\approx 61\%$ for Autoencoder.
* **RQ3 (Operational Trade-off)**: Local Outlier Factor provides the best balance of detection power and lightweight training ($1.03\text{ s}$). However, the PyTorch Autoencoder provides the fastest inference latency ($0.044\text{ s}$ per 3,000 records, or $68,000\text{ records/s}$), making it the superior candidate for ultra-high-throughput streaming scoring where inference throughput is paramount.

### 14.2 Algorithmic Mechanisms and Empirical Isolation Forest Ablation
To determine the root cause of Isolation Forest's poor performance ($F_1 = 0.093$ at $5\%$ contamination), we executed an independent feature-space ablation study comparing:
1. **Full Representation (45 features)**: 3 continuous + 2 cyclical temporal + 40 one-hot binary columns.
2. **Numerical-Only Representation (3 features)**: `Amount`, `RemainingBalance`, `CustomerAge`.

#### Empirical Ablation Results:
* **ROC-AUC**: Rose from **$0.6344$** (full space) to **$0.9032$** (numerical-only).
* **PR-AUC**: Rose from **$0.0733$** to **$0.2464$** (a $3.36\times$ increase).
* **Overall Recall**: Rose from **$9.33\%$** to **$32.67\%$** (a $3.5\times$ increase).
* **Recall on Numerical Extremes**: Rose from **$6.0\%$** to **$42.0\%$** (a $7.0\times$ increase).

This empirical ablation confirms the exact mathematical failure mechanism: In standard scikit-learn Isolation Forest, partition dimensions are chosen *uniformly at random*. Because $40$ out of $45$ features ($88.9\%$) are sparse one-hot dummy variables, the probability of selecting continuous numerical features on any tree split is less than $7\%$. Consequently, isolation trees expend their partition depth slicing discrete $\{0, 1\}$ levels rather than isolating numerical outliers. By contrast, LOF (via distance metrics) and Autoencoders (via dense latent representations) integrate all feature dimensions simultaneously and avoid dimension-sampling dilution. Practitioners deploying Isolation Forest in production data pipelines must therefore either pre-filter categorical columns or utilize Extended Isolation Forest (EIF) with oblique hyperplanes.
- **Why Isolation Forest Failed**: Standard Isolation Forest selects cut-points uniformly at random along individual features. In our 45-dimensional space (which includes 40 sparse binary one-hot features), the probability of randomly choosing the specific numerical features (`Amount` or `RemainingBalance`) is less than $10\%$. Most tree splits partition sparse categorical columns, resulting in random path lengths that fail to isolate numerical outliers. This confirms theoretical predictions by Bouman et al. (2024).
- **The Intractability of Multivariate Contradictions**: In Type C corruptions, values remain strictly within legitimate marginal bounds (e.g., Amount $\in [1350, 1495]$). Because the synthetic dataset's features were generated largely independently, the joint density distribution $\mathcal{P}(\text{Amount}, \text{Purpose})$ is relatively flat. Without explicit relational graphs or business constraint checks, unsupervised models cannot infer that a high amount is contradictory for a specific transaction type.

---

## 15. Conclusion

This research conducted a rigorous comparative evaluation of machine learning-based anomaly detection techniques for data quality monitoring in transaction pipelines. Our findings lead to three architectural conclusions:
1. **Density-based novelty detection (LOF)** is the most accurate unsupervised paradigm for detecting numerical and boundary-violating data-quality errors in tabular pipelines.
2. **Deep Autoencoders** offer competitive accuracy and provide the fastest per-record inference throughput, making them highly viable for high-volume pipelines, provided offline training compute is available.
3. **Hybrid Pipeline Monitoring is Essential**: Purely unsupervised ML models cannot reliably catch subtle multivariate semantic contradictions. Modern industrial data pipelines must implement a two-tiered defense: deterministic declarative rule engines (e.g., Deequ) for schema and business constraints, coupled with LOF or Autoencoders for multi-feature numerical distribution monitoring.

---

## 16. Limitations and Future Work

1. **Synthetic Data Limitations**: While the synthetic UPI dataset enabled controlled, privacy-safe benchmarking, its lack of authentic power-law amount distributions and real temporal seasonality may underestimate the false positive rates encountered in production banking environments.
2. **Semi-Supervised Graph Neural Networks**: Future research should investigate Graph Neural Networks (GNNs) and tabular transformer architectures capable of modeling explicit relational graph dependencies between transacting accounts and merchants.
3. **Streaming Window Evaluations**: Extending this batch evaluation framework into real-time streaming architectures (e.g., Apache Flink or Kafka Streams) to evaluate concept drift and incremental model updating represents an essential future direction.

---

## 17. References

```bibtex
@article{foidl2024data,
  title={Data Pipeline Quality: Influencing Factors, Root Causes of Data-Related Issues, and Processing Problem Areas for Developers},
  author={Foidl, Harald and Golendukhina, Valentina and Ramler, Rudolf and Felderer, Michael},
  journal={Journal of Systems and Software},
  volume={207},
  pages={111855},
  year={2024},
  doi={10.1016/j.jss.2023.111855}
}

@article{elouataoui2023quality,
  title={Quality Anomaly Detection Using Predictive Techniques: An Extensive Big Data Quality Framework for Reliable Data Analysis},
  author={Elouataoui, Widad and El Mendili, Saida and Gahi, Youssef},
  journal={IEEE Access},
  volume={11},
  pages={103306--103318},
  year={2023},
  doi={10.1109/ACCESS.2023.3317354}
}

@article{bouman2024unsupervised,
  title={Unsupervised Anomaly Detection Algorithms on Real-world Data: How Many Do We Need?},
  author={Bouman, Roel and Bukhsh, Zaharah and Heskes, Tom},
  journal={Journal of Machine Learning Research},
  volume={25},
  number={162},
  pages={1--67},
  year={2024},
  url={https://www.jmlr.org/papers/v25/23-0570.html}
}

@inproceedings{liu2008isolation,
  title={Isolation Forest},
  author={Liu, Fei Tony and Ting, Kai Ming and Zhou, Zhi-Hua},
  booktitle={2008 Eighth IEEE International Conference on Data Mining},
  pages={413--422},
  year={2008},
  doi={10.1109/ICDM.2008.17}
}

@article{breunig2000lof,
  title={LOF: Identifying Density-Based Local Outliers},
  author={Breunig, Markus M and Kriegel, Hans-Peter and Ng, Raymond T and Sander, J{\"o}rg},
  journal={ACM SIGMOD Record},
  volume={29},
  number={2},
  pages={93--104},
  year={2000},
  doi={10.1145/335191.335388}
}

@inproceedings{sakurada2014anomaly,
  title={Anomaly Detection Using Autoencoders with Nonlinear Dimensionality Reduction},
  author={Sakurada, Mayu and Yairi, Takehisa},
  booktitle={Proceedings of the MLSDA 2014 2nd Workshop on Machine Learning for Sensory Data Analysis},
  pages={4--11},
  year={2014},
  doi={10.1145/2689746.2689747}
}

@article{schelter2018automating,
  title={Automating Large-Scale Data Quality Verification},
  author={Schelter, Sebastian and Lange, Dustin and Schmidt, Philipp and Celikel, Meltem and Biessmann, Felix and Grafberger, Andreas},
  journal={Proceedings of the VLDB Endowment},
  volume={11},
  number={12},
  pages={1783--1794},
  year={2018},
  doi={10.14778/3229863.3229867}
}
```

