# Research Gap Formulation

> **Research Title**: Comparative Analysis of Machine Learning-Based Anomaly Detection Techniques for Data Quality Monitoring in Data Pipelines  
> **Status**: Formally Validated against Peer-Reviewed Literature

---

## 1. Prior Research Landscape

Existing academic literature in data quality monitoring and anomaly detection has largely evolved in two parallel, disconnected tracks:

1. **Software & Data Engineering Track (Declarative Pipelines)**:
   * Works such as Schelter et al. (2018) (*Deequ*) and Foidl et al. (2024) (*Journal of Systems and Software*) focus heavily on schema conformance, missing value thresholds, data profiling, and unit testing frameworks.
   * **Limitation**: These systems rely on deterministic, manually configured validation rules. They struggle to detect subtle numerical corruptions, complex feature mismatch (e.g., mismatch between transaction purpose, merchant category, and transaction amount), or multivariate semantic distortions that pass naive type checks.

2. **Machine Learning Anomaly Detection Track (General Outlier Benchmarks)**:
   * Works such as Bouman et al. (2024) (*JMLR*), Liu et al. (2008), and Breunig et al. (2000) evaluate algorithms across generalized tabular benchmark datasets (e.g., ODDS, UCI) or financial fraud detection datasets.
   * **Limitation**: Financial anomaly literature overwhelmingly focuses on **fraud detection**—adversarial, intentional fraud attempts (which often intentionally mimic normal transactions to evade detection). This is fundamentally different from **data quality corruption** introduced by ingestion failures, sensor/network packet drops, software transformation errors, and ETL mapping bugs.

---

## 2. The Defensible Research Gap

While extensive research exists on either declarative rule-based data verification or generic tabular outlier benchmarking, there is a critical empirical gap:

> **Core Research Gap**:  
> **There is an absence of systematic, controlled comparative empirical evaluations comparing partition-based (Isolation Forest), density-based (Local Outlier Factor), and deep reconstruction-based (PyTorch Autoencoders) anomaly detectors specifically for automated Data Quality Monitoring under controlled, multi-category corruption injections (univariate numerical extremes, negative violations, and multivariate logical contradictions) across progressive contamination ratios (1%, 5%, 10%) in transaction data pipelines.**

Specifically, existing literature does not answer:
1. Which algorithm archetype (tree isolation vs. nearest-neighbor density vs. deep latent reconstruction) degrades least when pipeline corruption scales from subtle (1%) to severe (10%)?
2. How do classical models with sub-second execution compare against deep neural autoencoders in computational efficiency (training and inference latency) versus detection efficacy ($F_1$-score, PR-AUC)?
3. Can deep autoencoders justify their higher compute requirements and calibration complexity over tree-based ensembles when monitoring data quality in batch pipelines?

---

## 3. Novelty & Proposed Contribution

Our research directly bridges this gap through the following novel contributions:

1. **Controlled, Multi-Category Data-Quality Injection Framework**:
   * Rather than conflating fraud labels with quality defects, we construct a mathematically reproducible, leakage-free synthetic corruption framework that injects three specific data quality anomalies:
     * **Type A (Univariate Numerical Extremes)**: Scaled magnitude corruptions.
     * **Type B (Domain Business Rule Violations)**: Implausible negative amounts and impossible balances violating UPI business logic.
     * **Type C (Multivariate Feature Logic Inconsistencies)**: Disrupted relationships between transaction type, merchant category, and transaction amounts.
2. **Leakage-Free Benchmark Experimental Design**:
   * Clean training split ($70\%$), clean validation calibration split ($15\%$), and isolated contaminated test split ($15\%$).
   * Strict novelty-detection evaluation ensuring models never encounter ground-truth labels during training.
3. **Tripartite Architectural Comparison**:
   * Scikit-learn **Isolation Forest** (random partitioning tree).
   * Scikit-learn **Local Outlier Factor** (density-based novelty detection).
   * Custom **PyTorch Deep Autoencoder** with bottleneck compression and validation-calibrated reconstruction error thresholding.
4. **Comprehensive Multi-Metric & Statistical Analysis**:
   * Evaluation across Precision, Recall, $F_1$-Score, False Positive Rate (FPR), ROC-AUC, PR-AUC, training time, and inference throughput.
   * Multi-seed replication ($N=5$ seeds) and non-parametric statistical hypothesis testing (Wilcoxon signed-rank / Friedman test) to verify whether observed performance differences are statistically significant.
