# Master Presentation & Defense Summary: ML-Based Anomaly Detection for Data Quality Monitoring

**Research Title**: Comparative Analysis of Machine Learning-Based Anomaly Detection Techniques for Data Quality Monitoring in Data Pipelines  
**Audience**: Thesis Committee, Research Review Board, and Senior Data Engineering Teams  
**Date**: November 2026  

---

## Slide 1: Research Context & Motivation
* **The Problem**: High-throughput data pipelines suffer from silent data corruption (numerical distortion, ETL bugs, semantic violations) that bypass basic schema checks.
* **The Stakes**: Corrupted records lead to downstream model degradation, regulatory reporting penalties, and accounting reconciliations failures.
* **The Goal**: Benchmark three distinct unsupervised anomaly detection archetypes—Isolation Forest (tree), Local Outlier Factor (density), and PyTorch Autoencoders (deep reconstruction)—for automated pipeline data quality monitoring.

---

## Slide 2: Research Questions & Core Findings
* **RQ1 (Detection Efficacy)**: Which model detects controlled quality anomalies most accurately?
  * **Answer**: **Local Outlier Factor (LOF)** achieved highest overall performance ($F_1 = 0.647$, $\text{PR-AUC} = 0.773$), followed by the **Autoencoder** ($F_1 = 0.603$, $\text{PR-AUC} = 0.685$). Isolation Forest performed poorly ($F_1 = 0.127$, recall $\approx 10\%$).
* **RQ2 (Anomaly Categories & Corruption Levels)**: How does performance vary across corruption types and contamination ratios?
  * **Answer**: Both LOF and Autoencoders achieved near-perfect recall on **Type A (Numerical Extremes, $>95\%$)** and strong recall on **Type B (Negative Violations, $78\%–96\%$)**. However, **Type C (Multivariate Contradictions)** proved intractable for all unsupervised models ($\le 16.4\%$). As contamination increased from $1\%$ to $10\%$, $F_1$ scaled from $0.20$ to $0.65$ due to class balance.
* **RQ3 (Operational Trade-off)**: What is the optimal architecture for production deployment?
  * **Answer**: While LOF trains fastest ($1.03\text{ s}$), the **PyTorch Autoencoder delivers the fastest per-record inference** ($0.044\text{ s}$ for 3,000 rows, or $\approx 68,000\text{ records/s}$), making it ideal for streaming pipeline inference.

---

## Slide 3: Dataset & Synthetic Integrity Verification
* **Dataset**: 20,000 Indian UPI Transaction records, 20 columns.
* **Empirical Verification of Synthetic Origin**:
  1. Contains foreign currencies (`USD`, `EUR`, `GBP`, `INR`) whereas real NPCI UPI operates exclusively in `INR`.
  2. Account numbers follow sequential dummy sequences (`123456789013...`).
* **Research Justification**: Provides a perfectly clean, complete baseline (0 nulls, 0 duplicates) from which ground-truth corruptions can be introduced under controlled, reproducible conditions.

---

## Slide 4: Controlled Anomaly Injection Framework
* **Leakage-Free Protocol**: Clean Train ($70\%$), Clean Val ($15\%$), Contaminated Test ($15\%$). Preprocessors fit strictly on clean Train.
* **Three Anomaly Archetypes**:
  1. **Type A (Numerical Extreme)**: Scale transaction amount by $15\times$ to $50\times$ ($\approx ₹15,000$ to $₹75,000$).
  2. **Type B (Negative Violation)**: Invert amounts or balances to negative, violating payment domain logic.
  3. **Type C (Multivariate Contradiction)**: Invert relationships between transaction amount, purpose, and balance while preserving univariate range bounds.

---

## Slide 5: Statistical Significance Analysis
* **Friedman Test**:
  $$\chi^2(2) = 30.0, \quad p = 3.06 \times 10^{-7} \quad (p < 0.001)$$
  *Confirms statistically significant performance differences across all 15 matched conditions.*
* **Pairwise Wilcoxon Signed-Rank Tests**:
  * LOF vs. Isolation Forest: $p = 6.10 \times 10^{-5}$ (LOF superior by $+0.379$ $F_1$)
  * Autoencoder vs. Isolation Forest: $p = 6.10 \times 10^{-5}$ (Autoencoder superior by $+0.344$ $F_1$)
  * LOF vs. Autoencoder: $p = 6.10 \times 10^{-5}$ (LOF superior by $+0.035$ $F_1$)

---

## Slide 6: Engineering Recommendations for Production Pipelines
1. **Never rely on Isolation Forest for high-dimensional mixed categorical tabular data**: Random axis-aligned cuts across one-hot encoded columns dilute isolation efficiency.
2. **Deploy Hybrid Two-Tiered Monitoring**:
   * **Tier 1 (Deterministic Rule Engine)**: Enforce schema rules, null checks, format regex, and basic sign constraints (Deequ / Great Expectations) $\rightarrow$ Instantly flags Type B negative violations.
   * **Tier 2 (Machine Learning Detector)**: Deploy LOF for batch pipelines or Deep Autoencoders for streaming pipelines $\rightarrow$ Catches subtle multi-feature continuous distribution anomalies.
