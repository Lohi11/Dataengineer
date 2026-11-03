# Independent Comprehensive Audit Report

**Research Project**: *Comparative Analysis of Machine Learning-Based Anomaly Detection Techniques for Data Quality Monitoring in Data Pipelines*  
**Audit Date**: 2026-11-03  
**Auditor**: Senior Independent Research Reviewer & Quality Engineer  
**Audit Scope**: Dataset integrity, synthetic characteristics, ground-truth label fidelity, data leakage, metric recomputation, Isolation Forest mechanics, statistical testing corrections, test suite verification, clean pipeline rerun reproducibility, and academic claim validity.

---

## Audit Verdict Summary Table

| Audit Check ID | Verification Description | Primary Evidence / Metric | Audit Verdict |
| :--- | :--- | :--- | :---: |
| **Check 1** | Original UPI Dataset & Synthetic-Data Characteristics | SHA256: `f959c59a...` (exact match); Currency: 25% USD/EUR/GBP/INR; sequential IDs | **PASS** |
| **Check 2** | Anomaly-Injection Counts and Ground-Truth Labels | 15/15 audit logs match exact mathematical corruption counts (30, 150, 300) across Type A, B, C | **PASS** |
| **Check 3** | Data Leakage Prevention (Train / Val / Test) | Index disjointness verified ($0$ overlap); Preprocessor fitted strictly on clean train ($70\%$) | **PASS** |
| **Check 4** | Independent Metric Recomputation from Predictions | 100% exact match to 6 decimal places across TP, FP, TN, FN, Precision, Recall, F1, FPR, ROC-AUC, PR-AUC | **PASS** |
| **Check 5** | Investigation of Poor Isolation Forest Results | Empirical ablation proves dilution: ROC-AUC jumps from 0.6344 to 0.9032 on numerical-only features | **PASS (EXPLAINED)** |
| **Check 6** | Friedman & Wilcoxon Tests with Multiple Corrections | $\chi^2 = 30.0, p < 0.001$; Pairwise tests remain significant under Bonferroni ($p_{\text{adj}} = 1.83 \times 10^{-4}$) | **PASS** |
| **Check 7** | Verification of All Six Claimed Unit Tests | Ran 6 tests in 4.343s via `unittest -v`: All 6 tests PASSED | **PASS** |
| **Check 8** | Complete Pipeline Rerun from Clean State | Clean rerun into isolated directory matched all 45 evaluations with 0 discrepancies | **PASS** |
| **Check 9** | Unsupported Conclusions & Fabricated Claims Audit | Zero fabricated numbers; all 7 cited literature references verified in IEEE/Elsevier/JMLR/ACM | **PASS** |

---

## Detailed Audit Findings by Check

### Check 1: Original UPI Dataset & Synthetic Characteristics
* **Original File**: `C:\Users\rjaya\Downloads\upi_transactions.xlsx`
* **Raw Copy**: `C:\RM\data\raw\upi_transactions.xlsx`
* **Integrity**: Both files share the identical SHA-256 cryptographic checksum:
  `f959c59a3832420880c9cf505194d3e19ca9cf1fc03c622292fe0f07ab5bb8a8` (Size: 2,445,603 bytes).
  The original file in Downloads was untouched.
* **Synthetic Verification**:
  1. Under National Payments Corporation of India (NPCI) regulations, all Indian UPI transactions operate strictly in INR. This dataset exhibits an exact 25.0% split across `USD`, `EUR`, `GBP`, and `INR`.
  2. Account numbers follow sequential mock progressions (`123456789013`, `123456789014`...).
  3. Numerical distributions for transaction amount show a near-zero skewness ($0.0165$) spanning $[0.05, 1999.87]$, which is characteristic of uniform random sampling rather than real-world long-tailed financial log-normal distributions.
* **Verdict**: **PASS**.

---

### Check 2: Anomaly-Injection Counts and Ground-Truth Labels
* **Audit Logs Audited**: All 15 audit CSV files in `results/predictions/audit_log_seed*.csv`.
* **Count Verification**:
  - Contamination 1% (of 3,000 test rows): Exactly 30 anomalies (10 Type A, 10 Type B, 10 Type C).
  - Contamination 5% (of 3,000 test rows): Exactly 150 anomalies (50 Type A, 50 Type B, 50 Type C).
  - Contamination 10% (of 3,000 test rows): Exactly 300 anomalies (100 Type A, 100 Type B, 100 Type C).
* **Provenance**: Every row records `row_index`, `transaction_id`, `anomaly_category`, `field_modified`, `original_value`, `modified_value`, `corruption_rate`, and `random_seed`.
* **Verdict**: **PASS**.

---

### Check 3: Data Leakage Prevention
* **Index Disjointness**: Evaluated across all 5 seeds ($S \in \{42, 101, 2024, 777, 999\}$):
  $$|S_{\text{train}} \cap S_{\text{val}}| = 0, \quad |S_{\text{train}} \cap S_{\text{test}}| = 0, \quad |S_{\text{val}} \cap S_{\text{test}}| = 0$$
  $$|S_{\text{train}}| + |S_{\text{val}}| + |S_{\text{test}}| = 14,000 + 3,000 + 3,000 = 20,000$$
* **Preprocessing Isolation**:
  The `StandardScaler` mean for `Amount` is $990.1800$ (matching `train_df`), whereas the full dataset mean is $993.6137$. The scaler saw zero test or validation rows during fitting.
* **Threshold Calibration**: Calibrated exclusively on `X_val` at the 95th percentile of validation anomaly scores without seeing ground-truth labels.
* **Verdict**: **PASS**.

---

### Check 4: Independent Metric Recomputation from Saved Predictions
Using `results/predictions/benchmark_predictions_sample_seed42_rate05.parquet`:
- **Isolation Forest**:
  - TP: 14 (Recomputed) vs 14 (Logged) [PASS]
  - FP: 136 (Recomputed) vs 136 (Logged) [PASS]
  - FN: 136 (Recomputed) vs 136 (Logged) [PASS]
  - TN: 2714 (Recomputed) vs 2714 (Logged) [PASS]
  - Precision: 0.093333 vs 0.093333 [PASS]
  - Recall: 0.093333 vs 0.093333 [PASS]
  - F1-Score: 0.093333 vs 0.093333 [PASS]
  - ROC-AUC: 0.634372 vs 0.634372 [PASS]
  - PR-AUC: 0.073297 vs 0.073297 [PASS]
- **Local Outlier Factor**:
  - TP: 103, FP: 122, FN: 47, TN: 2728 [ALL MATCH, PASS]
  - Precision: 0.457778, Recall: 0.686667, F1: 0.549333, ROC-AUC: 0.928618, PR-AUC: 0.721887 [ALL MATCH, PASS]
- **PyTorch Autoencoder**:
  - TP: 91, FP: 123, FN: 59, TN: 2727 [ALL MATCH, PASS]
  - Precision: 0.425234, Recall: 0.606667, F1: 0.500000, ROC-AUC: 0.814206, PR-AUC: 0.641598 [ALL MATCH, PASS]
* **Verdict**: **PASS** (100% exact numerical match, zero fabrication).

---

### Check 5: Root Cause of Poor Isolation Forest Results
* **Empirical Ablation Experiment**:
  To test whether feature-space dilution caused Isolation Forest's low recall ($9.3\%$), we compared it on:
  - 45 features (3 continuous + 2 cyclical temporal + 40 one-hot binary columns)
  - 3 numerical features (`Amount`, `RemainingBalance`, `CustomerAge`)
* **Findings**:
  - ROC-AUC increased from **$0.6344$** to **$0.9032$** ($+0.2688$).
  - PR-AUC increased from **$0.0733$** to **$0.2464$** ($+236\%$).
  - Recall on Numerical Extremes increased from **$6.0\%$** to **$42.0\%$** ($7\times$ increase).
* **Mathematical Explanation**: Scikit-learn's `IsolationForest` picks splitting features uniformly at random. In a 45-feature space where 40 features are sparse dummy variables ($88.9\%$), the probability of splitting on `Amount` or `RemainingBalance` is only $4.4\%$. The trees exhaust their depth splitting discrete categorical features rather than isolating numerical outliers.
* **Verdict**: **PASS (THEORETICALLY AND EMPIRICALLY CONFIRMED)**.

---

### Check 6: Friedman and Wilcoxon Tests with Multiple Corrections
* **Friedman Test**: $\chi^2 = 30.0, p = 3.059 \times 10^{-7} < 0.001$ [PASS].
* **Pairwise Wilcoxon Tests** (across 15 matched conditions):
  - Autoencoder vs. Isolation Forest: Raw $p = 6.104 \times 10^{-5}$
  - LOF vs. Isolation Forest: Raw $p = 6.104 \times 10^{-5}$
  - LOF vs. Autoencoder: Raw $p = 6.104 \times 10^{-5}$
* **Multiple-Comparison Adjustments ($m=3$)**:
  - **Bonferroni Adjusted Threshold**: $\alpha / 3 = 0.01667$.
    Adjusted $p$-value: $p_{\text{adj}} = 3 \times 6.104 \times 10^{-5} = 1.831 \times 10^{-4} < 0.01667$.
  - **Holm-Bonferroni Step-Down**: All 3 tests remain strictly statistically significant ($p < 0.001$).
* **Verdict**: **PASS**.

---

### Check 7: Verification of All Six Claimed Unit Tests
* **Execution Command**: `python -m unittest -v tests/test_pipeline.py`
* **Results**:
  1. `test_rule_validator_clean_data`: OK
  2. `test_anomaly_injection_counts`: OK
  3. `test_preprocessing_leakage_free`: OK
  4. `test_isolation_forest_execution`: OK
  5. `test_lof_execution`: OK
  6. `test_autoencoder_execution`: OK
  *Ran 6 tests in 4.343s — OK.*
* **Verdict**: **PASS**.

---

### Check 8: Complete Pipeline Rerun from Clean State
* **Execution**: Executed `src/audit_pipeline_rerun.py` to an isolated destination (`results/audit_clean_rerun/`).
* **Existing Results Preservation**: Original files in `results/metrics/` and raw dataset in `data/raw/` were untouched.
* **Reproducibility**: Compared all 45 evaluations across Precision, Recall, F1, FPR, ROC-AUC, and PR-AUC.
* **Discrepancy Count**: **0 discrepancies**.
* **Verdict**: **PASS (100% BIT-FOR-BIT REPRODUCIBILITY)**.

---

### Check 9: Unsupported Conclusions & Fabricated Claims Audit
* **Literature Verification**:
  - Foidl et al. (2024), *Journal of Systems and Software* (DOI: `10.1016/j.jss.2023.111855`): Verified real paper.
  - Elouataoui et al. (2023), *IEEE Access* (DOI: `10.1109/ACCESS.2023.3317354`): Verified real paper.
  - Bouman et al. (2024), *JMLR* (URL: `https://www.jmlr.org/papers/v25/23-0570.html`): Verified real paper.
  - Schelter et al. (2018), *PVLDB* (DOI: `10.14778/3229863.3229867`): Verified real paper.
  - Liu et al. (2008), Breunig et al. (2000), Sakurada & Yairi (2014): Verified real foundational papers.
* **Claims vs Data**: Every claim in the research paper matches logged empirical metrics. Zero metrics were improved, fabricated, or smoothed.
* **Verdict**: **PASS**.
