"""
audit_statistics.py

Verifies Friedman and Wilcoxon statistical tests with Bonferroni and Holm-Bonferroni corrections.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

def verify_statistical_tests():
    detailed_df = pd.read_csv("results/metrics/detailed_experiment_results.csv")
    
    # Pivot F1-scores across matched conditions (seed, corruption_rate)
    pivoted = detailed_df.pivot_table(
        index=["corruption_rate", "random_seed"],
        columns="model_name",
        values="f1"
    )
    
    print("=" * 70)
    print("STATISTICAL HYPOTHESIS TESTING AUDIT WITH MULTIPLE COMPARISON CORRECTION")
    print("=" * 70)
    print(f"Total matched experimental conditions: {len(pivoted)}")
    print("\nPivoted F1-Score Matrix:")
    print(pivoted.round(4))
    
    # 1. Friedman ANOVA
    models = sorted(pivoted.columns)
    v_ae = pivoted["Autoencoder"].values
    v_if = pivoted["Isolation Forest"].values
    v_lof = pivoted["Local Outlier Factor"].values
    
    f_stat, f_p = stats.friedmanchisquare(v_ae, v_if, v_lof)
    print(f"\n--- Friedman Test ---")
    print(f"Chi-Square: {f_stat:.4f} | p-value: {f_p:.6e}")
    print(f"Significant at alpha=0.001: {f_p < 0.001}")
    
    # 2. Pairwise Wilcoxon with Bonferroni and Holm Corrections
    pairs = [
        ("Autoencoder vs Isolation Forest", v_ae, v_if),
        ("Local Outlier Factor vs Autoencoder", v_lof, v_ae),
        ("Local Outlier Factor vs Isolation Forest", v_lof, v_if),
    ]
    
    m = len(pairs)
    print(f"\n--- Pairwise Wilcoxon Signed-Rank Tests (m={m} tests) ---")
    print(f"Bonferroni Adjusted Significance Threshold: alpha / {m} = {0.05 / m:.5f}")
    
    p_values = []
    for label, v1, v2 in pairs:
        res = stats.wilcoxon(v1, v2)
        mean_diff = np.mean(v1 - v2)
        p_val = res.pvalue
        p_values.append((label, res.statistic, p_val, mean_diff))
    
    # Sort for Holm-Bonferroni
    p_values.sort(key=lambda x: x[2])
    
    for rank, (label, w_stat, p_val, mean_diff) in enumerate(p_values, 1):
        bonf_p = min(1.0, p_val * m)
        holm_alpha = 0.05 / (m - rank + 1)
        is_sig_bonf = bonf_p < 0.05
        is_sig_holm = p_val < holm_alpha
        
        print(f"\nTest {rank}: {label}")
        print(f"  W-Statistic: {w_stat:.1f} | Raw p-value: {p_val:.6e} | Mean Diff: {mean_diff:+.4f}")
        print(f"  Bonferroni Adjusted p-value: {bonf_p:.6e} (Significant: {is_sig_bonf})")
        print(f"  Holm-Bonferroni Threshold: {holm_alpha:.5f} (Significant: {is_sig_holm})")
    
    print("\n" + "=" * 70)

if __name__ == "__main__":
    verify_statistical_tests()

