"""
audit_recompute.py

Independently loads saved prediction parquet and recomputes all metrics from scratch,
comparing against logged metrics in detailed_experiment_results.csv.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

def run_metric_recomputation_audit():
    parquet_path = Path("results/predictions/benchmark_predictions_sample_seed42_rate05.parquet")
    detailed_csv = Path("results/metrics/detailed_experiment_results.csv")
    
    assert parquet_path.exists(), f"Missing {parquet_path}"
    assert detailed_csv.exists(), f"Missing {detailed_csv}"
    
    pred_df = pd.read_parquet(parquet_path)
    detailed_df = pd.read_csv(detailed_csv)
    
    logged_subset = detailed_df[
        (detailed_df["random_seed"] == 42) & (detailed_df["corruption_rate"] == 0.05)
    ].set_index("model_name")
    
    y_true = pred_df["is_anomaly"].values
    
    models = [
        ("Isolation Forest", "pred_Isolation_Forest", "score_Isolation_Forest"),
        ("Local Outlier Factor", "pred_LOF", "score_LOF"),
        ("Autoencoder", "pred_Autoencoder", "score_Autoencoder"),
    ]
    
    all_matched = True
    print("=" * 70)
    print("INDEPENDENT METRIC RECOMPUTATION AUDIT (Seed 42, Contamination 5%)")
    print("=" * 70)
    
    for m_name, pred_col, score_col in models:
        y_pred = pred_df[pred_col].values
        scores = pred_df[score_col].values
        
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        fpr = fp / (fp + tn)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_true, scores)
        pr_auc = average_precision_score(y_true, scores)
        
        logged = logged_subset.loc[m_name]
        
        checks = {
            "True Positives": (tp, int(logged["true_positives"])),
            "False Positives": (fp, int(logged["false_positives"])),
            "False Negatives": (fn, int(logged["false_negatives"])),
            "True Negatives": (tn, int(logged["true_negatives"])),
            "Precision": (prec, float(logged["precision"])),
            "Recall": (rec, float(logged["recall"])),
            "F1-Score": (f1, float(logged["f1"])),
            "FPR": (fpr, float(logged["fpr"])),
            "ROC-AUC": (roc_auc, float(logged["roc_auc"])),
            "PR-AUC": (pr_auc, float(logged["pr_auc"])),
        }
        
        print(f"\n--- Model: {m_name} ---")
        for metric_name, (recomp, log_val) in checks.items():
            match = np.isclose(recomp, log_val, atol=1e-5) if isinstance(recomp, float) else (recomp == log_val)
            status = "PASS" if match else "FAIL"
            if not match:
                all_matched = False
            print(f"  [{status}] {metric_name:16s}: Recomputed={recomp:<10.6f} | Logged={log_val:<10.6f}")

    print("\n" + "=" * 70)
    print(f"OVERALL RECOMPUTATION AUDIT STATUS: {'PASS' if all_matched else 'FAIL'}")
    print("=" * 70)

if __name__ == "__main__":
    run_metric_recomputation_audit()

