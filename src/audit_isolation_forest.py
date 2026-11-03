"""
audit_isolation_forest.py

Investigates why Isolation Forest performed poorly on the 45-dimensional feature space.
Compares:
1. Standard full feature space (45 features: 5 continuous + 40 one-hot binary).
2. Numerical-only feature space (3 continuous features: Amount, RemainingBalance, CustomerAge).
3. Continuous + scaled categorical representation.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from src.anomaly_injection import create_experimental_splits, ControlledAnomalyInjector
from src.preprocessing import LeakageFreePreprocessor
from src.isolation_forest import IsolationForestDetector
from src.evaluation import compute_metrics

def investigate_isolation_forest():
    clean_df = pd.read_parquet("data/processed/upi_transactions_ingested.parquet")
    train_df, val_df, test_df = create_experimental_splits(clean_df, 0.70, 0.15, 0.15, random_seed=42)
    
    injector = ControlledAnomalyInjector(random_seed=42)
    test_contam, _ = injector.inject(test_df, corruption_rate=0.05)
    
    # -------------------------------------------------------------
    # Experiment A: Full Feature Space (Current Pipeline, 45 features)
    # -------------------------------------------------------------
    pre_full = LeakageFreePreprocessor()
    pre_full.fit(train_df)
    X_train_full = pre_full.transform(train_df)
    X_val_full = pre_full.transform(val_df)
    X_test_full = pre_full.transform(test_contam)
    
    if_full = IsolationForestDetector(n_estimators=150, random_state=42)
    if_full.fit(X_train_full)
    if_full.calibrate_threshold(X_val_full, percentile=95.0)
    preds_full, scores_full, _ = if_full.predict(X_test_full)
    
    m_full = compute_metrics(
        y_true=test_contam["is_anomaly"].values,
        y_pred=preds_full,
        anomaly_scores=scores_full,
        anomaly_types=test_contam["anomaly_type"],
        model_name="IForest (45 Full Features)",
        corruption_rate=0.05,
        random_seed=42,
        train_time_sec=if_full.train_time_sec,
        inference_time_sec=0.0,
    )
    
    # -------------------------------------------------------------
    # Experiment B: Numerical-Only Features (3 features: Amount, RemainingBalance, CustomerAge)
    # -------------------------------------------------------------
    num_cols = ["Amount", "RemainingBalance", "CustomerAge"]
    scaler = StandardScaler()
    scaler.fit(train_df[num_cols])
    X_train_num = scaler.transform(train_df[num_cols])
    X_val_num = scaler.transform(val_df[num_cols])
    X_test_num = scaler.transform(test_contam[num_cols])
    
    if_num = IsolationForestDetector(n_estimators=150, random_state=42)
    if_num.fit(X_train_num)
    if_num.calibrate_threshold(X_val_num, percentile=95.0)
    preds_num, scores_num, _ = if_num.predict(X_test_num)
    
    m_num = compute_metrics(
        y_true=test_contam["is_anomaly"].values,
        y_pred=preds_num,
        anomaly_scores=scores_num,
        anomaly_types=test_contam["anomaly_type"],
        model_name="IForest (3 Numerical Only)",
        corruption_rate=0.05,
        random_seed=42,
        train_time_sec=if_num.train_time_sec,
        inference_time_sec=0.0,
    )
    
    print("=" * 75)
    print("ISOLATION FOREST DEEP-DIVE INVESTIGATION: FEATURE SPACE IMPACT")
    print("=" * 75)
    print(f"{'Metric':<32s} | {'45 Features (Full)':<20s} | {'3 Numerical Features':<20s}")
    print("-" * 75)
    print(f"{'Precision':<32s} | {m_full.precision:<20.4f} | {m_num.precision:<20.4f}")
    print(f"{'Recall (Overall)':<32s} | {m_full.recall:<20.4f} | {m_num.recall:<20.4f}")
    print(f"{'F1-Score':<32s} | {m_full.f1:<20.4f} | {m_num.f1:<20.4f}")
    print(f"{'ROC-AUC':<32s} | {m_full.roc_auc:<20.4f} | {m_num.roc_auc:<20.4f}")
    print(f"{'PR-AUC':<32s} | {m_full.pr_auc:<20.4f} | {m_num.pr_auc:<20.4f}")
    print(f"{'Recall: Numerical Extremes':<32s} | {m_full.recall_numerical_extreme:<20.4f} | {m_num.recall_numerical_extreme:<20.4f}")
    print(f"{'Recall: Negative Violations':<32s} | {m_full.recall_negative_value:<20.4f} | {m_num.recall_negative_value:<20.4f}")
    print(f"{'Recall: Multivariate Contradiction':<32s} | {m_full.recall_multivariate_contradiction:<20.4f} | {m_num.recall_multivariate_contradiction:<20.4f}")
    print("=" * 75)

if __name__ == "__main__":
    investigate_isolation_forest()

