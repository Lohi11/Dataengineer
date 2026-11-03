"""
evaluation.py

Comprehensive evaluation framework computing precision, recall, F1, FPR, ROC-AUC, PR-AUC,
latency, per-anomaly-type breakdowns, confusion matrices, and non-parametric statistical hypothesis tests.
"""

from dataclasses import dataclass, asdict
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
from scipy import stats


@dataclass
class ModelEvaluationMetrics:
    model_name: str
    corruption_rate: float
    random_seed: int
    precision: float
    recall: float
    f1: float
    fpr: float
    roc_auc: float
    pr_auc: float
    train_time_sec: float
    inference_time_sec: float
    total_test_samples: int
    total_anomalies: int
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    # Anomaly type specific recalls
    recall_numerical_extreme: float
    recall_negative_value: float
    recall_multivariate_contradiction: float


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    anomaly_scores: np.ndarray,
    anomaly_types: pd.Series | np.ndarray,
    model_name: str,
    corruption_rate: float,
    random_seed: int,
    train_time_sec: float,
    inference_time_sec: float,
) -> ModelEvaluationMetrics:
    """
    Compute full suite of classification and ranking metrics,
    including type-specific recalls and confusion matrix elements.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    try:
        roc_auc = float(roc_auc_score(y_true, anomaly_scores))
    except Exception:
        roc_auc = 0.5

    try:
        pr_auc = float(average_precision_score(y_true, anomaly_scores))
    except Exception:
        pr_auc = float(np.mean(y_true))

    # Anomaly type breakdown
    anomaly_types_arr = np.array(anomaly_types)
    def get_type_recall(atype: str) -> float:
        mask = (anomaly_types_arr == atype)
        if mask.sum() == 0:
            return 0.0
        # True positives for this specific type
        detected = (y_pred[mask] == 1).sum()
        return float(detected / mask.sum())

    rec_extreme = get_type_recall("numerical_extreme")
    rec_negative = get_type_recall("negative_value")
    rec_multi = get_type_recall("multivariate_contradiction")

    return ModelEvaluationMetrics(
        model_name=model_name,
        corruption_rate=corruption_rate,
        random_seed=random_seed,
        precision=prec,
        recall=rec,
        f1=f1,
        fpr=fpr,
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        train_time_sec=float(train_time_sec),
        inference_time_sec=float(inference_time_sec),
        total_test_samples=len(y_true),
        total_anomalies=int(y_true.sum()),
        true_positives=int(tp),
        false_positives=int(fp),
        true_negatives=int(tn),
        false_negatives=int(fn),
        recall_numerical_extreme=rec_extreme,
        recall_negative_value=rec_negative,
        recall_multivariate_contradiction=rec_multi,
    )


def perform_statistical_tests(results_df: pd.DataFrame, metric: str = "f1") -> dict:
    """
    Conduct Friedman test across all models and pairwise Wilcoxon signed-rank tests
    between Isolation Forest, LOF, and Autoencoder across matched experimental conditions.
    """
    models = sorted(results_df["model_name"].unique())
    pivoted = results_df.pivot_table(
        index=["corruption_rate", "random_seed"],
        columns="model_name",
        values=metric
    ).dropna()

    stat_report = {
        "metric_tested": metric,
        "n_matched_conditions": len(pivoted),
        "pairwise_wilcoxon": {},
    }

    if len(models) >= 3 and len(pivoted) >= 5:
        # Friedman test
        model_vectors = [pivoted[m].values for m in models]
        try:
            friedman_stat, friedman_p = stats.friedmanchisquare(*model_vectors)
            stat_report["friedman"] = {
                "statistic": float(friedman_stat),
                "p_value": float(friedman_p),
                "significant_at_05": bool(friedman_p < 0.05),
            }
        except Exception as e:
            stat_report["friedman"] = {"error": str(e)}

    # Pairwise Wilcoxon signed-rank tests
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            m1, m2 = models[i], models[j]
            v1, v2 = pivoted[m1].values, pivoted[m2].values
            diff = v1 - v2
            if np.all(diff == 0):
                stat_report["pairwise_wilcoxon"][f"{m1}_vs_{m2}"] = {
                    "statistic": 0.0,
                    "p_value": 1.0,
                    "interpretation": "Identical performance across all runs",
                }
            else:
                try:
                    w_stat, w_p = stats.wilcoxon(v1, v2)
                    stat_report["pairwise_wilcoxon"][f"{m1}_vs_{m2}"] = {
                        "statistic": float(w_stat),
                        "p_value": float(w_p),
                        "significant_at_05": bool(w_p < 0.05),
                        "mean_diff": float(np.mean(diff)),
                    }
                except Exception as e:
                    stat_report["pairwise_wilcoxon"][f"{m1}_vs_{m2}"] = {"error": str(e)}

    return stat_report
