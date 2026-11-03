"""
isolation_forest.py

Implements Isolation Forest anomaly detector using scikit-learn.
Trained on clean training records; threshold calibrated on clean validation records.
"""

import time
import numpy as np
from sklearn.ensemble import IsolationForest


class IsolationForestDetector:
    """
    Isolation Forest anomaly detector wrapping scikit-learn.
    Operates in novelty detection mode with validation-calibrated decision thresholds.
    """

    def __init__(
        self,
        n_estimators: int = 150,
        max_samples: str | int = "auto",
        contamination: float | str = "auto",
        random_state: int = 42,
        n_jobs: int = -1,
    ):
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.contamination = contamination
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.model = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        self.threshold: float = 0.0
        self.train_time_sec: float = 0.0
        self.is_fitted: bool = False

    def fit(self, X_train: np.ndarray) -> "IsolationForestDetector":
        """Fit Isolation Forest exclusively on clean training records."""
        start = time.perf_counter()
        self.model.fit(X_train)
        self.train_time_sec = time.perf_counter() - start
        self.is_fitted = True
        return self

    def calibrate_threshold(self, X_val: np.ndarray, percentile: float = 95.0) -> float:
        """
        Calibrate anomaly decision threshold using clean validation records.
        Records with score > threshold are classified as anomalies.
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before calibrating threshold.")
        val_scores = self.score_samples(X_val)
        self.threshold = float(np.percentile(val_scores, percentile))
        return self.threshold

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """
        Compute anomaly score where higher score = more anomalous.
        scikit-learn's score_samples returns negative anomaly score (lower is more anomalous),
        so we invert it: -score_samples(X).
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before scoring.")
        # Invert so higher score represents higher anomaly confidence
        raw_scores = self.model.score_samples(X)
        return -raw_scores

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """
        Predict binary anomaly flags (1=anomaly, 0=normal) and return anomaly scores
        and inference latency.
        """
        start = time.perf_counter()
        scores = self.score_samples(X)
        preds = (scores > self.threshold).astype(int)
        inference_time_sec = time.perf_counter() - start
        return preds, scores, inference_time_sec
