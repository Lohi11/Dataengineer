"""
lof.py

Implements Local Outlier Factor (LOF) anomaly detector using scikit-learn.
Configured with novelty=True to enable inference on unseen validation and test data.
Trained on clean training records; threshold calibrated on clean validation records.
"""

import time
import numpy as np
from sklearn.neighbors import LocalOutlierFactor


class LOFDetector:
    """
    Local Outlier Factor (LOF) detector operating in novelty detection mode.
    """

    def __init__(
        self,
        n_neighbors: int = 25,
        algorithm: str = "auto",
        metric: str = "minkowski",
        contamination: float | str = "auto",
        n_jobs: int = -1,
    ):
        self.n_neighbors = n_neighbors
        self.algorithm = algorithm
        self.metric = metric
        self.contamination = contamination
        self.n_jobs = n_jobs
        self.model = LocalOutlierFactor(
            n_neighbors=self.n_neighbors,
            algorithm=self.algorithm,
            metric=self.metric,
            contamination=self.contamination,
            novelty=True,  # Crucial for evaluating on unseen validation and test records
            n_jobs=self.n_jobs,
        )
        self.threshold: float = 0.0
        self.train_time_sec: float = 0.0
        self.is_fitted: bool = False

    def fit(self, X_train: np.ndarray) -> "LOFDetector":
        """Fit LOF novelty detector on clean training records."""
        start = time.perf_counter()
        self.model.fit(X_train)
        self.train_time_sec = time.perf_counter() - start
        self.is_fitted = True
        return self

    def calibrate_threshold(self, X_val: np.ndarray, percentile: float = 95.0) -> float:
        """
        Calibrate anomaly decision threshold using clean validation records.
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before calibrating threshold.")
        val_scores = self.score_samples(X_val)
        self.threshold = float(np.percentile(val_scores, percentile))
        return self.threshold

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """
        Compute continuous anomaly scores.
        scikit-learn's score_samples returns shifted opposite LOF scores
        (lower means more anomalous, large negative number), so we invert it: -score_samples(X).
        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before scoring.")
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
