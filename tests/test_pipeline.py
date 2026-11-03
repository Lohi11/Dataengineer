"""
test_pipeline.py

Unit and integration tests for data ingestion, rule validation,
controlled anomaly injection, and model execution.
"""

import sys
from pathlib import Path
import unittest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from src.data_validation import RuleBasedDataValidator
from src.anomaly_injection import ControlledAnomalyInjector, create_experimental_splits
from src.preprocessing import LeakageFreePreprocessor
from src.isolation_forest import IsolationForestDetector
from src.lof import LOFDetector
from src.autoencoder import AutoencoderDetector


class TestDataQualityPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Load sample from processed parquet
        parquet_path = PROJECT_ROOT / "data/processed/upi_transactions_ingested.parquet"
        cls.df = pd.read_parquet(parquet_path).head(1000)

    def test_rule_validator_clean_data(self):
        validator = RuleBasedDataValidator()
        validated_df, results = validator.validate(self.df)
        # Ingested clean data must have 0 violations
        for res in results:
            self.assertTrue(res.passed, f"Rule {res.rule_name} failed unexpectedly.")

    def test_anomaly_injection_counts(self):
        injector = ControlledAnomalyInjector(random_seed=42)
        rate = 0.05
        corrupted_df, audit_df = injector.inject(self.df, corruption_rate=rate)
        expected_anomalies = int(np.round(len(self.df) * rate))
        actual_anomalies = (corrupted_df["is_anomaly"] == 1).sum()
        self.assertEqual(expected_anomalies, actual_anomalies)
        self.assertEqual(len(audit_df), expected_anomalies)

    def test_preprocessing_leakage_free(self):
        train_df, val_df, test_df = create_experimental_splits(self.df, 0.7, 0.15, 0.15, random_seed=42)
        pre = LeakageFreePreprocessor()
        X_train = pre.fit_transform(train_df)
        X_val = pre.transform(val_df)
        X_test = pre.transform(test_df)

        self.assertEqual(X_train.shape[0], len(train_df))
        self.assertEqual(X_val.shape[0], len(val_df))
        self.assertEqual(X_test.shape[0], len(test_df))
        self.assertFalse(np.isnan(X_train).any())

    def test_isolation_forest_execution(self):
        train_df, val_df, test_df = create_experimental_splits(self.df, 0.7, 0.15, 0.15, random_seed=42)
        pre = LeakageFreePreprocessor()
        X_train = pre.fit_transform(train_df)
        X_val = pre.transform(val_df)
        X_test = pre.transform(test_df)

        det = IsolationForestDetector(n_estimators=20, random_state=42)
        det.fit(X_train)
        det.calibrate_threshold(X_val, percentile=95.0)
        preds, scores, latency = det.predict(X_test)

        self.assertEqual(len(preds), len(test_df))
        self.assertEqual(len(scores), len(test_df))
        self.assertGreater(latency, 0.0)

    def test_lof_execution(self):
        train_df, val_df, test_df = create_experimental_splits(self.df, 0.7, 0.15, 0.15, random_seed=42)
        pre = LeakageFreePreprocessor()
        X_train = pre.fit_transform(train_df)
        X_val = pre.transform(val_df)
        X_test = pre.transform(test_df)

        det = LOFDetector(n_neighbors=10)
        det.fit(X_train)
        det.calibrate_threshold(X_val, percentile=95.0)
        preds, scores, latency = det.predict(X_test)

        self.assertEqual(len(preds), len(test_df))
        self.assertEqual(len(scores), len(test_df))

    def test_autoencoder_execution(self):
        train_df, val_df, test_df = create_experimental_splits(self.df, 0.7, 0.15, 0.15, random_seed=42)
        pre = LeakageFreePreprocessor()
        X_train = pre.fit_transform(train_df)
        X_val = pre.transform(val_df)
        X_test = pre.transform(test_df)

        det = AutoencoderDetector(epochs=3, batch_size=64, random_seed=42)
        det.fit(X_train, X_val)
        det.calibrate_threshold(X_val, percentile=95.0)
        preds, scores, latency = det.predict(X_test)

        self.assertEqual(len(preds), len(test_df))
        self.assertEqual(len(scores), len(test_df))


if __name__ == "__main__":
    unittest.main()
