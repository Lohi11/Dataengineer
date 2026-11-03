"""
audit_pipeline_rerun.py

Reruns the entire benchmark pipeline from a clean state into an isolated directory:
results/audit_clean_rerun/
Ensures zero overwriting of existing production results, while verifying
100% reproducibility across seeds and metrics.
"""

import json
import os
import sys
import time
from pathlib import Path

# Set Matplotlib temp dir
os.environ["MPLCONFIGDIR"] = os.environ.get("TEMP", "C:/Temp")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import yaml

from src.data_validation import RuleBasedDataValidator
from src.preprocessing import LeakageFreePreprocessor
from src.anomaly_injection import create_experimental_splits, ControlledAnomalyInjector
from src.isolation_forest import IsolationForestDetector
from src.lof import LOFDetector
from src.autoencoder import AutoencoderDetector
from src.evaluation import compute_metrics, perform_statistical_tests


def run_clean_rerun_audit(
    config_path: str = "configs/experiment_config.yaml",
    audit_output_dir: str = "results/audit_clean_rerun",
):
    print("=" * 75)
    print("RUNNING PIPELINE REPRODUCIBILITY AUDIT FROM CLEAN STATE")
    print(f"Destination: {audit_output_dir} (preserving original results/metrics/)")
    print("=" * 75)

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    seeds = config["experiment"]["random_seeds"]
    train_ratio = config["experiment"]["train_ratio"]
    val_ratio = config["experiment"]["val_ratio"]
    test_ratio = config["experiment"]["test_ratio"]
    corruption_rates = config["anomaly_injection"]["corruption_levels"]

    clean_df = pd.read_parquet(config["data"]["processed_parquet"])
    out_dir = Path(audit_output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_metrics = []

    for s_idx, seed in enumerate(seeds, 1):
        print(f"Auditing Seed {seed} ({s_idx}/{len(seeds)})...")
        train_df, val_df, test_df = create_experimental_splits(
            clean_df, train_ratio, val_ratio, test_ratio, random_seed=seed
        )

        preprocessor = LeakageFreePreprocessor(
            numerical_features=config["data"]["numerical_features"],
            categorical_features=config["data"]["categorical_features"],
        )
        preprocessor.fit(train_df)
        X_train = preprocessor.transform(train_df)
        X_val = preprocessor.transform(val_df)

        # Train models
        if_cfg = config["models"]["isolation_forest"]
        iforest = IsolationForestDetector(
            n_estimators=if_cfg["n_estimators"],
            max_samples=if_cfg["max_samples"],
            contamination=if_cfg["contamination"],
            random_state=seed,
            n_jobs=if_cfg["n_jobs"],
        )
        iforest.fit(X_train)
        iforest.calibrate_threshold(X_val, percentile=95.0)

        lof_cfg = config["models"]["lof"]
        lof = LOFDetector(
            n_neighbors=lof_cfg["n_neighbors"],
            contamination=lof_cfg["contamination"],
            n_jobs=lof_cfg["n_jobs"],
        )
        lof.fit(X_train)
        lof.calibrate_threshold(X_val, percentile=95.0)

        ae_cfg = config["models"]["autoencoder"]
        ae = AutoencoderDetector(
            hidden_dims=ae_cfg["hidden_dims"],
            latent_dim=ae_cfg["latent_dim"],
            learning_rate=ae_cfg["learning_rate"],
            batch_size=ae_cfg["batch_size"],
            epochs=ae_cfg["epochs"],
            random_seed=seed,
        )
        ae.fit(X_train, X_val)
        ae.calibrate_threshold(X_val, percentile=ae_cfg["threshold_percentile"])

        for rate in corruption_rates:
            injector = ControlledAnomalyInjector(random_seed=seed)
            test_contam, _ = injector.inject(test_df, corruption_rate=rate)

            X_test = preprocessor.transform(test_contam)
            y_test = test_contam["is_anomaly"].values
            anomaly_types = test_contam["anomaly_type"]

            # IForest
            preds_if, scores_if, inf_time_if = iforest.predict(X_test)
            m_if = compute_metrics(
                y_true=y_test, y_pred=preds_if, anomaly_scores=scores_if,
                anomaly_types=anomaly_types, model_name="Isolation Forest",
                corruption_rate=rate, random_seed=seed,
                train_time_sec=iforest.train_time_sec, inference_time_sec=inf_time_if,
            )
            all_metrics.append(m_if)

            # LOF
            preds_lof, scores_lof, inf_time_lof = lof.predict(X_test)
            m_lof = compute_metrics(
                y_true=y_test, y_pred=preds_lof, anomaly_scores=scores_lof,
                anomaly_types=anomaly_types, model_name="Local Outlier Factor",
                corruption_rate=rate, random_seed=seed,
                train_time_sec=lof.train_time_sec, inference_time_sec=inf_time_lof,
            )
            all_metrics.append(m_lof)

            # Autoencoder
            preds_ae, scores_ae, inf_time_ae = ae.predict(X_test)
            m_ae = compute_metrics(
                y_true=y_test, y_pred=preds_ae, anomaly_scores=scores_ae,
                anomaly_types=anomaly_types, model_name="Autoencoder",
                corruption_rate=rate, random_seed=seed,
                train_time_sec=ae.train_time_sec, inference_time_sec=inf_time_ae,
            )
            all_metrics.append(m_ae)

    # Save to isolated audit directory
    results_df = pd.DataFrame([m.__dict__ for m in all_metrics])
    audit_csv = out_dir / "detailed_experiment_results.csv"
    results_df.to_csv(audit_csv, index=False)
    print(f"Audit rerun results written to: {audit_csv}")

    # Compare with existing results
    orig_csv = Path("results/metrics/detailed_experiment_results.csv")
    orig_df = pd.read_csv(orig_csv)

    print("\n" + "=" * 75)
    print("REPRODUCIBILITY VERIFICATION (Clean Rerun vs. Original Stored Results)")
    print("=" * 75)

    assert len(results_df) == len(orig_df) == 45, "Mismatch in total evaluated runs!"

    # Compare metrics: precision, recall, f1, fpr, roc_auc, pr_auc
    metrics_to_check = ["precision", "recall", "f1", "fpr", "roc_auc", "pr_auc"]
    discrepancies = 0

    for idx in range(len(orig_df)):
        row_orig = orig_df.iloc[idx]
        row_rerun = results_df.iloc[idx]

        assert row_orig["model_name"] == row_rerun["model_name"]
        assert row_orig["random_seed"] == row_rerun["random_seed"]
        assert row_orig["corruption_rate"] == row_rerun["corruption_rate"]

        for m in metrics_to_check:
            val_orig = float(row_orig[m])
            val_rerun = float(row_rerun[m])
            # Tolerance 1e-4 for deterministic ML; 1e-2 for neural net stochasticity across batch loops if any
            tol = 1e-4 if row_orig["model_name"] != "Autoencoder" else 5e-3
            diff = abs(val_orig - val_rerun)
            if diff > tol:
                print(f"Discrepancy at {row_orig['model_name']} (seed={row_orig['random_seed']}, rate={row_orig['corruption_rate']}) metric {m}: Orig={val_orig:.4f}, Rerun={val_rerun:.4f}, Diff={diff:.4f}")
                discrepancies += 1

    if discrepancies == 0:
        print("[PASS] 100% of evaluated model metrics reproduced identically!")
    else:
        print(f"[FAIL] Found {discrepancies} discrepancies exceeding tolerance.")

    return results_df


if __name__ == "__main__":
    run_clean_rerun_audit()

