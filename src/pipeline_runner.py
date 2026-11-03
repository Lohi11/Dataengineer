"""
pipeline_runner.py

Master orchestration pipeline for the research study:
"Comparative Analysis of Machine Learning-Based Anomaly Detection Techniques for Data Quality Monitoring in Data Pipelines"

Executes controlled multi-seed benchmark across Isolation Forest, LOF, and PyTorch Autoencoder,
computes metrics, runs non-parametric hypothesis tests, and generates research artifacts.
"""

import json
import os
import time
import sys
from pathlib import Path

# Ensure Matplotlib temp dir is set before any imports
os.environ["MPLCONFIGDIR"] = os.environ.get("TEMP", "C:/Temp")

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import yaml

from src.data_ingestion import ingest_raw_upi_data
from src.data_validation import RuleBasedDataValidator
from src.preprocessing import LeakageFreePreprocessor
from src.anomaly_injection import create_experimental_splits, ControlledAnomalyInjector
from src.isolation_forest import IsolationForestDetector
from src.lof import LOFDetector
from src.autoencoder import AutoencoderDetector
from src.evaluation import compute_metrics, perform_statistical_tests
from src.visualisation import ExperimentVisualizer


def run_full_experiment_pipeline(
    config_path: str = "configs/experiment_config.yaml",
    save_predictions: bool = True,
):
    print("=" * 80)
    print("STARTING REPRODUCIBLE ANOMALY DETECTION EXPERIMENTAL PIPELINE")
    print("=" * 80)

    # 1. Load Configuration
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    seeds = config["experiment"]["random_seeds"]
    train_ratio = config["experiment"]["train_ratio"]
    val_ratio = config["experiment"]["val_ratio"]
    test_ratio = config["experiment"]["test_ratio"]
    corruption_rates = config["anomaly_injection"]["corruption_levels"]

    # Paths
    parquet_path = Path(config["data"]["processed_parquet"])
    if not parquet_path.exists():
        print("Ingested dataset not found. Running ingestion...")
        ingest_raw_upi_data(config["data"]["raw_path"])

    clean_df = pd.read_parquet(parquet_path)
    print(f"Loaded clean dataset with {len(clean_df):,} records and {len(clean_df.columns)} columns.")

    # 2. Rule-Based Baseline Check on Clean Data
    print("\nExecuting Rule-Based Data Quality Baseline Verification...")
    rule_validator = RuleBasedDataValidator()
    _, rule_results = rule_validator.validate(clean_df)
    rule_df = rule_validator.get_summary_df()
    rule_summary_path = Path("results/metrics/rule_baseline_verification.csv")
    rule_summary_path.parent.mkdir(parents=True, exist_ok=True)
    rule_df.to_csv(rule_summary_path, index=False)
    print(f"Rule verification saved. All rules passed: {all(r.passed for r in rule_results)}")

    # 3. Benchmark Execution Loop
    all_metrics = []
    total_evaluations = len(seeds) * len(corruption_rates) * 3
    eval_idx = 0

    print(f"\nBeginning multi-seed experimental grid: {len(seeds)} seeds x {len(corruption_rates)} rates x 3 models = {total_evaluations} evaluations.")

    for s_idx, seed in enumerate(seeds, 1):
        print(f"\n=======================================================")
        print(f">>> Random Seed {seed} ({s_idx}/{len(seeds)}) <<<")
        print(f"=======================================================")

        # Split clean records deterministically
        train_df, val_df, test_df = create_experimental_splits(
            clean_df,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            random_seed=seed,
        )

        # Fit preprocessor strictly on clean training partition
        preprocessor = LeakageFreePreprocessor(
            numerical_features=config["data"]["numerical_features"],
            categorical_features=config["data"]["categorical_features"],
        )
        preprocessor.fit(train_df)
        X_train = preprocessor.transform(train_df)
        X_val = preprocessor.transform(val_df)

        # Train models ONCE per seed on clean training data
        # 1. Isolation Forest
        print("  Training Model 1: Isolation Forest on clean training split...")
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
        print(f"    IForest fitted in {iforest.train_time_sec:.2f}s | Calibrated threshold: {iforest.threshold:.4f}")

        # 2. Local Outlier Factor (Novelty)
        print("  Training Model 2: Local Outlier Factor (Novelty) on clean training split...")
        lof_cfg = config["models"]["lof"]
        lof = LOFDetector(
            n_neighbors=lof_cfg["n_neighbors"],
            contamination=lof_cfg["contamination"],
            n_jobs=lof_cfg["n_jobs"],
        )
        lof.fit(X_train)
        lof.calibrate_threshold(X_val, percentile=95.0)
        print(f"    LOF fitted in {lof.train_time_sec:.2f}s | Calibrated threshold: {lof.threshold:.4f}")

        # 3. PyTorch Deep Autoencoder
        print("  Training Model 3: PyTorch Deep Autoencoder on clean training split...")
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
        print(f"    Autoencoder fitted in {ae.train_time_sec:.2f}s | Calibrated threshold: {ae.threshold:.4f}")

        # Evaluate across the 3 corruption levels
        for rate in corruption_rates:
            print(f"\n  Evaluating at Contamination Rate: {int(rate*100)}% ({rate})")
            injector = ControlledAnomalyInjector(random_seed=seed)
            test_contaminated, audit_log_df = injector.inject(test_df, corruption_rate=rate)

            # Persist audit log for reproducibility
            audit_log_path = Path(f"results/predictions/audit_log_seed{seed}_rate{int(rate*100)}.csv")
            audit_log_path.parent.mkdir(parents=True, exist_ok=True)
            audit_log_df.to_csv(audit_log_path, index=False)

            # Transform contaminated test data using training preprocessor
            X_test = preprocessor.transform(test_contaminated)
            y_test = test_contaminated["is_anomaly"].values
            anomaly_types = test_contaminated["anomaly_type"]

            # Evaluate IForest
            eval_idx += 1
            preds_if, scores_if, inf_time_if = iforest.predict(X_test)
            m_if = compute_metrics(
                y_true=y_test,
                y_pred=preds_if,
                anomaly_scores=scores_if,
                anomaly_types=anomaly_types,
                model_name="Isolation Forest",
                corruption_rate=rate,
                random_seed=seed,
                train_time_sec=iforest.train_time_sec,
                inference_time_sec=inf_time_if,
            )
            all_metrics.append(m_if)
            print(f"    [{eval_idx}/{total_evaluations}] IForest F1: {m_if.f1:.4f} | PR-AUC: {m_if.pr_auc:.4f} | Recall: {m_if.recall:.4f}")

            # Evaluate LOF
            eval_idx += 1
            preds_lof, scores_lof, inf_time_lof = lof.predict(X_test)
            m_lof = compute_metrics(
                y_true=y_test,
                y_pred=preds_lof,
                anomaly_scores=scores_lof,
                anomaly_types=anomaly_types,
                model_name="Local Outlier Factor",
                corruption_rate=rate,
                random_seed=seed,
                train_time_sec=lof.train_time_sec,
                inference_time_sec=inf_time_lof,
            )
            all_metrics.append(m_lof)
            print(f"    [{eval_idx}/{total_evaluations}] LOF     F1: {m_lof.f1:.4f} | PR-AUC: {m_lof.pr_auc:.4f} | Recall: {m_lof.recall:.4f}")

            # Evaluate Autoencoder
            eval_idx += 1
            preds_ae, scores_ae, inf_time_ae = ae.predict(X_test)
            m_ae = compute_metrics(
                y_true=y_test,
                y_pred=preds_ae,
                anomaly_scores=scores_ae,
                anomaly_types=anomaly_types,
                model_name="Autoencoder",
                corruption_rate=rate,
                random_seed=seed,
                train_time_sec=ae.train_time_sec,
                inference_time_sec=inf_time_ae,
            )
            all_metrics.append(m_ae)
            print(f"    [{eval_idx}/{total_evaluations}] Autoenc F1: {m_ae.f1:.4f} | PR-AUC: {m_ae.pr_auc:.4f} | Recall: {m_ae.recall:.4f}")

            # Save sample prediction parquet for inspection
            if save_predictions and seed == seeds[0] and rate == 0.05:
                pred_df = test_contaminated[["TransactionID", "Amount", "RemainingBalance", "anomaly_type", "is_anomaly"]].copy()
                pred_df["pred_Isolation_Forest"] = preds_if
                pred_df["score_Isolation_Forest"] = scores_if
                pred_df["pred_LOF"] = preds_lof
                pred_df["score_LOF"] = scores_lof
                pred_df["pred_Autoencoder"] = preds_ae
                pred_df["score_Autoencoder"] = scores_ae
                pred_path = Path("results/predictions/benchmark_predictions_sample_seed42_rate05.parquet")
                pred_df.to_parquet(pred_path, index=False)
                print(f"    -> Sample predictions saved to {pred_path}")

    # 4. Results Aggregation & Storage
    metrics_dicts = [m.__dict__ for m in all_metrics]
    results_df = pd.DataFrame(metrics_dicts)

    metrics_csv = Path("results/metrics/detailed_experiment_results.csv")
    metrics_parquet = Path("results/metrics/detailed_experiment_results.parquet")
    results_df.to_csv(metrics_csv, index=False)
    results_df.to_parquet(metrics_parquet, index=False)
    print(f"\nSaved detailed metrics to {metrics_csv} and {metrics_parquet}")

    # 5. Compute Comparative Summary Table (Mean +/- Std across seeds)
    summary_cols = [
        "precision", "recall", "f1", "fpr", "roc_auc", "pr_auc",
        "train_time_sec", "inference_time_sec",
        "recall_numerical_extreme", "recall_negative_value", "recall_multivariate_contradiction"
    ]
    summary_df = results_df.groupby(["corruption_rate", "model_name"])[summary_cols].agg(["mean", "std"])
    summary_csv = Path("results/metrics/model_comparison_summary.csv")
    summary_df.to_csv(summary_csv)
    print(f"Saved aggregated model comparison summary to {summary_csv}")

    # 6. Statistical Hypothesis Testing
    print("\nRunning Statistical Hypothesis Tests (Friedman & Wilcoxon)...")
    stat_results = perform_statistical_tests(results_df, metric="f1")
    stat_json_path = Path("results/metrics/statistical_tests.json")
    with open(stat_json_path, "w") as f:
        json.dump(stat_results, f, indent=2)
    print(f"Statistical test results saved to {stat_json_path}")

    # 7. Generate Visualizations
    print("\nGenerating publication figures and charts...")
    viz = ExperimentVisualizer(output_dir="results/plots")
    f1_plot = viz.plot_performance_by_corruption(results_df)
    type_plot = viz.plot_anomaly_type_recall(results_df)
    eff_plot = viz.plot_efficiency_tradeoff(results_df)
    cm_plot = viz.plot_confusion_matrices(results_df, target_rate=0.05)
    print("Visualizations successfully rendered:")
    print(f"  - {f1_plot}")
    print(f"  - {type_plot}")
    print(f"  - {eff_plot}")
    print(f"  - {cm_plot}")

    print("\n" + "=" * 80)
    print("EXPERIMENTAL PIPELINE EXECUTION COMPLETED SUCCESSFULLY!")
    print("=" * 80)
    return results_df, summary_df, stat_results


if __name__ == "__main__":
    run_full_experiment_pipeline()
