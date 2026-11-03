"""
visualisation.py

Generates publication-quality figures, benchmark comparison charts,
ROC/PR curves, confusion matrices, and anomaly-type breakdowns.
"""

import os
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# Ensure temp directory for Matplotlib cache on Windows
os.environ["MPLCONFIGDIR"] = os.environ.get("TEMP", "/tmp")


class ExperimentVisualizer:
    """
    Visualizer generating publication-ready charts for thesis and research paper.
    """

    def __init__(self, output_dir: str = "results/plots"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
        self.palette = {
            "Isolation Forest": "#1f77b4",  # Blue
            "Local Outlier Factor": "#ff7f0e",  # Orange
            "Autoencoder": "#2ca02c",  # Green
        }

    def plot_performance_by_corruption(self, results_df: pd.DataFrame, filename: str = "perf_by_corruption_level.png"):
        """Plot F1-Score and PR-AUC across corruption rates (1%, 5%, 10%)."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # 1. F1 Score vs Corruption Rate
        sns.lineplot(
            data=results_df,
            x="corruption_rate",
            y="f1",
            hue="model_name",
            marker="o",
            palette=self.palette,
            ax=axes[0],
            errorbar="sd",
            linewidth=2,
            markersize=8,
        )
        axes[0].set_title("F1-Score across Corruption Levels", fontsize=13, fontweight="bold")
        axes[0].set_xlabel("Test Corruption Rate", fontsize=11)
        axes[0].set_ylabel("F1-Score", fontsize=11)
        axes[0].set_xticks([0.01, 0.05, 0.10])
        axes[0].set_xticklabels(["1%", "5%", "10%"])
        axes[0].set_ylim(0, 1.05)
        axes[0].legend(title="Model", loc="lower left")

        # 2. PR-AUC vs Corruption Rate
        sns.lineplot(
            data=results_df,
            x="corruption_rate",
            y="pr_auc",
            hue="model_name",
            marker="s",
            palette=self.palette,
            ax=axes[1],
            errorbar="sd",
            linewidth=2,
            markersize=8,
        )
        axes[1].set_title("PR-AUC across Corruption Levels", fontsize=13, fontweight="bold")
        axes[1].set_xlabel("Test Corruption Rate", fontsize=11)
        axes[1].set_ylabel("PR-AUC (Precision-Recall Area)", fontsize=11)
        axes[1].set_xticks([0.01, 0.05, 0.10])
        axes[1].set_xticklabels(["1%", "5%", "10%"])
        axes[1].set_ylim(0, 1.05)
        axes[1].legend(title="Model", loc="lower left")

        plt.tight_layout()
        save_path = self.output_dir / filename
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
        return save_path

    def plot_anomaly_type_recall(self, results_df: pd.DataFrame, filename: str = "recall_by_anomaly_category.png"):
        """Plot recall broken down by specific anomaly category."""
        melted = pd.melt(
            results_df,
            id_vars=["model_name", "corruption_rate", "random_seed"],
            value_vars=[
                "recall_numerical_extreme",
                "recall_negative_value",
                "recall_multivariate_contradiction",
            ],
            var_name="anomaly_category",
            value_name="recall_score",
        )
        category_map = {
            "recall_numerical_extreme": "Type A: Extreme Amounts",
            "recall_negative_value": "Type B: Negative Violations",
            "recall_multivariate_contradiction": "Type C: Multivariate Logic",
        }
        melted["anomaly_category"] = melted["anomaly_category"].map(category_map)

        fig, ax = plt.subplots(figsize=(11, 5))
        sns.barplot(
            data=melted,
            x="anomaly_category",
            y="recall_score",
            hue="model_name",
            palette=self.palette,
            ax=ax,
            errorbar="sd",
            capsize=0.1,
        )
        ax.set_title("Detection Recall by Data Quality Anomaly Category", fontsize=13, fontweight="bold")
        ax.set_xlabel("Controlled Anomaly Category", fontsize=11)
        ax.set_ylabel("Recall Score", fontsize=11)
        ax.set_ylim(0, 1.1)
        ax.legend(title="Model", loc="upper right")

        plt.tight_layout()
        save_path = self.output_dir / filename
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
        return save_path

    def plot_efficiency_tradeoff(self, results_df: pd.DataFrame, filename: str = "efficiency_tradeoff.png"):
        """Plot F1-Score vs Inference Latency (Efficiency Pareto Curve)."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # 1. F1 vs Training Time
        sns.scatterplot(
            data=results_df,
            x="train_time_sec",
            y="f1",
            hue="model_name",
            style="corruption_rate",
            palette=self.palette,
            s=120,
            ax=axes[0],
        )
        axes[0].set_title("F1-Score vs. Training Time (Seconds)", fontsize=13, fontweight="bold")
        axes[0].set_xlabel("Training Time (s)", fontsize=11)
        axes[0].set_ylabel("F1-Score", fontsize=11)
        axes[0].set_xscale("log")
        axes[0].legend(title="Model / Contam", bbox_to_anchor=(1.02, 1), loc="upper left")

        # 2. F1 vs Inference Time
        sns.scatterplot(
            data=results_df,
            x="inference_time_sec",
            y="f1",
            hue="model_name",
            style="corruption_rate",
            palette=self.palette,
            s=120,
            ax=axes[1],
        )
        axes[1].set_title("F1-Score vs. Inference Time (Seconds)", fontsize=13, fontweight="bold")
        axes[1].set_xlabel("Inference Time for 3,000 Records (s)", fontsize=11)
        axes[1].set_ylabel("F1-Score", fontsize=11)
        axes[1].set_xscale("log")
        axes[1].legend(title="Model / Contam", bbox_to_anchor=(1.02, 1), loc="upper left")

        plt.tight_layout()
        save_path = self.output_dir / filename
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return save_path

    def plot_confusion_matrices(self, results_df: pd.DataFrame, target_rate: float = 0.05, filename: str = "confusion_matrices_5pct.png"):
        """Plot representative confusion matrices at 5% corruption rate."""
        subset = results_df[results_df["corruption_rate"] == target_rate]
        models = ["Isolation Forest", "Local Outlier Factor", "Autoencoder"]

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for i, m in enumerate(models):
            m_sub = subset[subset["model_name"] == m]
            if len(m_sub) == 0:
                continue
            # Use mean matrix
            tp = int(np.round(m_sub["true_positives"].mean()))
            fp = int(np.round(m_sub["false_positives"].mean()))
            tn = int(np.round(m_sub["true_negatives"].mean()))
            fn = int(np.round(m_sub["false_negatives"].mean()))

            cm = np.array([[tn, fp], [fn, tp]])
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                cbar=False,
                ax=axes[i],
                xticklabels=["Pred Normal", "Pred Anomaly"],
                yticklabels=["True Normal", "True Anomaly"],
            )
            axes[i].set_title(f"{m}\n(Contamination {int(target_rate*100)}%)", fontweight="bold")

        plt.tight_layout()
        save_path = self.output_dir / filename
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
        return save_path
