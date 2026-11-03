"""
generate_notebooks.py

Generates well-documented, executable Jupyter notebooks matching the research stages:
01_dataset_exploration.ipynb
02_data_preprocessing.ipynb
03_anomaly_injection.ipynb
04_model_implementation.ipynb
05_model_evaluation.ipynb
"""

import json
from pathlib import Path


def make_notebook(cells):
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.13"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }


def md_cell(source):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.strip().split("\n")]
    }


def code_cell(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.strip().split("\n")]
    }


def generate_all():
    nb_dir = Path("notebooks")
    nb_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------
    # Notebook 1: Dataset Exploration
    # ---------------------------------------------------------
    nb1_cells = [
        md_cell("""# 01. Dataset Exploration and Audit
## Research Project: Comparative Analysis of Machine Learning-Based Anomaly Detection Techniques for Data Quality Monitoring in Data Pipelines
**Domain**: Indian UPI Transaction Data (Synthetic Benchmark)"""),
        code_cell("""import sys
from pathlib import Path
PROJECT_ROOT = Path("..").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load ingested parquet dataset
df = pd.read_parquet(PROJECT_ROOT / "data/processed/upi_transactions_ingested.parquet")
print(f"Shape: {df.shape}")
df.head()"""),
        code_cell("""# Inspect Missing Values and Column Types
print("Missing Values:\\n", df.isnull().sum())
print("\\nData Types:\\n", df.dtypes)"""),
        code_cell("""# Summary statistics for numerical fields
df[["Amount", "RemainingBalance", "CustomerAge"]].describe()"""),
        code_cell("""# Currency and Merchant distribution (Definitive synthetic indicator)
print("Currencies present:\\n", df["Currency"].value_counts())
print("\\nTop Merchants:\\n", df["MerchantName"].value_counts().head(5))"""),
    ]
    with open(nb_dir / "01_dataset_exploration.ipynb", "w", encoding="utf-8") as f:
        json.dump(make_notebook(nb1_cells), f, indent=2)

    # ---------------------------------------------------------
    # Notebook 2: Data Preprocessing
    # ---------------------------------------------------------
    nb2_cells = [
        md_cell("""# 02. Leakage-Free Data Preprocessing
Demonstrates fitting feature transformations strictly on the training partition
and applying transformations to validation and test sets without data leakage."""),
        code_cell("""import sys
from pathlib import Path
PROJECT_ROOT = Path("..").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from src.anomaly_injection import create_experimental_splits
from src.preprocessing import LeakageFreePreprocessor

clean_df = pd.read_parquet(PROJECT_ROOT / "data/processed/upi_transactions_ingested.parquet")
train_df, val_df, test_df = create_experimental_splits(clean_df, 0.70, 0.15, 0.15, random_seed=42)
print(f"Split sizes: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")"""),
        code_cell("""# Fit preprocessor strictly on training data
preprocessor = LeakageFreePreprocessor()
preprocessor.fit(train_df)
X_train = preprocessor.transform(train_df)
X_val = preprocessor.transform(val_df)
X_test = preprocessor.transform(test_df)

print(f"Transformed feature dimension: {X_train.shape[1]}")
print(f"Features: {preprocessor.feature_names[:10]} ...")"""),
    ]
    with open(nb_dir / "02_data_preprocessing.ipynb", "w", encoding="utf-8") as f:
        json.dump(make_notebook(nb2_cells), f, indent=2)

    # ---------------------------------------------------------
    # Notebook 3: Controlled Anomaly Injection
    # ---------------------------------------------------------
    nb3_cells = [
        md_cell("""# 03. Controlled Anomaly Injection
Injects Type A (Numerical Extremes), Type B (Negative Values), and Type C (Multivariate Logic Contradictions)
with complete audit logging."""),
        code_cell("""import sys
from pathlib import Path
PROJECT_ROOT = Path("..").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from src.anomaly_injection import ControlledAnomalyInjector, create_experimental_splits

clean_df = pd.read_parquet(PROJECT_ROOT / "data/processed/upi_transactions_ingested.parquet")
_, _, test_df = create_experimental_splits(clean_df, 0.70, 0.15, 0.15, random_seed=42)

injector = ControlledAnomalyInjector(random_seed=42)
corrupted_test, audit_df = injector.inject(test_df, corruption_rate=0.05)
print("Contaminated Test Value Counts:")
print(corrupted_test["anomaly_type"].value_counts())
audit_df.head()"""),
    ]
    with open(nb_dir / "03_anomaly_injection.ipynb", "w", encoding="utf-8") as f:
        json.dump(make_notebook(nb3_cells), f, indent=2)

    # ---------------------------------------------------------
    # Notebook 4: Model Implementation
    # ---------------------------------------------------------
    nb4_cells = [
        md_cell("""# 04. Model Implementation: Isolation Forest, LOF, and PyTorch Autoencoder
Demonstrates model initialization, unsupervised training, and validation threshold calibration."""),
        code_cell("""import sys
from pathlib import Path
PROJECT_ROOT = Path("..").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from src.anomaly_injection import create_experimental_splits
from src.preprocessing import LeakageFreePreprocessor
from src.isolation_forest import IsolationForestDetector
from src.lof import LOFDetector
from src.autoencoder import AutoencoderDetector

clean_df = pd.read_parquet(PROJECT_ROOT / "data/processed/upi_transactions_ingested.parquet")
train_df, val_df, test_df = create_experimental_splits(clean_df, 0.70, 0.15, 0.15, random_seed=42)

pre = LeakageFreePreprocessor()
pre.fit(train_df)
X_train = pre.transform(train_df)
X_val = pre.transform(val_df)

# Train Isolation Forest
iforest = IsolationForestDetector(n_estimators=100, random_state=42)
iforest.fit(X_train)
iforest.calibrate_threshold(X_val)

# Train LOF (Novelty)
lof = LOFDetector(n_neighbors=25)
lof.fit(X_train)
lof.calibrate_threshold(X_val)

# Train PyTorch Autoencoder
ae = AutoencoderDetector(epochs=15, batch_size=128, random_seed=42)
ae.fit(X_train, X_val)
ae.calibrate_threshold(X_val)

print("All models trained and calibrated successfully!")"""),
    ]
    with open(nb_dir / "04_model_implementation.ipynb", "w", encoding="utf-8") as f:
        json.dump(make_notebook(nb4_cells), f, indent=2)

    # ---------------------------------------------------------
    # Notebook 5: Model Evaluation
    # ---------------------------------------------------------
    nb5_cells = [
        md_cell("""# 05. Model Evaluation and Empirical Analysis
Inspects experimental results, summary comparison tables, and statistical significance tests."""),
        code_cell("""import sys
from pathlib import Path
PROJECT_ROOT = Path("..").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import json

summary_df = pd.read_csv(PROJECT_ROOT / "results/metrics/model_comparison_summary.csv", header=[0, 1], index_col=[0, 1])
summary_df"""),
        code_cell("""with open(PROJECT_ROOT / "results/metrics/statistical_tests.json") as f:
    stats = json.load(f)
print("Friedman Test:", stats.get("friedman"))
print("\\nPairwise Wilcoxon Tests:")
for k, v in stats.get("pairwise_wilcoxon", {}).items():
    print(f"  {k}: p={v.get('p_value'):.6f}, diff={v.get('mean_diff'):.4f}")"""),
    ]
    with open(nb_dir / "05_model_evaluation.ipynb", "w", encoding="utf-8") as f:
        json.dump(make_notebook(nb5_cells), f, indent=2)

    print("All 5 Jupyter notebooks generated successfully.")


if __name__ == "__main__":
    generate_all()
