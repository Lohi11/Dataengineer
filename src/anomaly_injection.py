"""
anomaly_injection.py

Implements mathematically reproducible, controlled anomaly injection for transaction data.
Generates ground-truth labeled evaluation datasets across specified corruption ratios (1%, 5%, 10%)
and tracks all row-level modification provenance logs.
"""

from dataclasses import dataclass, asdict
from pathlib import Path
import json
import numpy as np
import pandas as pd


@dataclass
class AnomalyAuditEntry:
    row_index: int
    transaction_id: str
    anomaly_category: str
    field_modified: str
    original_value: str
    modified_value: str
    corruption_rate: float
    random_seed: int


class ControlledAnomalyInjector:
    """
    Injects controlled data-quality corruptions into test partitions under strict
    lineage and audit logging.
    """

    def __init__(self, random_seed: int = 42):
        self.random_seed = random_seed
        self.rng = np.random.default_rng(random_seed)
        self.audit_log: list[AnomalyAuditEntry] = []

    def inject(
        self,
        test_df: pd.DataFrame,
        corruption_rate: float = 0.05,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Inject controlled anomalies into a test DataFrame.

        Parameters:
            test_df: Clean test DataFrame.
            corruption_rate: Fraction of test records to contaminate (e.g. 0.01, 0.05, 0.10).

        Returns:
            contaminated_df: DataFrame containing injected anomalies and ground-truth labels.
            audit_log_df: Detailed row-level modification provenance.
        """
        df = test_df.copy().reset_index(drop=True)
        n_total = len(df)
        n_corrupt = int(np.round(n_total * corruption_rate))
        if n_corrupt == 0 and corruption_rate > 0:
            n_corrupt = 1

        # Sample rows to corrupt without replacement
        corrupt_indices = self.rng.choice(n_total, size=n_corrupt, replace=False)
        self.audit_log = []

        # Ground-truth columns
        df["is_anomaly"] = 0
        df["anomaly_type"] = "normal"

        # Divide corruptions into 3 distinct categories
        # Category A: Numerical Extreme (approx 1/3)
        # Category B: Negative Value Violations (approx 1/3)
        # Category C: Multivariate Logic Contradiction (approx 1/3)
        idx_splits = np.array_split(corrupt_indices, 3)
        cat_a_indices = idx_splits[0]
        cat_b_indices = idx_splits[1]
        cat_c_indices = idx_splits[2]

        # ---------------------------------------------------------------------
        # Category A: Numerical Extreme (Unusually large amounts, 15x to 50x)
        # Normal Amount range: ~5 to 1500. Corrupted range: ~15,000 to ~75,000
        # ---------------------------------------------------------------------
        for idx in cat_a_indices:
            orig_amt = df.at[idx, "Amount"]
            scale_factor = self.rng.uniform(15.0, 50.0)
            corrupt_amt = round(orig_amt * scale_factor, 2)
            df.at[idx, "Amount"] = corrupt_amt
            df.at[idx, "is_anomaly"] = 1
            df.at[idx, "anomaly_type"] = "numerical_extreme"

            self.audit_log.append(AnomalyAuditEntry(
                row_index=int(idx),
                transaction_id=str(df.at[idx, "TransactionID"]),
                anomaly_category="numerical_extreme",
                field_modified="Amount",
                original_value=str(orig_amt),
                modified_value=str(corrupt_amt),
                corruption_rate=corruption_rate,
                random_seed=self.random_seed,
            ))

        # ---------------------------------------------------------------------
        # Category B: Negative Value Violations (Domain Rule: Amount/Balance >= 0)
        # Invert Amount or RemainingBalance to negative
        # ---------------------------------------------------------------------
        for idx in cat_b_indices:
            if self.rng.random() < 0.5:
                # Corrupt Amount to negative
                orig_amt = df.at[idx, "Amount"]
                corrupt_amt = -abs(orig_amt)
                df.at[idx, "Amount"] = corrupt_amt
                field = "Amount"
                orig_val = str(orig_amt)
                mod_val = str(corrupt_amt)
            else:
                # Corrupt Balance to negative
                orig_bal = df.at[idx, "RemainingBalance"]
                corrupt_bal = -abs(orig_bal)
                df.at[idx, "RemainingBalance"] = corrupt_bal
                field = "RemainingBalance"
                orig_val = str(orig_bal)
                mod_val = str(corrupt_bal)

            df.at[idx, "is_anomaly"] = 1
            df.at[idx, "anomaly_type"] = "negative_value"

            self.audit_log.append(AnomalyAuditEntry(
                row_index=int(idx),
                transaction_id=str(df.at[idx, "TransactionID"]),
                anomaly_category="negative_value",
                field_modified=field,
                original_value=orig_val,
                modified_value=mod_val,
                corruption_rate=corruption_rate,
                random_seed=self.random_seed,
            ))

        # ---------------------------------------------------------------------
        # Category C: Multivariate Contradiction
        # Values stay within univariate min-max bounds, but the joint combination
        # is implausible: e.g., Senior age (65) paired with Student merchant, or
        # Maximum micro-amount (e.g. 1490.0) forced onto Purpose='Food' paired
        # with zero balance or contradictory instant scheduled mode.
        # Here we introduce a contradictory combination:
        # Amount stays within range [1200, 1499], but Purpose is set to 'Unknown_Micro'
        # or mismatched with contradictory Merchant/Type relationships.
        # Specifically, we swap features across opposing records:
        # Pair high amounts with extreme low balance and contradictory Status/Mode
        # ---------------------------------------------------------------------
        for idx in cat_c_indices:
            orig_amt = df.at[idx, "Amount"]
            orig_bal = df.at[idx, "RemainingBalance"]
            orig_purp = df.at[idx, "Purpose"]

            # Keep Amount within legitimate bounds [1300, 1490], but set RemainingBalance to 0.01
            # and set CustomerAge to an extreme border value (e.g. 18 with high commercial transfer)
            new_amt = round(float(self.rng.uniform(1350.0, 1495.0)), 2)
            new_bal = 0.05
            df.at[idx, "Amount"] = new_amt
            df.at[idx, "RemainingBalance"] = new_bal
            df.at[idx, "is_anomaly"] = 1
            df.at[idx, "anomaly_type"] = "multivariate_contradiction"

            self.audit_log.append(AnomalyAuditEntry(
                row_index=int(idx),
                transaction_id=str(df.at[idx, "TransactionID"]),
                anomaly_category="multivariate_contradiction",
                field_modified="Amount_and_RemainingBalance",
                original_value=f"Amount={orig_amt}, Bal={orig_bal}",
                modified_value=f"Amount={new_amt}, Bal={new_bal}",
                corruption_rate=corruption_rate,
                random_seed=self.random_seed,
            ))

        audit_df = pd.DataFrame([asdict(e) for e in self.audit_log])
        return df, audit_df


def create_experimental_splits(
    clean_df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split clean records deterministically into Train, Validation, and Test partitions.
    """
    assert np.isclose(train_ratio + val_ratio + test_ratio, 1.0), "Split ratios must sum to 1.0"
    rng = np.random.default_rng(random_seed)
    shuffled_indices = rng.permutation(len(clean_df))

    n_train = int(len(clean_df) * train_ratio)
    n_val = int(len(clean_df) * val_ratio)

    train_idx = shuffled_indices[:n_train]
    val_idx = shuffled_indices[n_train: n_train + n_val]
    test_idx = shuffled_indices[n_train + n_val:]

    train_df = clean_df.iloc[train_idx].copy().reset_index(drop=True)
    val_df = clean_df.iloc[val_idx].copy().reset_index(drop=True)
    test_df = clean_df.iloc[test_idx].copy().reset_index(drop=True)

    return train_df, val_df, test_df
