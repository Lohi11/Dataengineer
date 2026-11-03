"""
data_validation.py

Implements deterministic rule-based data quality checks (Rule-Based DQ Baseline).
Validates schema integrity, null constraints, uniqueness, and business rules.
Serves as the deterministic quality verification baseline (akin to Deequ / Great Expectations).
"""

from dataclasses import dataclass, asdict
import pandas as pd
import numpy as np


@dataclass
class RuleValidationResult:
    rule_name: str
    rule_type: str
    total_checked: int
    violations_count: int
    violation_rate: float
    passed: bool
    description: str


class RuleBasedDataValidator:
    """
    Deterministic rule engine that validates transaction records against
    explicit domain constraints and schema rules.
    """

    def __init__(self):
        self.results: list[RuleValidationResult] = []

    def validate(self, df: pd.DataFrame) -> tuple[pd.DataFrame, list[RuleValidationResult]]:
        """
        Run all rule-based validations and return flagged anomalies DataFrame
        along with validation summary results.
        """
        self.results = []
        n = len(df)
        flags = pd.Series(False, index=df.index)
        violation_reasons = pd.Series("", index=df.index)

        def add_rule(name: str, rtype: str, mask: pd.Series, desc: str):
            nonlocal flags, violation_reasons
            v_count = int(mask.sum())
            v_rate = float(v_count / n) if n > 0 else 0.0
            res = RuleValidationResult(
                rule_name=name,
                rule_type=rtype,
                total_checked=n,
                violations_count=v_count,
                violation_rate=v_rate,
                passed=(v_count == 0),
                description=desc,
            )
            self.results.append(res)
            flags = flags | mask
            violating_indices = df.index[mask]
            for idx in violating_indices:
                curr = violation_reasons.loc[idx]
                violation_reasons.loc[idx] = f"{curr}; {name}" if curr else name

        # Rule 1: Non-null primary key
        add_rule(
            "non_null_txn_id", "Completeness",
            df["TransactionID"].isnull() | (df["TransactionID"] == ""),
            "TransactionID must not be null or empty string."
        )

        # Rule 2: Unique primary key
        add_rule(
            "unique_txn_id", "Uniqueness",
            df.duplicated(subset=["TransactionID"], keep=False),
            "TransactionID must be globally unique across records."
        )

        # Rule 3: Positive Amount
        add_rule(
            "positive_amount", "Validity",
            df["Amount"] <= 0,
            "Transaction amount must be strictly greater than 0."
        )

        # Rule 4: Non-negative Remaining Balance
        add_rule(
            "non_negative_balance", "Validity",
            df["RemainingBalance"] < 0,
            "RemainingBalance must be non-negative."
        )

        # Rule 5: Plausible Customer Age
        add_rule(
            "valid_customer_age", "Validity",
            (df["CustomerAge"] < 18) | (df["CustomerAge"] > 100),
            "CustomerAge must be between 18 and 100 years."
        )

        # Rule 6: Required non-null amounts and balances
        add_rule(
            "non_null_financials", "Completeness",
            df["Amount"].isnull() | df["RemainingBalance"].isnull(),
            "Financial numerical columns must not contain NaN."
        )

        # Rule 7: Known Transaction Status
        valid_statuses = {"Success", "Failed", "Pending", "Timeout"}
        add_rule(
            "valid_status_enum", "Conformance",
            ~df["Status"].isin(valid_statuses),
            f"Status must belong to domain enum {valid_statuses}."
        )

        df_out = df.copy()
        df_out["rule_violation_flag"] = flags
        df_out["rule_violation_reasons"] = violation_reasons
        return df_out, self.results

    def get_summary_df(self) -> pd.DataFrame:
        """Return validation results as a clean DataFrame."""
        return pd.DataFrame([asdict(r) for r in self.results])
