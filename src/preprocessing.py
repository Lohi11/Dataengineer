"""
preprocessing.py

Implements leakage-free feature engineering, encoding, and scaling pipelines.
Fits encoders and scalers strictly on clean training partitions.
Transforms validation and test sets without data leakage.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
import joblib


class LeakageFreePreprocessor:
    """
    Leakage-free preprocessing pipeline that fits scalers and one-hot encoders
    strictly on clean training records and transforms validation/test sets consistently.
    """

    def __init__(
        self,
        numerical_features: list[str] | None = None,
        categorical_features: list[str] | None = None,
        include_cyclical_time: bool = True,
    ):
        self.numerical_features = numerical_features or [
            "Amount", "RemainingBalance", "CustomerAge"
        ]
        self.categorical_features = categorical_features or [
            "BankNameSent", "BankNameReceived", "City", "Gender", "TransactionType",
            "Status", "DeviceType", "PaymentMethod", "MerchantName", "Purpose",
            "PaymentMode", "Currency"
        ]
        self.include_cyclical_time = include_cyclical_time
        self.column_transformer: ColumnTransformer | None = None
        self.feature_names: list[str] = []
        self.is_fitted = False

    def _engineer_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract cyclical sine and cosine representations of transaction hour."""
        df_out = df.copy()
        if "Timestamp" in df_out.columns:
            ts = pd.to_datetime(df_out["Timestamp"])
            hours = ts.dt.hour + (ts.dt.minute / 60.0)
            df_out["Hour_sin"] = np.sin(2 * np.pi * hours / 24.0)
            df_out["Hour_cos"] = np.cos(2 * np.pi * hours / 24.0)
        else:
            df_out["Hour_sin"] = 0.0
            df_out["Hour_cos"] = 0.0
        return df_out

    def fit(self, train_df: pd.DataFrame) -> "LeakageFreePreprocessor":
        """
        Fit numerical StandardScaler and categorical OneHotEncoder exclusively
        on clean training records.
        """
        df_eng = self._engineer_temporal_features(train_df)
        active_num = list(self.numerical_features)
        if self.include_cyclical_time:
            active_num.extend(["Hour_sin", "Hour_cos"])

        self.column_transformer = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), active_num),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), self.categorical_features),
            ],
            remainder="drop",
        )

        self.column_transformer.fit(df_eng)
        self.is_fitted = True

        # Extract generated feature names
        num_names = active_num
        cat_encoder = self.column_transformer.named_transformers_["cat"]
        cat_names = list(cat_encoder.get_feature_names_out(self.categorical_features))
        self.feature_names = num_names + cat_names

        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        Transform a dataset using the training-fitted preprocessor.
        """
        if not self.is_fitted:
            raise RuntimeError("Preprocessor must be fitted on clean training data before calling transform.")

        df_eng = self._engineer_temporal_features(df)
        transformed_matrix = self.column_transformer.transform(df_eng)
        return transformed_matrix.astype(np.float32)

    def fit_transform(self, train_df: pd.DataFrame) -> np.ndarray:
        return self.fit(train_df).transform(train_df)

    def save(self, filepath: str | Path):
        joblib.dump(self, filepath)

    @classmethod
    def load(cls, filepath: str | Path) -> "LeakageFreePreprocessor":
        return joblib.load(filepath)
