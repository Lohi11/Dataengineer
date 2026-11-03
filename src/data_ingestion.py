"""
data_ingestion.py

Module for ingesting raw UPI transaction data, parsing timestamps and types,
and persisting the standardized ingested dataset to Parquet and CSV formats.
"""

import os
from pathlib import Path
import hashlib
import pandas as pd
import numpy as np


def compute_file_hash(filepath: Path, algorithm: str = "sha256") -> str:
    """Compute cryptographic hash of a file for data lineage and integrity verification."""
    hasher = getattr(hashlib, algorithm)()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192 * 16):
            hasher.update(chunk)
    return hasher.hexdigest()


def ingest_raw_upi_data(
    raw_path: str = "data/raw/upi_transactions.xlsx",
    output_dir: str = "data/processed",
) -> tuple[pd.DataFrame, dict]:
    """
    Ingest raw UPI transaction dataset, validate schema, normalize types,
    and export to compressed Parquet and CSV.

    Returns:
        df: Standardized Pandas DataFrame.
        metadata: Ingestion metadata dictionary.
    """
    raw_file = Path(raw_path)
    if not raw_file.exists():
        raise FileNotFoundError(f"Raw dataset file not found at: {raw_file.resolve()}")

    file_size_bytes = raw_file.stat().st_size
    sha256_hash = compute_file_hash(raw_file)

    print(f"Loading raw dataset from {raw_file} (size: {file_size_bytes:,} bytes)...")
    df = pd.read_excel(raw_file, engine="openpyxl")
    print(f"Loaded {len(df):,} rows and {len(df.columns)} columns.")

    # Validate essential schema
    expected_columns = [
        "TransactionID", "TransactionDate", "Amount", "BankNameSent", "BankNameReceived",
        "RemainingBalance", "City", "Gender", "TransactionType", "Status",
        "TransactionTime", "DeviceType", "PaymentMethod", "MerchantName", "Purpose",
        "CustomerAge", "PaymentMode", "Currency", "CustomerAccountNumber", "MerchantAccountNumber"
    ]
    missing_cols = [col for col in expected_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns in raw data: {missing_cols}")

    # Standardize data types
    # 1. TransactionID: string
    df["TransactionID"] = df["TransactionID"].astype(str).str.strip()

    # 2. TransactionDate: ensure datetime date
    df["TransactionDate"] = pd.to_datetime(df["TransactionDate"]).dt.date

    # 3. TransactionTime: string format HH:MM:SS
    def normalize_time(val):
        if pd.isna(val):
            return "00:00:00"
        if hasattr(val, "strftime"):
            return val.strftime("%H:%M:%S")
        val_str = str(val).strip()
        return val_str

    df["TransactionTime_str"] = df["TransactionTime"].apply(normalize_time)

    # 4. Create composite ISO Timestamp
    df["Timestamp"] = pd.to_datetime(
        df["TransactionDate"].astype(str) + " " + df["TransactionTime_str"],
        errors="coerce"
    )

    # 5. Numerical features
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce").astype(np.float64)
    df["RemainingBalance"] = pd.to_numeric(df["RemainingBalance"], errors="coerce").astype(np.float64)
    df["CustomerAge"] = pd.to_numeric(df["CustomerAge"], errors="coerce").astype(np.int64)

    # 6. Account numbers: preserve as string to prevent scientific notation or precision loss
    df["CustomerAccountNumber"] = df["CustomerAccountNumber"].astype(str).str.strip()
    df["MerchantAccountNumber"] = df["MerchantAccountNumber"].astype(str).str.strip()

    # 7. Categorical strings: strip leading/trailing whitespace
    categorical_cols = [
        "BankNameSent", "BankNameReceived", "City", "Gender", "TransactionType",
        "Status", "DeviceType", "PaymentMethod", "MerchantName", "Purpose",
        "PaymentMode", "Currency"
    ]
    for col in categorical_cols:
        df[col] = df[col].astype(str).str.strip()

    # Create processed directory
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = out_dir / "upi_transactions_ingested.parquet"
    csv_path = out_dir / "upi_transactions_ingested.csv"

    # Save to Parquet and CSV
    # For parquet, ensure date is stored properly
    df_to_save = df.copy()
    df_to_save["TransactionDate"] = pd.to_datetime(df_to_save["TransactionDate"])
    df_to_save["TransactionTime"] = df_to_save["TransactionTime_str"]
    df_to_save = df_to_save.drop(columns=["TransactionTime_str"])

    df_to_save.to_parquet(parquet_path, index=False, engine="pyarrow")
    df_to_save.to_csv(csv_path, index=False)

    metadata = {
        "raw_file_path": str(raw_file.resolve()),
        "raw_file_size_bytes": file_size_bytes,
        "raw_sha256": sha256_hash,
        "processed_parquet_path": str(parquet_path.resolve()),
        "processed_csv_path": str(csv_path.resolve()),
        "total_records": len(df_to_save),
        "total_columns": len(df_to_save.columns),
        "columns": list(df_to_save.columns),
    }

    print(f"Standardized data exported to:")
    print(f"  - Parquet: {parquet_path} ({parquet_path.stat().st_size:,} bytes)")
    print(f"  - CSV:     {csv_path} ({csv_path.stat().st_size:,} bytes)")

    return df_to_save, metadata


if __name__ == "__main__":
    df, meta = ingest_raw_upi_data()
    print("Ingestion complete. Metadata:")
    for k, v in meta.items():
        if k != "columns":
            print(f"  {k}: {v}")
