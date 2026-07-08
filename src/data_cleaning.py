"""
data_cleaning.py — Clean and prepare the raw HR Attrition dataset.

Cleaning rules (SRS §5.2):
    1. Drop constant columns: EmployeeCount, Over18, StandardHours.
    2. Verify EmployeeNumber uniqueness (1,470 unique values expected).
    3. Verify zero missing values (report if any found).
    4. Encode Attrition → attrition_flag (1 = Yes, 0 = No).
    5. Encode OverTime → 1/0 integer.
    6. Compute salary_band from MonthlyIncome quartiles (SRS §3):
       Q1 = 'Low', Q2 = 'Medium', Q3 = 'High', Q4 = 'Very High'.

Returns a cleaned DataFrame ready for ETL into MySQL.
"""

import sys
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (
    DATA_RAW_DIR,
    COLUMNS_TO_DROP,
    EXPECTED_ROWS,
    SALARY_BAND_LABELS,
)


def load_raw_data() -> pd.DataFrame:
    """Load the immutable reference CSV from data/raw/."""
    raw_path = DATA_RAW_DIR / "hr_attrition_raw.csv"
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw data not found at {raw_path}.\n"
            "Run data_acquisition.py first to download the dataset."
        )
    df = pd.read_csv(raw_path)
    print(f"[OK] Loaded raw data: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def drop_constant_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop columns with zero analytical value (SRS §5.2):
      - EmployeeCount (always 1)
      - Over18 (always 'Y')
      - StandardHours (always 80)
    """
    # Verify they are indeed constant before dropping
    for col in COLUMNS_TO_DROP:
        if col in df.columns:
            n_unique = df[col].nunique()
            if n_unique != 1:
                print(
                    f"[WARN] Column '{col}' was expected to be constant "
                    f"but has {n_unique} unique values. Dropping anyway per SRS."
                )
    df = df.drop(columns=COLUMNS_TO_DROP, errors="ignore")
    print(f"[OK] Dropped constant columns: {COLUMNS_TO_DROP}")
    return df


def verify_employee_number(df: pd.DataFrame) -> None:
    """Verify EmployeeNumber is unique and has the expected count."""
    n_unique = df["EmployeeNumber"].nunique()
    n_total = len(df)
    if n_unique != n_total:
        raise ValueError(
            f"EmployeeNumber is NOT unique! "
            f"{n_unique} unique values in {n_total} rows."
        )
    if n_unique != EXPECTED_ROWS:
        print(
            f"[WARN] Expected {EXPECTED_ROWS} unique EmployeeNumbers, "
            f"found {n_unique}."
        )
    else:
        print(f"[OK] EmployeeNumber uniqueness verified: {n_unique} unique values")


def check_missing_values(df: pd.DataFrame) -> None:
    """
    Check for missing values. Report if any found (SRS §5.2).
    The dataset is expected to have no missing values.
    """
    missing = df.isnull().sum()
    total_missing = missing.sum()
    if total_missing > 0:
        print("[WARN] Missing values found (unexpected per SRS):")
        for col in missing[missing > 0].index:
            print(f"       {col}: {missing[col]} missing")
        print("[WARN] Reporting only — not imputing. Investigate manually.")
    else:
        print("[OK] Zero missing values confirmed")


def encode_attrition(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode Attrition column (SRS §5.2):
      - Keep original Attrition ('Yes'/'No') for readability in the database
      - Add attrition_flag: 1 = Yes, 0 = No for modeling
    """
    df["attrition_flag"] = df["Attrition"].map({"Yes": 1, "No": 0})

    # Verify encoding worked (no NaN in attrition_flag)
    if df["attrition_flag"].isnull().any():
        unexpected = df.loc[
            df["attrition_flag"].isnull(), "Attrition"
        ].unique()
        raise ValueError(
            f"Unexpected Attrition values found: {unexpected}. "
            "Expected only 'Yes' and 'No'."
        )

    yes_count = df["attrition_flag"].sum()
    no_count = len(df) - yes_count
    attrition_rate = yes_count / len(df) * 100
    print(
        f"[OK] Attrition encoded: {yes_count} Yes ({attrition_rate:.1f}%), "
        f"{no_count} No"
    )
    return df


def encode_overtime(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode OverTime to integer (SRS §6.3):
      - 1 = Yes, 0 = No
    The original string column is replaced with the integer encoding
    since the DB schema uses TINYINT(1) for over_time.
    """
    df["OverTime"] = df["OverTime"].map({"Yes": 1, "No": 0})

    if df["OverTime"].isnull().any():
        raise ValueError("Unexpected OverTime values found during encoding.")

    ot_count = df["OverTime"].sum()
    print(f"[OK] OverTime encoded: {ot_count} employees work overtime")
    return df


def compute_salary_bands(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute salary_band from MonthlyIncome quartiles (SRS §3):
      Q1 = 'Low', Q2 = 'Medium', Q3 = 'High', Q4 = 'Very High'

    Uses pd.qcut with labels to create quartile-based bins.
    """
    df["salary_band"] = pd.qcut(
        df["MonthlyIncome"],
        q=4,
        labels=SALARY_BAND_LABELS,
        duplicates="drop",
    )
    # Convert from categorical to string for MySQL compatibility
    df["salary_band"] = df["salary_band"].astype(str)

    # Print summary
    print("[OK] Salary bands computed (MonthlyIncome quartiles):")
    band_counts = df["salary_band"].value_counts().sort_index()
    for band, count in band_counts.items():
        print(f"       {band}: {count} employees")

    return df


def run(df: pd.DataFrame = None) -> pd.DataFrame:
    """
    Execute the full data cleaning pipeline.

    Args:
        df: Raw DataFrame. If None, loads from data/raw/hr_attrition_raw.csv.

    Returns:
        Cleaned DataFrame ready for ETL.
    """
    print("=" * 60)
    print("  PHASE 2: DATA CLEANING")
    print("=" * 60)

    if df is None:
        df = load_raw_data()
    else:
        df = df.copy()

    # Step 1: Drop constant columns
    df = drop_constant_columns(df)

    # Step 2: Verify EmployeeNumber uniqueness
    verify_employee_number(df)

    # Step 3: Check for missing values
    check_missing_values(df)

    # Step 4: Encode Attrition
    df = encode_attrition(df)

    # Step 5: Encode OverTime
    df = encode_overtime(df)

    # Step 6: Compute salary bands
    df = compute_salary_bands(df)

    print(
        f"\n[DONE] Data cleaning complete — "
        f"{df.shape[0]} rows, {df.shape[1]} columns.\n"
    )
    return df


if __name__ == "__main__":
    cleaned_df = run()
    print(cleaned_df.head())
    print(f"\nColumn dtypes:\n{cleaned_df.dtypes}")
