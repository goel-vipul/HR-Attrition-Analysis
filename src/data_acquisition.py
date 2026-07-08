"""
data_acquisition.py — Download the IBM HR Attrition dataset from Kaggle.

Workflow (SRS §4):
    1. Verify kaggle.json credentials exist at ~/.kaggle/kaggle.json.
    2. Download & unzip the dataset to data/raw/.
    3. Load into pandas, validate shape (1470, 35) and column names.
    4. Save an immutable reference copy as data/raw/hr_attrition_raw.csv.

Raises clear errors with setup instructions if credentials are missing
or the dataset does not match expected schema.
"""

import os
import sys
import shutil
import subprocess
from pathlib import Path

import pandas as pd

# Add project root to path so config can be imported
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (
    DATA_RAW_DIR,
    EXPECTED_ROWS,
    EXPECTED_COLS,
    EXPECTED_COLUMNS,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
KAGGLE_DATASET = "pavansubhasht/ibm-hr-analytics-attrition-dataset"
RAW_CSV_NAME = "hr_attrition_raw.csv"
# The Kaggle dataset contains this filename after unzipping
KAGGLE_CSV_NAME = "WA_Fn-UseC_-HR-Employee-Attrition.csv"


def check_kaggle_credentials():
    """
    Verify that Kaggle API credentials are set up.
    Checks the standard locations for kaggle.json.
    """
    # Standard locations for kaggle.json
    kaggle_paths = [
        Path.home() / ".kaggle" / "kaggle.json",                 # Linux/Mac
        Path(os.environ.get("KAGGLE_CONFIG_DIR", "")) / "kaggle.json",
    ]

    # Also check Windows-specific path
    if os.name == "nt":
        kaggle_paths.append(
            Path(os.environ.get("USERPROFILE", "")) / ".kaggle" / "kaggle.json"
        )

    for path in kaggle_paths:
        if path.exists():
            print(f"[OK] Kaggle credentials found at: {path}")
            return True

    raise FileNotFoundError(
        "\n========================================\n"
        "  KAGGLE CREDENTIALS NOT FOUND\n"
        "========================================\n\n"
        "To download the dataset, you need Kaggle API credentials:\n\n"
        "1. Go to https://www.kaggle.com/settings\n"
        "2. Scroll to the 'API' section\n"
        "3. Click 'Create New Token' — this downloads 'kaggle.json'\n"
        "4. Place the file at:\n"
        f"     {Path.home() / '.kaggle' / 'kaggle.json'}\n"
        "   (Create the .kaggle folder if it doesn't exist)\n\n"
        "The file should contain:\n"
        '   {"username":"your_username","key":"your_api_key"}\n\n'
        "Then re-run this script.\n"
    )


def download_dataset():
    """
    Download the IBM HR Attrition dataset using the Kaggle CLI.
    Unzips directly to data/raw/.
    """
    print(f"[INFO] Downloading dataset: {KAGGLE_DATASET}")
    print(f"[INFO] Target directory: {DATA_RAW_DIR}")

    # Ensure directory exists
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)

    # Run kaggle CLI command
    cmd = [
        "kaggle", "datasets", "download",
        "-d", KAGGLE_DATASET,
        "-p", str(DATA_RAW_DIR),
        "--unzip",
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,
        )
        print(f"[OK] Download complete: {result.stdout.strip()}")
    except FileNotFoundError:
        raise RuntimeError(
            "The 'kaggle' CLI tool is not found. Install it with:\n"
            "  pip install kaggle\n"
            "Then ensure your kaggle.json is configured."
        )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            f"Kaggle download failed:\n  stdout: {e.stdout}\n  stderr: {e.stderr}"
        )


def validate_and_save(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate the downloaded DataFrame against expected schema (SRS §4.2, §5.1).

    Checks:
        - Shape is (1470, 35)
        - All 35 column names match EXPECTED_COLUMNS

    If validation fails, halts with a clear error — does NOT silently proceed.
    """
    # Check shape
    actual_rows, actual_cols = df.shape
    if actual_rows != EXPECTED_ROWS or actual_cols != EXPECTED_COLS:
        raise ValueError(
            f"Dataset shape mismatch!\n"
            f"  Expected: ({EXPECTED_ROWS}, {EXPECTED_COLS})\n"
            f"  Got:      ({actual_rows}, {actual_cols})\n"
            "The downloaded file may not be the correct dataset. "
            "Do NOT proceed — investigate the source."
        )
    print(f"[OK] Shape validated: ({actual_rows}, {actual_cols})")

    # Check column names
    actual_columns = sorted(df.columns.tolist())
    expected_sorted = sorted(EXPECTED_COLUMNS)
    if actual_columns != expected_sorted:
        missing = set(EXPECTED_COLUMNS) - set(df.columns)
        extra = set(df.columns) - set(EXPECTED_COLUMNS)
        raise ValueError(
            f"Column name mismatch!\n"
            f"  Missing columns: {missing or 'none'}\n"
            f"  Extra columns:   {extra or 'none'}\n"
            "Do NOT proceed — investigate the source."
        )
    print(f"[OK] All {EXPECTED_COLS} column names validated")

    return df


def run():
    """
    Execute the full data acquisition pipeline.
    Returns the validated raw DataFrame.
    """
    print("=" * 60)
    print("  PHASE 1: DATA ACQUISITION")
    print("=" * 60)

    # Step 1: Check credentials
    check_kaggle_credentials()

    # Step 2: Download dataset
    download_dataset()

    # Step 3: Load CSV
    # After unzipping, the file should be at data/raw/<KAGGLE_CSV_NAME>
    downloaded_csv = DATA_RAW_DIR / KAGGLE_CSV_NAME
    if not downloaded_csv.exists():
        # Try to find any CSV in the directory
        csv_files = list(DATA_RAW_DIR.glob("*.csv"))
        if csv_files:
            downloaded_csv = csv_files[0]
            print(f"[WARN] Expected file not found, using: {downloaded_csv.name}")
        else:
            raise FileNotFoundError(
                f"No CSV file found in {DATA_RAW_DIR} after download. "
                "Check the Kaggle dataset structure."
            )

    print(f"[INFO] Loading CSV: {downloaded_csv}")
    df = pd.read_csv(downloaded_csv)

    # Step 4: Validate
    df = validate_and_save(df)

    # Step 5: Save immutable reference copy
    raw_csv_path = DATA_RAW_DIR / RAW_CSV_NAME
    df.to_csv(raw_csv_path, index=False)
    print(f"[OK] Immutable reference copy saved: {raw_csv_path}")

    # Clean up original downloaded file if it's different from our reference copy
    if downloaded_csv.name != RAW_CSV_NAME and downloaded_csv.exists():
        downloaded_csv.unlink()
        print(f"[INFO] Cleaned up original download: {downloaded_csv.name}")

    print(f"\n[DONE] Data acquisition complete — {EXPECTED_ROWS} rows loaded.\n")
    return df


if __name__ == "__main__":
    run()
