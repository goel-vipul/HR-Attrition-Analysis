"""
02_load_data.py — Full pipeline orchestrator.

Runs the complete HR Attrition Analysis pipeline end-to-end:
    1. Data Acquisition (download from Kaggle)
    2. Data Cleaning
    3. ETL Load to MySQL
    4. Synthetic Time Dimension
    5. EDA & Visualization
    6. Feature Engineering + Model Training
    7. Risk Scoring
    8. Replacement Cost Calculation
    9. Excel Report Generation

Each phase is independently runnable and idempotent.
Run this script from the project root directory.

Usage:
    python sql/02_load_data.py          # Run full pipeline
    python sql/02_load_data.py --skip-download  # Skip Kaggle download (data already exists)
"""

import sys
import os
import argparse
import time
from pathlib import Path

# Ensure project root is on the path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def print_banner(phase_num: int, phase_name: str):
    """Print a formatted phase banner."""
    print("\n")
    print("╔" + "═" * 60 + "╗")
    print(f"║  Phase {phase_num}: {phase_name:<52}║")
    print("╚" + "═" * 60 + "╝")


def main():
    parser = argparse.ArgumentParser(
        description="HR Attrition Analysis — Full Pipeline Orchestrator"
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip Kaggle download if data/raw/hr_attrition_raw.csv already exists",
    )
    args = parser.parse_args()

    start_time = time.time()

    print("╔" + "═" * 60 + "╗")
    print("║  HR ATTRITION ANALYSIS — FULL PIPELINE                    ║")
    print("║  End-to-end execution of all phases                       ║")
    print("╚" + "═" * 60 + "╝")

    # ------------------------------------------------------------------
    # Phase 1: Data Acquisition
    # ------------------------------------------------------------------
    from src.config import DATA_RAW_DIR

    raw_csv = DATA_RAW_DIR / "hr_attrition_raw.csv"

    if args.skip_download and raw_csv.exists():
        print_banner(1, "DATA ACQUISITION (skipped — file exists)")
        print(f"[SKIP] Using existing file: {raw_csv}")
        import pandas as pd
        raw_df = pd.read_csv(raw_csv)
    else:
        print_banner(1, "DATA ACQUISITION")
        from src.data_acquisition import run as acquire_data
        raw_df = acquire_data()

    # ------------------------------------------------------------------
    # Phase 2: Data Cleaning
    # ------------------------------------------------------------------
    print_banner(2, "DATA CLEANING")
    from src.data_cleaning import run as clean_data
    cleaned_df = clean_data(raw_df)

    # ------------------------------------------------------------------
    # Phase 3: ETL Load to MySQL
    # ------------------------------------------------------------------
    print_banner(3, "ETL LOAD TO MySQL")
    from src.etl_load import run as etl_load
    etl_load(cleaned_df)

    # ------------------------------------------------------------------
    # Phase 3b: Synthetic Time Dimension
    # ------------------------------------------------------------------
    print_banner(3, "SYNTHETIC TIME DIMENSION")
    from src.synthetic_time_dimension import run as synthetic_time
    synthetic_time()

    # ------------------------------------------------------------------
    # Phase 4: EDA & Visualization
    # ------------------------------------------------------------------
    print_banner(4, "EDA & VISUALIZATION")
    from src.eda import run as run_eda
    run_eda()

    # ------------------------------------------------------------------
    # Phase 5: Feature Engineering + Model Training + Risk Scoring
    # ------------------------------------------------------------------
    print_banner(5, "FEATURE ENGINEERING & MODEL TRAINING")
    from src.feature_engineering import run as run_fe
    X, y, feature_names, df_encoded = run_fe()

    from src.train_model import run as run_training
    model, X, y, feature_names, df_encoded = run_training(X, y, feature_names, df_encoded)

    print_banner(5, "RISK SCORING")
    from src.risk_scoring import run as run_scoring
    results, model, X, df_encoded = run_scoring(model, X, y, feature_names, df_encoded)

    # ------------------------------------------------------------------
    # Phase 6: Replacement Cost
    # ------------------------------------------------------------------
    print_banner(6, "REPLACEMENT COST CALCULATION")
    from src.replacement_cost import run as run_cost
    exposure = run_cost()

    # ------------------------------------------------------------------
    # Phase 7: Excel Report
    # ------------------------------------------------------------------
    print_banner(7, "EXCEL REPORT GENERATION")
    from src.generate_excel_report import run as run_excel
    run_excel()

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    elapsed = time.time() - start_time
    print("\n")
    print("╔" + "═" * 60 + "╗")
    print("║  PIPELINE COMPLETE                                        ║")
    print("╚" + "═" * 60 + "╝")
    print(f"\n  Total execution time: {elapsed:.1f} seconds")
    print(f"\n  Outputs generated:")
    print(f"    • MySQL database: hr_attrition (8 tables)")
    print(f"    • EDA charts: outputs/eda_charts/")
    print(f"    • Model evaluation: outputs/model_evaluation.txt")
    print(f"    • Feature importances: outputs/feature_importances.csv")
    print(f"    • Chi-square test: outputs/chi_square_overtime_attrition.txt")
    print(f"    • Financial exposure: outputs/financial_exposure_summary.txt")
    print(f"    • Excel report: outputs/HR_Attrition_Report.xlsx")
    print(f"\n  Next step:")
    print(f"    Follow powerbi/PowerBI_Setup_Guide.md to build the")
    print(f"    Power BI dashboard connected to MySQL.\n")


if __name__ == "__main__":
    main()
