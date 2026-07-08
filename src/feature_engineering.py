"""
feature_engineering.py — Prepare features for the Random Forest model.

Feature engineering steps (SRS §7.2):
    1. tenure_bucket: bin years_at_company into '0-2', '3-5', '6-10', '10+'.
    2. One-hot encode categorical variables:
       department_name, job_role_name, business_travel,
       marital_status, education_field, gender.
    3. Final feature set: all numeric + one-hot columns, excluding
       identifiers (employee_number) and target (attrition_flag, attrition).

Returns feature matrix X, target vector y, feature names, and the full
DataFrame (with employee_number preserved for risk score assignment).
"""

import sys
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import TENURE_BINS, TENURE_LABELS, get_sqlalchemy_engine


def load_modeling_data() -> pd.DataFrame:
    """
    Load the full denormalized dataset from MySQL for modeling.
    Reads from MySQL to validate the DB layer is in use.
    """
    engine = get_sqlalchemy_engine()
    query = """
        SELECT
            e.employee_number, e.age, e.gender, e.marital_status,
            e.education, e.education_field, e.distance_from_home,
            e.business_travel, e.over_time, e.attrition, e.attrition_flag,
            d.department_name,
            j.job_role_name, j.job_level,
            c.monthly_income, c.daily_rate, c.hourly_rate, c.monthly_rate,
            c.percent_salary_hike, c.stock_option_level, c.salary_band,
            s.environment_satisfaction, s.job_satisfaction,
            s.relationship_satisfaction, s.work_life_balance,
            s.job_involvement, s.performance_rating,
            t.total_working_years, t.years_at_company,
            t.years_in_current_role, t.years_since_last_promotion,
            t.years_with_curr_manager, t.num_companies_worked,
            t.training_times_last_year
        FROM employees e
        JOIN departments d ON e.department_id = d.department_id
        JOIN job_roles j ON e.job_role_id = j.job_role_id
        JOIN compensation c ON e.employee_number = c.employee_number
        JOIN satisfaction_scores s ON e.employee_number = s.employee_number
        JOIN tenure_history t ON e.employee_number = t.employee_number
    """
    df = pd.read_sql(query, engine)
    print(f"[OK] Loaded modeling data from MySQL: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def add_tenure_bucket(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add tenure_bucket feature: bin years_at_company into categories.
    Bins: 0-2, 3-5, 6-10, 10+ (SRS §7.2).
    """
    df = df.copy()
    df["tenure_bucket"] = pd.cut(
        df["years_at_company"],
        bins=TENURE_BINS,
        labels=TENURE_LABELS,
        right=True,
        include_lowest=True,
    )
    df["tenure_bucket"] = df["tenure_bucket"].astype(str)

    print("[OK] tenure_bucket feature added:")
    for bucket, count in df["tenure_bucket"].value_counts().sort_index().items():
        print(f"     {bucket}: {count} employees")

    return df


def prepare_features(df: pd.DataFrame):
    """
    Prepare the feature matrix X and target vector y for modeling.

    Steps:
        1. One-hot encode categorical variables.
        2. Drop identifiers and target columns.
        3. Drop salary_band (already used as a feature via its encoding).

    Returns:
        X: Feature matrix (DataFrame)
        y: Target vector (Series)
        feature_names: List of feature column names
        df_full: Full DataFrame with employee_number preserved
    """
    df = df.copy()

    # Columns to one-hot encode (SRS §7.2)
    categorical_cols = [
        "department_name",
        "job_role_name",
        "business_travel",
        "marital_status",
        "education_field",
        "gender",
        "salary_band",
        "tenure_bucket",
    ]

    # One-hot encode
    df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=False)

    # Convert boolean columns to int (from get_dummies)
    bool_cols = df_encoded.select_dtypes(include=["bool"]).columns
    df_encoded[bool_cols] = df_encoded[bool_cols].astype(int)

    # Columns to exclude from features
    exclude_cols = [
        "employee_number",  # identifier
        "attrition_flag",   # target
        "attrition",        # target (string version)
    ]

    # Build feature matrix
    feature_cols = [c for c in df_encoded.columns if c not in exclude_cols]
    X = df_encoded[feature_cols]
    y = df_encoded["attrition_flag"]

    # Verify no non-numeric columns remain
    non_numeric = X.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        raise ValueError(
            f"Non-numeric columns found in feature matrix: {non_numeric}. "
            "These need to be encoded or dropped."
        )

    print(f"[OK] Feature matrix prepared:")
    print(f"     Features: {X.shape[1]} columns")
    print(f"     Samples:  {X.shape[0]} rows")
    print(f"     Target distribution: {y.value_counts().to_dict()}")

    return X, y, feature_cols, df_encoded


def run():
    """
    Execute the full feature engineering pipeline.
    Returns X, y, feature_names, and the full encoded DataFrame.
    """
    print("=" * 60)
    print("  PHASE 5a: FEATURE ENGINEERING")
    print("=" * 60)

    # Load data from MySQL
    df = load_modeling_data()

    # Add tenure_bucket
    df = add_tenure_bucket(df)

    # Prepare features
    X, y, feature_names, df_encoded = prepare_features(df)

    print(f"\n[DONE] Feature engineering complete.\n")
    return X, y, feature_names, df_encoded


if __name__ == "__main__":
    X, y, feature_names, df_encoded = run()
    print(f"\nFeature columns ({len(feature_names)}):")
    for i, name in enumerate(feature_names, 1):
        print(f"  {i:3d}. {name}")
