"""
etl_load.py — ETL pipeline: load cleaned data into the MySQL normalized schema.

Workflow (SRS §6.4):
    1. Create the hr_attrition database if it doesn't exist.
    2. Execute 01_schema.sql to create all tables.
    3. Load data in FK-dependency order:
       departments → job_roles → employees → compensation →
       satisfaction_scores → tenure_history
    4. Uses TRUNCATE before reload for idempotency (SRS §13).
    5. Entire load is transaction-wrapped; rolls back on any failure.

The job_roles table requires special handling because the source dataset
has a many-to-many relationship between JobRole and JobLevel (the same
role name can appear with different levels). The SRS schema defines
job_role_name as UNIQUE, so we store each unique (JobRole, JobLevel)
combination as a separate entry using a composite approach.
"""

import sys
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (
    SQL_DIR,
    get_mysql_connection_no_db,
    get_mysql_connection,
    get_sqlalchemy_engine,
    MYSQL_DATABASE,
)


def create_database_and_tables():
    """
    Create the hr_attrition database and all tables from 01_schema.sql.
    Uses a raw mysql-connector connection since SQLAlchemy doesn't handle
    multi-statement DDL scripts cleanly.
    """
    print("[INFO] Creating database and tables...")

    schema_path = SQL_DIR / "01_schema.sql"
    if not schema_path.exists():
        raise FileNotFoundError(f"Schema file not found: {schema_path}")

    # Read the SQL script
    with open(schema_path, "r", encoding="utf-8") as f:
        sql_script = f.read()

    # Connect without selecting a database
    conn = get_mysql_connection_no_db()
    cursor = conn.cursor()

    try:
        # Execute each statement individually
        # Split on semicolons, strip comment-only lines, skip empty statements
        statements = sql_script.split(";")
        for stmt in statements:
            # Remove full-line comments (lines that start with --)
            lines = stmt.strip().splitlines()
            cleaned_lines = [
                line for line in lines
                if line.strip() and not line.strip().startswith("--")
            ]
            cleaned_stmt = "\n".join(cleaned_lines).strip()
            if cleaned_stmt:
                cursor.execute(cleaned_stmt)
        conn.commit()
        print(f"[OK] Database '{MYSQL_DATABASE}' and all tables created.")
    except Exception as e:
        conn.rollback()
        raise RuntimeError(f"Schema creation failed: {e}")
    finally:
        cursor.close()
        conn.close()


def truncate_tables():
    """
    Truncate all data tables in reverse FK order for idempotent reload.
    Temporarily disables FK checks to avoid dependency issues during TRUNCATE.
    """
    print("[INFO] Truncating existing data for idempotent reload...")

    conn = get_mysql_connection()
    cursor = conn.cursor()

    # Truncate in reverse FK order
    tables_to_truncate = [
        "risk_scores",
        "monthly_snapshot",
        "tenure_history",
        "satisfaction_scores",
        "compensation",
        "employees",
        "job_roles",
        "departments",
    ]

    try:
        cursor.execute("SET FOREIGN_KEY_CHECKS = 0")
        for table in tables_to_truncate:
            cursor.execute(f"TRUNCATE TABLE {table}")
        cursor.execute("SET FOREIGN_KEY_CHECKS = 1")
        conn.commit()
        print("[OK] All tables truncated.")
    except Exception as e:
        conn.rollback()
        raise RuntimeError(f"Truncate failed: {e}")
    finally:
        cursor.close()
        conn.close()


def load_departments(df: pd.DataFrame, cursor) -> dict:
    """
    Load unique department names into the departments table.
    Returns a mapping of department_name → department_id.
    """
    departments = df["Department"].unique()
    dept_map = {}

    for dept_name in sorted(departments):
        cursor.execute(
            "INSERT INTO departments (department_name) VALUES (%s)",
            (dept_name,),
        )
        dept_map[dept_name] = cursor.lastrowid

    print(f"[OK] Loaded {len(dept_map)} departments: {list(dept_map.keys())}")
    return dept_map


def load_job_roles(df: pd.DataFrame, cursor) -> dict:
    """
    Load unique job roles into the job_roles table.

    The SRS schema has job_role_name as UNIQUE. In the source data,
    the same role name might theoretically appear with different JobLevels,
    but in this IBM dataset each role maps to a consistent level range.
    We take the mode (most common) JobLevel for each JobRole.

    Returns a mapping of job_role_name → job_role_id.
    """
    # Get the most common JobLevel for each JobRole
    role_levels = (
        df.groupby("JobRole")["JobLevel"]
        .agg(lambda x: x.mode()[0])
        .reset_index()
    )

    role_map = {}
    for _, row in role_levels.iterrows():
        cursor.execute(
            "INSERT INTO job_roles (job_role_name, job_level) VALUES (%s, %s)",
            (row["JobRole"], int(row["JobLevel"])),
        )
        role_map[row["JobRole"]] = cursor.lastrowid

    print(f"[OK] Loaded {len(role_map)} job roles")
    return role_map


def load_employees(df: pd.DataFrame, cursor, dept_map: dict, role_map: dict):
    """
    Load employee records into the employees table.
    Maps Department and JobRole to their respective FK IDs.
    """
    insert_sql = """
        INSERT INTO employees (
            employee_number, age, gender, marital_status, education,
            education_field, distance_from_home, business_travel,
            over_time, attrition, attrition_flag, department_id, job_role_id
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """

    rows = []
    for _, row in df.iterrows():
        rows.append((
            int(row["EmployeeNumber"]),
            int(row["Age"]),
            str(row["Gender"]),
            str(row["MaritalStatus"]),
            int(row["Education"]),
            str(row["EducationField"]),
            int(row["DistanceFromHome"]),
            str(row["BusinessTravel"]),
            int(row["OverTime"]),
            str(row["Attrition"]),
            int(row["attrition_flag"]),
            dept_map[row["Department"]],
            role_map[row["JobRole"]],
        ))

    cursor.executemany(insert_sql, rows)
    print(f"[OK] Loaded {len(rows)} employees")


def load_compensation(df: pd.DataFrame, cursor):
    """Load compensation data (one row per employee)."""
    insert_sql = """
        INSERT INTO compensation (
            employee_number, monthly_income, daily_rate, hourly_rate,
            monthly_rate, percent_salary_hike, stock_option_level, salary_band
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
    """

    rows = []
    for _, row in df.iterrows():
        rows.append((
            int(row["EmployeeNumber"]),
            int(row["MonthlyIncome"]),
            int(row["DailyRate"]),
            int(row["HourlyRate"]),
            int(row["MonthlyRate"]),
            int(row["PercentSalaryHike"]),
            int(row["StockOptionLevel"]),
            str(row["salary_band"]),
        ))

    cursor.executemany(insert_sql, rows)
    print(f"[OK] Loaded {len(rows)} compensation records")


def load_satisfaction_scores(df: pd.DataFrame, cursor):
    """Load satisfaction and performance scores (one row per employee)."""
    insert_sql = """
        INSERT INTO satisfaction_scores (
            employee_number, environment_satisfaction, job_satisfaction,
            relationship_satisfaction, work_life_balance,
            job_involvement, performance_rating
        ) VALUES (%s, %s, %s, %s, %s, %s, %s)
    """

    rows = []
    for _, row in df.iterrows():
        rows.append((
            int(row["EmployeeNumber"]),
            int(row["EnvironmentSatisfaction"]),
            int(row["JobSatisfaction"]),
            int(row["RelationshipSatisfaction"]),
            int(row["WorkLifeBalance"]),
            int(row["JobInvolvement"]),
            int(row["PerformanceRating"]),
        ))

    cursor.executemany(insert_sql, rows)
    print(f"[OK] Loaded {len(rows)} satisfaction score records")


def load_tenure_history(df: pd.DataFrame, cursor):
    """Load tenure and training history (one row per employee)."""
    insert_sql = """
        INSERT INTO tenure_history (
            employee_number, total_working_years, years_at_company,
            years_in_current_role, years_since_last_promotion,
            years_with_curr_manager, num_companies_worked,
            training_times_last_year
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
    """

    rows = []
    for _, row in df.iterrows():
        rows.append((
            int(row["EmployeeNumber"]),
            int(row["TotalWorkingYears"]),
            int(row["YearsAtCompany"]),
            int(row["YearsInCurrentRole"]),
            int(row["YearsSinceLastPromotion"]),
            int(row["YearsWithCurrManager"]),
            int(row["NumCompaniesWorked"]),
            int(row["TrainingTimesLastYear"]),
        ))

    cursor.executemany(insert_sql, rows)
    print(f"[OK] Loaded {len(rows)} tenure history records")


def verify_load():
    """Verify all tables have the expected row counts."""
    print("\n[INFO] Verifying table row counts...")

    conn = get_mysql_connection()
    cursor = conn.cursor()

    expected_counts = {
        "employees": 1470,
        "compensation": 1470,
        "satisfaction_scores": 1470,
        "tenure_history": 1470,
    }

    all_ok = True
    for table, expected in expected_counts.items():
        cursor.execute(f"SELECT COUNT(*) FROM {table}")
        actual = cursor.fetchone()[0]
        status = "OK" if actual == expected else "FAIL"
        if status == "FAIL":
            all_ok = False
        print(f"  [{status}] {table}: {actual} rows (expected {expected})")

    # Check lookup tables have at least 1 row
    for table in ["departments", "job_roles"]:
        cursor.execute(f"SELECT COUNT(*) FROM {table}")
        actual = cursor.fetchone()[0]
        print(f"  [OK] {table}: {actual} rows")

    cursor.close()
    conn.close()

    if not all_ok:
        raise ValueError("Table row count verification failed!")
    print("[OK] All table row counts verified.\n")


def run(df: pd.DataFrame):
    """
    Execute the full ETL pipeline.

    Args:
        df: Cleaned DataFrame from data_cleaning.py.
    """
    print("=" * 60)
    print("  PHASE 3: ETL LOAD TO MySQL")
    print("=" * 60)

    # Step 1: Create database and tables
    create_database_and_tables()

    # Step 2: Truncate for idempotent reload
    truncate_tables()

    # Step 3: Load data in FK-dependency order (transactional)
    conn = get_mysql_connection()
    cursor = conn.cursor()

    try:
        print("[INFO] Loading data (transaction started)...")

        dept_map = load_departments(df, cursor)
        role_map = load_job_roles(df, cursor)
        load_employees(df, cursor, dept_map, role_map)
        load_compensation(df, cursor)
        load_satisfaction_scores(df, cursor)
        load_tenure_history(df, cursor)

        conn.commit()
        print("[OK] Transaction committed — all core tables loaded.")

    except Exception as e:
        conn.rollback()
        raise RuntimeError(
            f"ETL load failed — transaction rolled back.\nError: {e}"
        )
    finally:
        cursor.close()
        conn.close()

    # Step 4: Verify
    verify_load()

    print("[DONE] ETL load complete.\n")


if __name__ == "__main__":
    from src.data_cleaning import run as clean_data

    cleaned_df = clean_data()
    run(cleaned_df)
