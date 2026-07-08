"""
synthetic_time_dimension.py — Generate synthetic dates and monthly_snapshot table.

Purpose (SRS §6.5):
    The source dataset has no dates — only durations (YearsAtCompany, etc.).
    To enable month-by-month trend analysis, dates are back-calculated from
    the real YearsAtCompany field relative to a fixed anchor date, making
    every synthetic date traceable to a real column.

Generation logic:
    1. Anchor date: 2024-01-01 (data-as-of date, per SRS §3).
    2. For every employee:
       join_date = anchor_date - (YearsAtCompany × 365.25 days) + random_jitter(±14 days)
       Random jitter uses numpy.random.seed(42) for reproducibility.
    3. For attrition employees (attrition_flag = 1):
       exit_date = join_date + (YearsAtCompany × 365.25 days)
       (i.e., approximately equals anchor_date adjusted by jitter)
       Active employees (attrition_flag = 0) have exit_date = NULL.
    4. Build monthly_snapshot fact table:
       For each employee, for each month between join_date and (exit_date or anchor_date),
       insert one row with is_active=1 and is_exit_month=1 for the exit month.

This derivation is documented in the README (SRS §12) for interview defensibility.
"""

import sys
from pathlib import Path
from datetime import datetime, timedelta

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (
    ANCHOR_DATE,
    RANDOM_SEED,
    get_mysql_connection,
    get_sqlalchemy_engine,
)


def compute_synthetic_dates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute join_date and exit_date for each employee.

    Args:
        df: DataFrame with columns: employee_number, years_at_company, attrition_flag

    Returns:
        DataFrame with added columns: join_date, exit_date
    """
    np.random.seed(RANDOM_SEED)

    anchor = pd.Timestamp(ANCHOR_DATE)
    n = len(df)

    # Random jitter of ±14 days (applied to day-of-month only)
    jitter_days = np.random.randint(-14, 15, size=n)

    # Calculate join_date: anchor - (YearsAtCompany × 365.25 days) + jitter
    tenure_days = (df["years_at_company"].values * 365.25).astype(int)
    join_dates = pd.Series(
        [anchor - timedelta(days=int(td)) + timedelta(days=int(jd))
         for td, jd in zip(tenure_days, jitter_days)],
        index=df.index,
    )
    df = df.copy()
    df["join_date"] = join_dates

    # Calculate exit_date for attrition employees
    # exit_date = join_date + (YearsAtCompany × 365.25 days)
    # For active employees, exit_date = NaT (NULL)
    exit_dates = pd.Series([pd.NaT] * n, index=df.index)
    attrition_mask = df["attrition_flag"] == 1

    exit_dates[attrition_mask] = (
        df.loc[attrition_mask, "join_date"]
        + pd.to_timedelta(
            (df.loc[attrition_mask, "years_at_company"].values * 365.25).astype(int),
            unit="D",
        )
    )
    df["exit_date"] = exit_dates

    # Summary
    n_with_exit = df["exit_date"].notna().sum()
    print(f"[OK] Synthetic dates computed:")
    print(f"     Anchor date: {ANCHOR_DATE}")
    print(f"     Join dates range: {df['join_date'].min().date()} to {df['join_date'].max().date()}")
    print(f"     Employees with exit_date: {n_with_exit}")
    print(f"     Active employees (no exit_date): {n - n_with_exit}")

    return df


def build_monthly_snapshot(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the monthly_snapshot fact table.

    For each employee, for each month between join_date and (exit_date or anchor_date),
    insert one row with:
        - snapshot_month: 1st of the month
        - is_active: 1 (always, since they were employed that month)
        - is_exit_month: 1 if this is the month they left, 0 otherwise
    """
    anchor = pd.Timestamp(ANCHOR_DATE)
    records = []

    for _, row in df.iterrows():
        emp_num = int(row["employee_number"])
        join_date = row["join_date"]
        exit_date = row["exit_date"]

        # End date for monthly rows: exit_date if they left, else anchor_date
        end_date = exit_date if pd.notna(exit_date) else anchor

        # Generate monthly range from join_date to end_date
        # snapshot_month is always the 1st of the month
        start_month = join_date.replace(day=1)
        end_month = end_date.replace(day=1)

        # Generate all months in range
        months = pd.date_range(start=start_month, end=end_month, freq="MS")

        # Determine exit month (if applicable)
        exit_month = exit_date.replace(day=1) if pd.notna(exit_date) else None

        for month in months:
            is_exit = 1 if (exit_month is not None and month == exit_month) else 0
            records.append({
                "employee_number": emp_num,
                "snapshot_month": month.date(),
                "is_active": 1,
                "is_exit_month": is_exit,
            })

    snapshot_df = pd.DataFrame(records)

    # Summary
    n_months = len(snapshot_df)
    n_exits = snapshot_df["is_exit_month"].sum()
    month_range = f"{snapshot_df['snapshot_month'].min()} to {snapshot_df['snapshot_month'].max()}"
    print(f"[OK] Monthly snapshot built:")
    print(f"     Total rows: {n_months:,}")
    print(f"     Month range: {month_range}")
    print(f"     Exit month rows: {n_exits}")

    return snapshot_df


def load_to_mysql(snapshot_df: pd.DataFrame):
    """
    Load the monthly_snapshot DataFrame into MySQL.
    Truncates existing data for idempotency.
    """
    conn = get_mysql_connection()
    cursor = conn.cursor()

    try:
        # Truncate for idempotent reload
        cursor.execute("SET FOREIGN_KEY_CHECKS = 0")
        cursor.execute("TRUNCATE TABLE monthly_snapshot")
        cursor.execute("SET FOREIGN_KEY_CHECKS = 1")

        # Insert in batches
        insert_sql = """
            INSERT INTO monthly_snapshot
                (employee_number, snapshot_month, is_active, is_exit_month)
            VALUES (%s, %s, %s, %s)
        """

        batch_size = 5000
        rows = [
            (
                int(row["employee_number"]),
                row["snapshot_month"],
                int(row["is_active"]),
                int(row["is_exit_month"]),
            )
            for _, row in snapshot_df.iterrows()
        ]

        for i in range(0, len(rows), batch_size):
            batch = rows[i: i + batch_size]
            cursor.executemany(insert_sql, batch)
            print(f"     Inserted batch {i // batch_size + 1}: {len(batch)} rows")

        conn.commit()

        # Verify
        cursor.execute("SELECT COUNT(*) FROM monthly_snapshot")
        count = cursor.fetchone()[0]
        print(f"[OK] monthly_snapshot table loaded: {count:,} rows")

    except Exception as e:
        conn.rollback()
        raise RuntimeError(f"monthly_snapshot load failed: {e}")
    finally:
        cursor.close()
        conn.close()


def run():
    """
    Execute the full synthetic time dimension pipeline.
    Reads employee data from MySQL, computes synthetic dates,
    builds and loads the monthly_snapshot table.
    """
    print("=" * 60)
    print("  PHASE 3b: SYNTHETIC TIME DIMENSION")
    print("=" * 60)

    # Read employee data from MySQL (validates the DB layer is in use)
    engine = get_sqlalchemy_engine()
    query = """
        SELECT e.employee_number, t.years_at_company, e.attrition_flag
        FROM employees e
        JOIN tenure_history t ON e.employee_number = t.employee_number
    """
    df = pd.read_sql(query, engine)
    print(f"[OK] Loaded {len(df)} employees from MySQL for date computation")

    # Step 1: Compute synthetic join/exit dates
    df = compute_synthetic_dates(df)

    # Step 2: Build monthly snapshot
    snapshot_df = build_monthly_snapshot(df)

    # Step 3: Load to MySQL
    load_to_mysql(snapshot_df)

    print("[DONE] Synthetic time dimension complete.\n")
    return snapshot_df


if __name__ == "__main__":
    run()
