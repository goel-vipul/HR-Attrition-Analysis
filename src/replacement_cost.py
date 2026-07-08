"""
replacement_cost.py — Calculate estimated replacement cost exposure.

Formula (SRS §7.4):
    annual_salary = monthly_income * 12
    multiplier = {1: 0.5, 2: 0.75, 3: 1.0, 4: 1.5, 5: 2.0}[job_level]
    estimated_replacement_cost = annual_salary * multiplier

Computes for every employee, stores in the compensation table's
estimated_replacement_cost column, and calculates aggregate financial
exposure for the high-risk segment.
"""

import sys
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (
    REPLACEMENT_COST_MULTIPLIERS,
    get_sqlalchemy_engine,
    get_mysql_connection,
    OUTPUTS_DIR,
)


def compute_replacement_costs() -> pd.DataFrame:
    """
    Compute estimated_replacement_cost for every employee.

    Reads monthly_income and job_level from MySQL, applies the tiered
    multiplier formula, and returns a DataFrame with the results.
    """
    engine = get_sqlalchemy_engine()

    query = """
        SELECT
            e.employee_number,
            c.monthly_income,
            j.job_level,
            r.is_high_risk
        FROM employees e
        JOIN compensation c ON e.employee_number = c.employee_number
        JOIN job_roles j ON e.job_role_id = j.job_role_id
        JOIN risk_scores r ON e.employee_number = r.employee_number
    """
    df = pd.read_sql(query, engine)
    print(f"[OK] Loaded {len(df)} employees for replacement cost calculation")

    # Apply the replacement cost formula
    df["annual_salary"] = df["monthly_income"] * 12
    df["multiplier"] = df["job_level"].map(REPLACEMENT_COST_MULTIPLIERS)

    # Verify all job levels have multipliers
    unmapped = df[df["multiplier"].isna()]
    if not unmapped.empty:
        raise ValueError(
            f"Unmapped job levels found: {unmapped['job_level'].unique()}. "
            f"Expected levels: {list(REPLACEMENT_COST_MULTIPLIERS.keys())}"
        )

    df["estimated_replacement_cost"] = (
        df["annual_salary"] * df["multiplier"]
    ).astype(int)

    # Summary statistics
    print(f"\n[OK] Replacement costs computed:")
    print(f"     Total employees: {len(df)}")
    print(f"     Mean replacement cost: ${df['estimated_replacement_cost'].mean():,.0f}")
    print(f"     Median replacement cost: ${df['estimated_replacement_cost'].median():,.0f}")
    print(f"     Min: ${df['estimated_replacement_cost'].min():,.0f}")
    print(f"     Max: ${df['estimated_replacement_cost'].max():,.0f}")

    # By job level
    print(f"\n     Breakdown by Job Level:")
    for level in sorted(df["job_level"].unique()):
        level_data = df[df["job_level"] == level]
        mult = REPLACEMENT_COST_MULTIPLIERS[level]
        avg_cost = level_data["estimated_replacement_cost"].mean()
        count = len(level_data)
        print(f"       Level {level} ({mult}x): {count} employees, avg cost ${avg_cost:,.0f}")

    return df


def save_to_mysql(df: pd.DataFrame):
    """
    Update the compensation table with estimated_replacement_cost.
    """
    conn = get_mysql_connection()
    cursor = conn.cursor()

    try:
        # Update each employee's replacement cost
        update_sql = """
            UPDATE compensation
            SET estimated_replacement_cost = %s
            WHERE employee_number = %s
        """

        rows = [
            (int(row["estimated_replacement_cost"]), int(row["employee_number"]))
            for _, row in df.iterrows()
        ]

        cursor.executemany(update_sql, rows)
        conn.commit()

        # Verify
        cursor.execute(
            "SELECT COUNT(*) FROM compensation WHERE estimated_replacement_cost IS NOT NULL"
        )
        count = cursor.fetchone()[0]
        print(f"\n[OK] compensation table updated: {count} rows with replacement cost")

    except Exception as e:
        conn.rollback()
        raise RuntimeError(f"Replacement cost update failed: {e}")
    finally:
        cursor.close()
        conn.close()


def compute_aggregate_exposure(df: pd.DataFrame) -> dict:
    """
    Compute aggregate financial exposure metrics.

    Returns:
        Dictionary with headline exposure numbers.
    """
    high_risk = df[df["is_high_risk"] == 1]
    not_high_risk = df[df["is_high_risk"] == 0]

    total_exposure_all = df["estimated_replacement_cost"].sum()
    total_exposure_high_risk = high_risk["estimated_replacement_cost"].sum()
    avg_cost_high_risk = high_risk["estimated_replacement_cost"].mean() if len(high_risk) > 0 else 0

    exposure = {
        "total_employees": len(df),
        "high_risk_count": len(high_risk),
        "total_exposure_all": total_exposure_all,
        "total_exposure_high_risk": total_exposure_high_risk,
        "avg_cost_high_risk": avg_cost_high_risk,
        "exposure_concentration": (
            total_exposure_high_risk / total_exposure_all * 100
            if total_exposure_all > 0 else 0
        ),
    }

    print(f"\n[OK] Financial Exposure Summary:")
    print(f"     ╔══════════════════════════════════════════════════╗")
    print(f"     ║ HEADLINE: Total High-Risk Exposure              ║")
    print(f"     ║ ${total_exposure_high_risk:>14,.0f}                         ║")
    print(f"     ╚══════════════════════════════════════════════════╝")
    print(f"     High-risk headcount: {len(high_risk)} employees")
    print(f"     Avg replacement cost (high-risk): ${avg_cost_high_risk:,.0f}")
    print(f"     Total exposure (all employees): ${total_exposure_all:,.0f}")
    print(f"     Concentration: {exposure['exposure_concentration']:.1f}% of total exposure is in high-risk segment")

    # Save exposure summary
    summary_path = OUTPUTS_DIR / "financial_exposure_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Financial Exposure Summary — HR Attrition Risk\n")
        f.write("=" * 55 + "\n\n")
        f.write(f"Total Employees: {len(df)}\n")
        f.write(f"High-Risk Employees: {len(high_risk)} (top 20% by risk score)\n\n")
        f.write(f"Total Replacement Cost Exposure (all): ${total_exposure_all:,.0f}\n")
        f.write(f"Total Replacement Cost Exposure (high-risk): ${total_exposure_high_risk:,.0f}\n")
        f.write(f"Average Replacement Cost (high-risk): ${avg_cost_high_risk:,.0f}\n\n")
        f.write(f"Exposure Concentration: {exposure['exposure_concentration']:.1f}% of total\n")
        f.write(f"exposure is concentrated in the high-risk segment.\n")
    print(f"[OK] Exposure summary saved: {summary_path.name}")

    return exposure


def run():
    """Execute the full replacement cost pipeline."""
    print("=" * 60)
    print("  PHASE 6: REPLACEMENT COST CALCULATION")
    print("=" * 60)

    # Compute costs
    df = compute_replacement_costs()

    # Save to MySQL
    save_to_mysql(df)

    # Compute aggregate exposure
    exposure = compute_aggregate_exposure(df)

    print("\n[DONE] Replacement cost calculation complete.\n")
    return exposure


if __name__ == "__main__":
    run()
