"""
risk_scoring.py — Score all employees with attrition risk and counterfactual scores.

Scoring logic (SRS §7.3):
    1. For every employee (full population, not just test set):
       risk_score = round(model.predict_proba(X)[:, 1] * 100)  → integer 0–100

    2. Counterfactual: for each employee, create a duplicate feature row
       identical except OverTime = 0 (No), compute risk_score_no_overtime.
       Employees whose actual OverTime is already "No" will have
       risk_score == risk_score_no_overtime.

    3. High-risk segment: top 20% of employees by risk_score (dynamic
       threshold, not a fixed score cutoff — SRS §3).

    4. Persist to MySQL risk_scores table.
"""

import sys
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (
    HIGH_RISK_PERCENTILE,
    get_mysql_connection,
)


def compute_risk_scores(model, X: pd.DataFrame, df_encoded: pd.DataFrame):
    """
    Compute risk scores for all employees.

    Args:
        model: Trained RandomForestClassifier
        X: Feature matrix (same features used in training)
        df_encoded: Full DataFrame with employee_number and over_time columns

    Returns:
        DataFrame with: employee_number, risk_score, risk_score_no_overtime, is_high_risk
    """
    print("=" * 60)
    print("  PHASE 5c: RISK SCORING")
    print("=" * 60)

    # -----------------------------------------------------------------------
    # Step 1: Actual risk scores for all employees
    # -----------------------------------------------------------------------
    risk_proba = model.predict_proba(X)[:, 1]
    risk_scores = np.round(risk_proba * 100).astype(int)

    print(f"[OK] Risk scores computed for {len(risk_scores)} employees")
    print(f"     Mean risk score: {risk_scores.mean():.1f}")
    print(f"     Median risk score: {np.median(risk_scores):.1f}")
    print(f"     Min: {risk_scores.min()}, Max: {risk_scores.max()}")

    # -----------------------------------------------------------------------
    # Step 2: Counterfactual risk scores (OverTime forced to 0)
    # -----------------------------------------------------------------------
    X_counterfactual = X.copy()

    # Find the over_time column(s) in the feature matrix
    overtime_col = [c for c in X.columns if c.lower() == "over_time"]
    if overtime_col:
        X_counterfactual[overtime_col[0]] = 0
        print(f"[OK] Counterfactual: set '{overtime_col[0]}' = 0 for all employees")
    else:
        print("[WARN] 'over_time' column not found in features — counterfactual may be identical")

    risk_proba_no_ot = model.predict_proba(X_counterfactual)[:, 1]
    risk_scores_no_ot = np.round(risk_proba_no_ot * 100).astype(int)

    # Verify: employees with OverTime=0 should have identical scores
    if overtime_col:
        ot_mask = X[overtime_col[0]] == 0
        diff_check = (risk_scores[ot_mask] != risk_scores_no_ot[ot_mask]).sum()
        print(f"[OK] Non-overtime employees with score diff: {diff_check}")

    # -----------------------------------------------------------------------
    # Step 3: High-risk threshold (top 20% — SRS §3)
    # -----------------------------------------------------------------------
    threshold = np.percentile(risk_scores, HIGH_RISK_PERCENTILE)
    is_high_risk = (risk_scores >= threshold).astype(int)

    high_risk_count = is_high_risk.sum()
    high_risk_pct = high_risk_count / len(risk_scores) * 100

    print(f"\n[OK] High-risk threshold (top {100 - HIGH_RISK_PERCENTILE}%):")
    print(f"     Threshold score: ≥ {threshold}")
    print(f"     High-risk employees: {high_risk_count} ({high_risk_pct:.1f}%)")

    # -----------------------------------------------------------------------
    # Step 4: Build results DataFrame
    # -----------------------------------------------------------------------
    results = pd.DataFrame({
        "employee_number": df_encoded["employee_number"].values,
        "risk_score": risk_scores,
        "risk_score_no_overtime": risk_scores_no_ot,
        "is_high_risk": is_high_risk,
    })

    # Summary statistics
    print(f"\n     Avg risk score change (with OT → without OT):")
    avg_diff = (results["risk_score"] - results["risk_score_no_overtime"]).mean()
    print(f"       All employees: {avg_diff:.1f} points")
    if overtime_col:
        ot_employees = results[X[overtime_col[0]] == 1]
        if len(ot_employees) > 0:
            avg_diff_ot = (
                ot_employees["risk_score"] - ot_employees["risk_score_no_overtime"]
            ).mean()
            print(f"       Overtime employees only: {avg_diff_ot:.1f} points")

    return results


def save_to_mysql(results: pd.DataFrame):
    """
    Persist risk scores to the MySQL risk_scores table.
    Uses TRUNCATE + INSERT for idempotent reload.
    """
    conn = get_mysql_connection()
    cursor = conn.cursor()

    try:
        # Truncate for idempotent reload
        cursor.execute("SET FOREIGN_KEY_CHECKS = 0")
        cursor.execute("TRUNCATE TABLE risk_scores")
        cursor.execute("SET FOREIGN_KEY_CHECKS = 1")

        # Insert all risk scores
        insert_sql = """
            INSERT INTO risk_scores
                (employee_number, risk_score, risk_score_no_overtime, is_high_risk)
            VALUES (%s, %s, %s, %s)
        """

        rows = [
            (
                int(row["employee_number"]),
                int(row["risk_score"]),
                int(row["risk_score_no_overtime"]),
                int(row["is_high_risk"]),
            )
            for _, row in results.iterrows()
        ]

        cursor.executemany(insert_sql, rows)
        conn.commit()

        # Verify
        cursor.execute("SELECT COUNT(*) FROM risk_scores")
        count = cursor.fetchone()[0]
        cursor.execute("SELECT SUM(is_high_risk) FROM risk_scores")
        hr_count = cursor.fetchone()[0]
        print(f"\n[OK] risk_scores table loaded: {count} rows, {hr_count} high-risk")

    except Exception as e:
        conn.rollback()
        raise RuntimeError(f"risk_scores load failed: {e}")
    finally:
        cursor.close()
        conn.close()


def run(model=None, X=None, y=None, feature_names=None, df_encoded=None):
    """
    Execute the risk scoring pipeline.
    If model/X are not provided, runs training pipeline first.
    """
    if model is None or X is None or df_encoded is None:
        from src.train_model import run as run_training
        model, X, y, feature_names, df_encoded = run_training()

    results = compute_risk_scores(model, X, df_encoded)
    save_to_mysql(results)

    print("\n[DONE] Risk scoring complete.\n")
    return results, model, X, df_encoded


if __name__ == "__main__":
    run()
