"""
generate_excel_report.py — Automated formatted Excel report via openpyxl.

Output: outputs/HR_Attrition_Report.xlsx (SRS §8)

Sheets:
    1. Summary — overall headcount, attrition rate, high-risk headcount,
       total exposure; bold headers, conditional formatting (red fill on rate >20%)
    2. By Department — table sorted desc by attrition rate + embedded chart image
    3. By Salary Band — same structure
    4. Overtime Impact — OverTime Yes vs No comparison with avg risk scores
    5. Monthly Trend — headcount, exits, rate from monthly_snapshot + chart image
    6. High-Risk Employees — actionable list sorted desc by risk_score

Formatting: frozen header row, auto-sized columns, currency format on costs,
percentage format on rates (SRS §8).
"""

import sys
from pathlib import Path

import pandas as pd
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import (
    Font, PatternFill, Alignment, Border, Side,
)
from openpyxl.drawing.image import Image as XlImage
from openpyxl.utils import get_column_letter
from openpyxl.formatting.rule import CellIsRule

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (
    get_sqlalchemy_engine,
    OUTPUTS_DIR,
    EDA_CHARTS_DIR,
)

# ---------------------------------------------------------------------------
# Style definitions
# ---------------------------------------------------------------------------
HEADER_FONT = Font(name="Calibri", bold=True, size=11, color="FFFFFF")
HEADER_FILL = PatternFill(start_color="2E86AB", end_color="2E86AB", fill_type="solid")
TITLE_FONT = Font(name="Calibri", bold=True, size=16, color="2E86AB")
SUBTITLE_FONT = Font(name="Calibri", bold=True, size=12, color="555555")
DATA_FONT = Font(name="Calibri", size=11)
CURRENCY_FORMAT = '$#,##0'
PERCENT_FORMAT = '0.0%'
NUMBER_FORMAT = '#,##0'
RED_FILL = PatternFill(start_color="FFCCCC", end_color="FFCCCC", fill_type="solid")
GREEN_FILL = PatternFill(start_color="CCFFCC", end_color="CCFFCC", fill_type="solid")
THIN_BORDER = Border(
    left=Side(style="thin", color="DDDDDD"),
    right=Side(style="thin", color="DDDDDD"),
    top=Side(style="thin", color="DDDDDD"),
    bottom=Side(style="thin", color="DDDDDD"),
)


def auto_size_columns(ws, min_width=10, max_width=35):
    """Auto-size all columns in a worksheet based on content width."""
    for col in ws.columns:
        max_len = 0
        col_letter = get_column_letter(col[0].column)
        for cell in col:
            try:
                cell_len = len(str(cell.value or ""))
                max_len = max(max_len, cell_len)
            except Exception:
                pass
        adjusted = min(max(max_len + 3, min_width), max_width)
        ws.column_dimensions[col_letter].width = adjusted


def apply_header_style(ws, row_num, num_cols):
    """Apply header styling to a row."""
    for col in range(1, num_cols + 1):
        cell = ws.cell(row=row_num, column=col)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = THIN_BORDER


def apply_data_style(ws, start_row, end_row, num_cols):
    """Apply data styling to a range of rows."""
    for row in range(start_row, end_row + 1):
        for col in range(1, num_cols + 1):
            cell = ws.cell(row=row, column=col)
            cell.font = DATA_FONT
            cell.border = THIN_BORDER
            cell.alignment = Alignment(vertical="center")


def write_table(ws, headers, data, start_row=1, formats=None):
    """
    Write a formatted table to a worksheet.

    Args:
        ws: Worksheet
        headers: List of column header strings
        data: List of rows (each row is a list/tuple of values)
        start_row: Row to start writing (1-indexed)
        formats: Dict mapping column index (0-based) to number format string

    Returns:
        Next available row number
    """
    # Write headers
    for col_idx, header in enumerate(headers, 1):
        ws.cell(row=start_row, column=col_idx, value=header)
    apply_header_style(ws, start_row, len(headers))

    # Write data
    for row_idx, row_data in enumerate(data, start_row + 1):
        for col_idx, value in enumerate(row_data, 1):
            cell = ws.cell(row=row_idx, column=col_idx, value=value)
            if formats and (col_idx - 1) in formats:
                cell.number_format = formats[col_idx - 1]

    end_row = start_row + len(data)
    apply_data_style(ws, start_row + 1, end_row, len(headers))

    return end_row + 1


def load_all_data():
    """Load all required data from MySQL for the report."""
    engine = get_sqlalchemy_engine()

    # Full dataset with all joins
    full_query = """
        SELECT
            e.employee_number, e.age, e.gender, e.over_time,
            e.attrition, e.attrition_flag,
            d.department_name,
            j.job_role_name, j.job_level,
            c.monthly_income, c.salary_band, c.estimated_replacement_cost,
            s.job_satisfaction, s.work_life_balance,
            r.risk_score, r.risk_score_no_overtime, r.is_high_risk
        FROM employees e
        JOIN departments d ON e.department_id = d.department_id
        JOIN job_roles j ON e.job_role_id = j.job_role_id
        JOIN compensation c ON e.employee_number = c.employee_number
        JOIN satisfaction_scores s ON e.employee_number = s.employee_number
        JOIN risk_scores r ON e.employee_number = r.employee_number
    """
    df = pd.read_sql(full_query, engine)

    # Monthly trend data
    trend_query = """
        SELECT
            snapshot_month,
            COUNT(*) AS headcount,
            SUM(is_exit_month) AS exits
        FROM monthly_snapshot
        GROUP BY snapshot_month
        ORDER BY snapshot_month
    """
    trend_df = pd.read_sql(trend_query, engine)
    trend_df["attrition_rate"] = trend_df["exits"] / trend_df["headcount"]

    return df, trend_df


def create_summary_sheet(wb, df):
    """Sheet 1: Summary — overall metrics with formatting."""
    ws = wb.active
    ws.title = "Summary"

    # Title
    ws.cell(row=1, column=1, value="HR Attrition Analysis — Summary Report").font = TITLE_FONT
    ws.merge_cells("A1:D1")
    ws.cell(row=2, column=1, value="Generated from MySQL database").font = SUBTITLE_FONT

    # Metrics
    total_headcount = len(df)
    attrition_count = df["attrition_flag"].sum()
    attrition_rate = attrition_count / total_headcount
    high_risk_count = df["is_high_risk"].sum()
    total_exposure = df.loc[df["is_high_risk"] == 1, "estimated_replacement_cost"].sum()
    avg_risk_score = df["risk_score"].mean()

    metrics = [
        ("Total Headcount", total_headcount, NUMBER_FORMAT),
        ("Total Attrition Count", attrition_count, NUMBER_FORMAT),
        ("Overall Attrition Rate", attrition_rate, PERCENT_FORMAT),
        ("High-Risk Headcount (Top 20%)", high_risk_count, NUMBER_FORMAT),
        ("Total High-Risk Exposure", total_exposure, CURRENCY_FORMAT),
        ("Average Risk Score", round(avg_risk_score, 1), "0.0"),
    ]

    row = 4
    headers = ["Metric", "Value"]
    ws.cell(row=row, column=1, value=headers[0])
    ws.cell(row=row, column=2, value=headers[1])
    apply_header_style(ws, row, 2)

    for metric_name, metric_value, fmt in metrics:
        row += 1
        ws.cell(row=row, column=1, value=metric_name).font = Font(name="Calibri", bold=True, size=11)
        cell = ws.cell(row=row, column=2, value=metric_value)
        cell.number_format = fmt
        cell.font = DATA_FONT
        cell.border = THIN_BORDER
        ws.cell(row=row, column=1).border = THIN_BORDER

    # Conditional formatting: red fill on attrition rate if > 20%
    rate_cell = f"B{4 + 3}"  # Row for attrition rate
    ws.conditional_formatting.add(
        rate_cell,
        CellIsRule(operator="greaterThan", formula=["0.20"], fill=RED_FILL),
    )

    # Freeze header
    ws.freeze_panes = "A5"
    auto_size_columns(ws)

    print("[OK] Summary sheet created")


def create_department_sheet(wb, df):
    """Sheet 2: By Department — table + embedded chart."""
    ws = wb.create_sheet("By Department")

    # Title
    ws.cell(row=1, column=1, value="Attrition Analysis by Department").font = TITLE_FONT
    ws.merge_cells("A1:E1")

    # Compute stats
    dept_stats = (
        df.groupby("department_name")
        .agg(
            headcount=("attrition_flag", "count"),
            attrition_count=("attrition_flag", "sum"),
        )
        .reset_index()
    )
    dept_stats["attrition_rate"] = dept_stats["attrition_count"] / dept_stats["headcount"]
    dept_stats = dept_stats.sort_values("attrition_rate", ascending=False)

    # Write table
    headers = ["Department", "Headcount", "Attrition Count", "Attrition Rate"]
    data = [
        (row["department_name"], row["headcount"], row["attrition_count"], row["attrition_rate"])
        for _, row in dept_stats.iterrows()
    ]
    formats = {3: PERCENT_FORMAT}
    next_row = write_table(ws, headers, data, start_row=3, formats=formats)

    # Embed chart image if it exists
    chart_path = EDA_CHARTS_DIR / "01_attrition_by_department.png"
    if chart_path.exists():
        img = XlImage(str(chart_path))
        img.width = 700
        img.height = 350
        ws.add_image(img, f"A{next_row + 1}")
        print("[OK] Department chart embedded")

    ws.freeze_panes = "A4"
    auto_size_columns(ws)
    print("[OK] By Department sheet created")


def create_salary_band_sheet(wb, df):
    """Sheet 3: By Salary Band — table + embedded chart."""
    ws = wb.create_sheet("By Salary Band")

    # Title
    ws.cell(row=1, column=1, value="Attrition Analysis by Salary Band").font = TITLE_FONT
    ws.merge_cells("A1:E1")

    # Compute stats
    band_order = ["Low", "Medium", "High", "Very High"]
    band_stats = (
        df.groupby("salary_band")
        .agg(
            headcount=("attrition_flag", "count"),
            attrition_count=("attrition_flag", "sum"),
        )
        .reset_index()
    )
    band_stats["attrition_rate"] = band_stats["attrition_count"] / band_stats["headcount"]
    band_stats["salary_band"] = pd.Categorical(
        band_stats["salary_band"], categories=band_order, ordered=True
    )
    band_stats = band_stats.sort_values("attrition_rate", ascending=False)

    # Write table
    headers = ["Salary Band", "Headcount", "Attrition Count", "Attrition Rate"]
    data = [
        (row["salary_band"], row["headcount"], row["attrition_count"], row["attrition_rate"])
        for _, row in band_stats.iterrows()
    ]
    formats = {3: PERCENT_FORMAT}
    next_row = write_table(ws, headers, data, start_row=3, formats=formats)

    # Embed chart
    chart_path = EDA_CHARTS_DIR / "02_attrition_by_salary_band.png"
    if chart_path.exists():
        img = XlImage(str(chart_path))
        img.width = 700
        img.height = 350
        ws.add_image(img, f"A{next_row + 1}")
        print("[OK] Salary band chart embedded")

    ws.freeze_panes = "A4"
    auto_size_columns(ws)
    print("[OK] By Salary Band sheet created")


def create_overtime_sheet(wb, df):
    """Sheet 4: Overtime Impact — comparison table."""
    ws = wb.create_sheet("Overtime Impact")

    # Title
    ws.cell(row=1, column=1, value="Overtime Impact on Attrition").font = TITLE_FONT
    ws.merge_cells("A1:F1")

    # Compute stats
    ot_stats = (
        df.groupby("over_time")
        .agg(
            headcount=("attrition_flag", "count"),
            attrition_count=("attrition_flag", "sum"),
            avg_risk_score=("risk_score", "mean"),
            avg_risk_no_ot=("risk_score_no_overtime", "mean"),
        )
        .reset_index()
    )
    ot_stats["attrition_rate"] = ot_stats["attrition_count"] / ot_stats["headcount"]
    ot_stats["label"] = ot_stats["over_time"].map({0: "No", 1: "Yes"})

    # Write table
    headers = [
        "Works Overtime", "Headcount", "Attrition Count",
        "Attrition Rate", "Avg Risk Score", "Avg Risk Score (No OT)"
    ]
    data = [
        (
            row["label"], row["headcount"], row["attrition_count"],
            row["attrition_rate"],
            round(row["avg_risk_score"], 1),
            round(row["avg_risk_no_ot"], 1),
        )
        for _, row in ot_stats.iterrows()
    ]
    formats = {3: PERCENT_FORMAT}
    next_row = write_table(ws, headers, data, start_row=3, formats=formats)

    # Add interpretation note
    note_row = next_row + 1
    ws.cell(row=note_row, column=1, value="Interpretation:").font = Font(
        name="Calibri", bold=True, size=11, italic=True
    )
    ws.cell(row=note_row + 1, column=1, value=(
        "The 'Avg Risk Score (No OT)' column shows the predicted risk score "
        "if overtime were removed for all employees currently working overtime. "
        "The difference indicates the potential impact of an overtime reduction policy."
    )).font = Font(name="Calibri", size=10, italic=True, color="666666")
    ws.merge_cells(f"A{note_row + 1}:F{note_row + 1}")

    # Embed chart
    chart_path = EDA_CHARTS_DIR / "03_attrition_by_overtime.png"
    if chart_path.exists():
        img = XlImage(str(chart_path))
        img.width = 600
        img.height = 350
        ws.add_image(img, f"A{note_row + 3}")
        print("[OK] Overtime chart embedded")

    ws.freeze_panes = "A4"
    auto_size_columns(ws)
    print("[OK] Overtime Impact sheet created")


def create_monthly_trend_sheet(wb, trend_df):
    """Sheet 5: Monthly Trend — headcount, exits, rate + chart."""
    ws = wb.create_sheet("Monthly Trend")

    # Title
    ws.cell(row=1, column=1, value="Monthly Attrition Trend (Synthetic Time Dimension)").font = TITLE_FONT
    ws.merge_cells("A1:E1")
    ws.cell(row=2, column=1, value=(
        "Note: Dates are derived from YearsAtCompany — see README for methodology"
    )).font = Font(name="Calibri", size=9, italic=True, color="999999")

    # Write table
    headers = ["Month", "Headcount", "Exits", "Attrition Rate"]
    data = [
        (
            str(row["snapshot_month"]),
            int(row["headcount"]),
            int(row["exits"]),
            row["attrition_rate"],
        )
        for _, row in trend_df.iterrows()
    ]
    formats = {3: PERCENT_FORMAT}
    next_row = write_table(ws, headers, data, start_row=4, formats=formats)

    # Embed chart
    chart_path = EDA_CHARTS_DIR / "06_monthly_attrition_trend.png"
    if chart_path.exists():
        img = XlImage(str(chart_path))
        img.width = 800
        img.height = 500
        # Place chart to the right of the data
        ws.add_image(img, f"F4")
        print("[OK] Monthly trend chart embedded")

    ws.freeze_panes = "A5"
    auto_size_columns(ws)
    print("[OK] Monthly Trend sheet created")


def create_high_risk_sheet(wb, df):
    """Sheet 6: High-Risk Employees — actionable list."""
    ws = wb.create_sheet("High-Risk Employees")

    # Title
    ws.cell(row=1, column=1, value="High-Risk Employee List").font = TITLE_FONT
    ws.merge_cells("A1:F1")
    ws.cell(row=2, column=1, value=(
        "Employees flagged in the top 20% by attrition risk score — "
        "sorted descending by risk score"
    )).font = Font(name="Calibri", size=10, italic=True, color="666666")

    # Filter high-risk employees
    high_risk = df[df["is_high_risk"] == 1].sort_values("risk_score", ascending=False)

    # Write table
    headers = [
        "Employee #", "Department", "Job Role", "Risk Score",
        "Risk Score (No OT)", "Estimated Replacement Cost"
    ]
    data = [
        (
            int(row["employee_number"]),
            row["department_name"],
            row["job_role_name"],
            int(row["risk_score"]),
            int(row["risk_score_no_overtime"]),
            int(row["estimated_replacement_cost"]) if pd.notna(row["estimated_replacement_cost"]) else 0,
        )
        for _, row in high_risk.iterrows()
    ]
    formats = {5: CURRENCY_FORMAT}
    next_row = write_table(ws, headers, data, start_row=4, formats=formats)

    # Summary at bottom
    summary_row = next_row + 1
    ws.cell(row=summary_row, column=1, value="TOTAL").font = Font(
        name="Calibri", bold=True, size=11
    )
    ws.cell(row=summary_row, column=4, value=f"Count: {len(high_risk)}").font = Font(
        name="Calibri", bold=True, size=11
    )
    total_cost = high_risk["estimated_replacement_cost"].sum()
    cost_cell = ws.cell(row=summary_row, column=6, value=int(total_cost))
    cost_cell.number_format = CURRENCY_FORMAT
    cost_cell.font = Font(name="Calibri", bold=True, size=11, color="C73E1D")

    ws.freeze_panes = "A5"
    auto_size_columns(ws)
    print(f"[OK] High-Risk Employees sheet created ({len(high_risk)} employees)")


def run():
    """Generate the complete Excel report."""
    print("=" * 60)
    print("  PHASE 7: EXCEL REPORT GENERATION")
    print("=" * 60)

    # Load data
    df, trend_df = load_all_data()
    print(f"[OK] Report data loaded: {len(df)} employees, {len(trend_df)} months")

    # Create workbook
    wb = Workbook()

    # Create all sheets
    create_summary_sheet(wb, df)
    create_department_sheet(wb, df)
    create_salary_band_sheet(wb, df)
    create_overtime_sheet(wb, df)
    create_monthly_trend_sheet(wb, trend_df)
    create_high_risk_sheet(wb, df)

    # Save
    output_path = OUTPUTS_DIR / "HR_Attrition_Report.xlsx"
    wb.save(str(output_path))
    print(f"\n[OK] Excel report saved: {output_path}")
    print("[DONE] Excel report generation complete.\n")

    return output_path


if __name__ == "__main__":
    run()
