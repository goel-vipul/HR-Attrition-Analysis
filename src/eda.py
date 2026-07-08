"""
eda.py — Exploratory Data Analysis with visualizations.

All analyses read from MySQL (not the raw CSV) to validate the DB layer is
actually in use (SRS §7.1).

Charts produced (saved to outputs/eda_charts/):
    1. Attrition rate by department — bar chart
    2. Attrition rate by salary band — bar chart
    3. Attrition rate by overtime — bar chart + chi-square test
    4. Attrition rate by job satisfaction & work-life balance — heatmap
    5. Correlation heatmap of numeric features vs attrition_flag
    6. Monthly attrition trend — line chart from monthly_snapshot
"""

import sys
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving charts
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import EDA_CHARTS_DIR, OUTPUTS_DIR, get_sqlalchemy_engine

# ---------------------------------------------------------------------------
# Chart style configuration — professional, visually appealing
# ---------------------------------------------------------------------------
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
plt.rcParams.update({
    "figure.figsize": (10, 6),
    "figure.dpi": 150,
    "axes.titleweight": "bold",
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.3,
})

# Color palette
COLORS = {
    "primary": "#2E86AB",
    "secondary": "#A23B72",
    "accent": "#F18F01",
    "danger": "#C73E1D",
    "success": "#3B8132",
    "attrition_yes": "#E74C3C",
    "attrition_no": "#2ECC71",
}


def load_full_dataset() -> pd.DataFrame:
    """
    Load the full denormalized dataset from MySQL by joining all tables.
    This is the primary data source for all EDA analyses.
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
    print(f"[OK] Loaded full dataset from MySQL: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def chart_attrition_by_department(df: pd.DataFrame):
    """
    Chart 1: Attrition count and attrition rate (%) by department — bar chart.
    """
    dept_stats = (
        df.groupby("department_name")
        .agg(
            headcount=("attrition_flag", "count"),
            attrition_count=("attrition_flag", "sum"),
        )
        .reset_index()
    )
    dept_stats["attrition_rate"] = (
        dept_stats["attrition_count"] / dept_stats["headcount"] * 100
    )
    dept_stats = dept_stats.sort_values("attrition_rate", ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Attrition count
    bars1 = axes[0].bar(
        dept_stats["department_name"],
        dept_stats["attrition_count"],
        color=COLORS["danger"],
        edgecolor="white",
        linewidth=0.8,
    )
    axes[0].set_title("Attrition Count by Department")
    axes[0].set_xlabel("Department")
    axes[0].set_ylabel("Attrition Count")
    for bar, val in zip(bars1, dept_stats["attrition_count"]):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
            str(val), ha="center", va="bottom", fontweight="bold", fontsize=11,
        )

    # Attrition rate
    bars2 = axes[1].bar(
        dept_stats["department_name"],
        dept_stats["attrition_rate"],
        color=COLORS["primary"],
        edgecolor="white",
        linewidth=0.8,
    )
    axes[1].set_title("Attrition Rate (%) by Department")
    axes[1].set_xlabel("Department")
    axes[1].set_ylabel("Attrition Rate (%)")
    for bar, val in zip(bars2, dept_stats["attrition_rate"]):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
            f"{val:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=11,
        )

    plt.suptitle("Department-Level Attrition Analysis", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_path = EDA_CHARTS_DIR / "01_attrition_by_department.png"
    plt.savefig(save_path)
    plt.close()
    print(f"[OK] Saved: {save_path.name}")


def chart_attrition_by_salary_band(df: pd.DataFrame):
    """
    Chart 2: Attrition rate by salary band — bar chart.
    """
    band_order = ["Low", "Medium", "High", "Very High"]
    band_stats = (
        df.groupby("salary_band")
        .agg(
            headcount=("attrition_flag", "count"),
            attrition_count=("attrition_flag", "sum"),
        )
        .reset_index()
    )
    band_stats["attrition_rate"] = (
        band_stats["attrition_count"] / band_stats["headcount"] * 100
    )
    # Reorder by salary band
    band_stats["salary_band"] = pd.Categorical(
        band_stats["salary_band"], categories=band_order, ordered=True
    )
    band_stats = band_stats.sort_values("salary_band")

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#E74C3C", "#F39C12", "#3498DB", "#2ECC71"]
    bars = ax.bar(
        band_stats["salary_band"].astype(str),
        band_stats["attrition_rate"],
        color=colors,
        edgecolor="white",
        linewidth=0.8,
    )

    ax.set_title("Attrition Rate by Salary Band", fontsize=14, fontweight="bold")
    ax.set_xlabel("Salary Band (MonthlyIncome Quartiles)")
    ax.set_ylabel("Attrition Rate (%)")

    for bar, val, count in zip(
        bars, band_stats["attrition_rate"], band_stats["headcount"]
    ):
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
            f"{val:.1f}%\n(n={count})",
            ha="center", va="bottom", fontweight="bold", fontsize=10,
        )

    plt.tight_layout()
    save_path = EDA_CHARTS_DIR / "02_attrition_by_salary_band.png"
    plt.savefig(save_path)
    plt.close()
    print(f"[OK] Saved: {save_path.name}")


def chart_attrition_by_overtime(df: pd.DataFrame):
    """
    Chart 3: Attrition rate by OverTime — bar chart + chi-square test.
    The chi-square test of independence validates the correlation statistically,
    not just visually (SRS §7.1).
    """
    ot_stats = (
        df.groupby("over_time")
        .agg(
            headcount=("attrition_flag", "count"),
            attrition_count=("attrition_flag", "sum"),
        )
        .reset_index()
    )
    ot_stats["attrition_rate"] = (
        ot_stats["attrition_count"] / ot_stats["headcount"] * 100
    )
    ot_stats["label"] = ot_stats["over_time"].map({0: "No", 1: "Yes"})

    # Chi-square test of independence
    contingency = pd.crosstab(df["over_time"], df["attrition_flag"])
    chi2, p_value, dof, expected = stats.chi2_contingency(contingency)

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = [COLORS["success"], COLORS["danger"]]
    bars = ax.bar(
        ot_stats["label"],
        ot_stats["attrition_rate"],
        color=colors,
        edgecolor="white",
        linewidth=0.8,
        width=0.5,
    )

    ax.set_title("Attrition Rate by Overtime Status", fontsize=14, fontweight="bold")
    ax.set_xlabel("Works Overtime")
    ax.set_ylabel("Attrition Rate (%)")

    for bar, val, count in zip(
        bars, ot_stats["attrition_rate"], ot_stats["headcount"]
    ):
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
            f"{val:.1f}%\n(n={count})",
            ha="center", va="bottom", fontweight="bold", fontsize=11,
        )

    # Add chi-square annotation
    sig_text = "Significant" if p_value < 0.05 else "Not Significant"
    ax.text(
        0.95, 0.95,
        f"Chi-Square Test:\n"
        f"χ² = {chi2:.2f}\n"
        f"p-value = {p_value:.2e}\n"
        f"({sig_text} at α=0.05)",
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="top",
        horizontalalignment="right",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow", edgecolor="gray"),
    )

    plt.tight_layout()
    save_path = EDA_CHARTS_DIR / "03_attrition_by_overtime.png"
    plt.savefig(save_path)
    plt.close()

    # Print and save chi-square result
    print(f"[OK] Saved: {save_path.name}")
    print(f"     Chi-Square Test: χ²={chi2:.2f}, p-value={p_value:.2e} ({sig_text})")

    # Save chi-square result to a text file for reference
    chi2_path = OUTPUTS_DIR / "chi_square_overtime_attrition.txt"
    with open(chi2_path, "w", encoding="utf-8") as f:
        f.write("Chi-Square Test of Independence: OverTime vs Attrition\n")
        f.write("=" * 55 + "\n\n")
        f.write(f"Contingency Table:\n{contingency}\n\n")
        f.write(f"Chi-Square Statistic: {chi2:.4f}\n")
        f.write(f"P-value: {p_value:.6e}\n")
        f.write(f"Degrees of Freedom: {dof}\n")
        f.write(f"Expected Frequencies:\n{expected}\n\n")
        f.write(f"Conclusion: {sig_text} at alpha=0.05\n")
        if p_value < 0.05:
            f.write(
                "There is a statistically significant association between "
                "overtime and attrition.\n"
            )
    print(f"[OK] Chi-square results saved: {chi2_path.name}")

    return chi2, p_value


def chart_attrition_by_satisfaction(df: pd.DataFrame):
    """
    Chart 4: Attrition rate by job satisfaction & work-life balance — heatmap.
    """
    pivot = df.pivot_table(
        values="attrition_flag",
        index="job_satisfaction",
        columns="work_life_balance",
        aggfunc="mean",
    ) * 100  # Convert to percentage

    fig, ax = plt.subplots(figsize=(9, 7))
    hm = sns.heatmap(
        pivot,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        linewidths=1,
        linecolor="white",
        cbar_kws={"label": "Attrition Rate (%)"},
        ax=ax,
    )
    ax.set_title(
        "Attrition Rate (%) by Job Satisfaction & Work-Life Balance",
        fontsize=14, fontweight="bold",
    )
    ax.set_xlabel("Work-Life Balance (1=Low, 4=Best)")
    ax.set_ylabel("Job Satisfaction (1=Low, 4=Best)")

    plt.tight_layout()
    save_path = EDA_CHARTS_DIR / "04_attrition_satisfaction_heatmap.png"
    plt.savefig(save_path)
    plt.close()
    print(f"[OK] Saved: {save_path.name}")


def chart_correlation_heatmap(df: pd.DataFrame):
    """
    Chart 5: Correlation heatmap of numeric features against attrition_flag.
    """
    # Select numeric columns only
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    # Remove identifiers
    exclude = ["employee_number"]
    numeric_cols = [c for c in numeric_cols if c not in exclude]

    corr_matrix = df[numeric_cols].corr()

    # Focus on correlation with attrition_flag, sorted
    attrition_corr = corr_matrix["attrition_flag"].drop("attrition_flag").sort_values()

    fig, axes = plt.subplots(1, 2, figsize=(18, 10))

    # Left: correlation bar chart with attrition_flag
    colors = [COLORS["danger"] if v > 0 else COLORS["primary"] for v in attrition_corr.values]
    axes[0].barh(attrition_corr.index, attrition_corr.values, color=colors, edgecolor="white")
    axes[0].set_title("Feature Correlation with Attrition", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Pearson Correlation Coefficient")
    axes[0].axvline(x=0, color="black", linewidth=0.5)

    # Right: full correlation heatmap (top features)
    # Show top 15 most correlated features (abs value) for readability
    top_features = (
        corr_matrix["attrition_flag"]
        .drop("attrition_flag")
        .abs()
        .nlargest(15)
        .index.tolist()
    )
    top_features.append("attrition_flag")
    top_corr = corr_matrix.loc[top_features, top_features]

    sns.heatmap(
        top_corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        linewidths=0.5,
        ax=axes[1],
        square=True,
        cbar_kws={"shrink": 0.8},
    )
    axes[1].set_title("Correlation Heatmap (Top 15 Features)", fontsize=13, fontweight="bold")

    plt.suptitle("Numeric Feature Correlation Analysis", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_path = EDA_CHARTS_DIR / "05_correlation_heatmap.png"
    plt.savefig(save_path)
    plt.close()
    print(f"[OK] Saved: {save_path.name}")


def chart_monthly_trend():
    """
    Chart 6: Monthly attrition trend line chart from monthly_snapshot.
    """
    engine = get_sqlalchemy_engine()
    query = """
        SELECT
            snapshot_month,
            COUNT(*) AS headcount,
            SUM(is_exit_month) AS exits
        FROM monthly_snapshot
        GROUP BY snapshot_month
        ORDER BY snapshot_month
    """
    trend_df = pd.read_sql(query, engine)
    trend_df["snapshot_month"] = pd.to_datetime(trend_df["snapshot_month"])
    trend_df["attrition_rate"] = trend_df["exits"] / trend_df["headcount"] * 100

    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

    # Top: Headcount and Exits
    axes[0].fill_between(
        trend_df["snapshot_month"], trend_df["headcount"],
        alpha=0.3, color=COLORS["primary"], label="Active Headcount",
    )
    axes[0].plot(
        trend_df["snapshot_month"], trend_df["headcount"],
        color=COLORS["primary"], linewidth=2,
    )
    ax2 = axes[0].twinx()
    ax2.bar(
        trend_df["snapshot_month"], trend_df["exits"],
        width=25, alpha=0.7, color=COLORS["danger"], label="Monthly Exits",
    )
    axes[0].set_title("Monthly Headcount & Exits Over Time", fontsize=14, fontweight="bold")
    axes[0].set_ylabel("Active Headcount", color=COLORS["primary"])
    ax2.set_ylabel("Monthly Exits", color=COLORS["danger"])
    axes[0].legend(loc="upper left")
    ax2.legend(loc="upper right")

    # Bottom: Attrition Rate trend
    axes[1].plot(
        trend_df["snapshot_month"], trend_df["attrition_rate"],
        color=COLORS["accent"], linewidth=2, marker="", alpha=0.8,
    )
    # Add a rolling average for smoothing
    if len(trend_df) > 6:
        trend_df["rolling_rate"] = trend_df["attrition_rate"].rolling(6, center=True).mean()
        axes[1].plot(
            trend_df["snapshot_month"], trend_df["rolling_rate"],
            color=COLORS["danger"], linewidth=2.5, linestyle="--",
            label="6-Month Rolling Avg",
        )
        axes[1].legend()

    axes[1].set_title("Monthly Attrition Rate Trend", fontsize=14, fontweight="bold")
    axes[1].set_xlabel("Month")
    axes[1].set_ylabel("Attrition Rate (%)")

    # Add note about synthetic data
    fig.text(
        0.5, -0.02,
        "Note: Time dimension is synthetically derived from YearsAtCompany (see README for methodology)",
        ha="center", fontsize=9, fontstyle="italic", color="gray",
    )

    plt.suptitle("Month-by-Month Attrition Trend Analysis", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_path = EDA_CHARTS_DIR / "06_monthly_attrition_trend.png"
    plt.savefig(save_path)
    plt.close()
    print(f"[OK] Saved: {save_path.name}")

    return trend_df


def run():
    """Execute the full EDA pipeline."""
    print("=" * 60)
    print("  PHASE 4: EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    # Load full dataset from MySQL
    df = load_full_dataset()

    # Generate all charts
    chart_attrition_by_department(df)
    chart_attrition_by_salary_band(df)
    chi2, p_value = chart_attrition_by_overtime(df)
    chart_attrition_by_satisfaction(df)
    chart_correlation_heatmap(df)
    trend_df = chart_monthly_trend()

    print(f"\n[DONE] EDA complete — all charts saved to {EDA_CHARTS_DIR}\n")
    return df


if __name__ == "__main__":
    run()
