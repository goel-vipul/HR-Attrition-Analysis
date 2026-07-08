"""
config.py — Central configuration module for the HR Attrition Analysis project.

Loads environment variables from a .env file and provides:
    - MySQL connection helpers (SQLAlchemy engine and mysql-connector connection)
    - Project directory paths
    - Constants (anchor date, random seed, replacement cost multipliers)

No credentials are hardcoded. All sensitive values come from the .env file.
"""

import os
from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import create_engine
import mysql.connector

# ---------------------------------------------------------------------------
# 1. Load environment variables from .env
# ---------------------------------------------------------------------------
# Resolve project root (parent of src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# ---------------------------------------------------------------------------
# 2. MySQL credentials from environment
# ---------------------------------------------------------------------------
MYSQL_HOST = os.getenv("MYSQL_HOST", "localhost")
MYSQL_PORT = int(os.getenv("MYSQL_PORT", "3306"))
MYSQL_USER = os.getenv("MYSQL_USER")
MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD")
MYSQL_DATABASE = os.getenv("MYSQL_DATABASE", "hr_attrition")

if not MYSQL_USER or not MYSQL_PASSWORD:
    raise EnvironmentError(
        "MYSQL_USER and MYSQL_PASSWORD must be set in the .env file.\n"
        "Copy .env.example to .env and fill in your MySQL credentials."
    )

# ---------------------------------------------------------------------------
# 3. Project directory paths
# ---------------------------------------------------------------------------
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
SQL_DIR = PROJECT_ROOT / "sql"
SRC_DIR = PROJECT_ROOT / "src"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
EDA_CHARTS_DIR = OUTPUTS_DIR / "eda_charts"
POWERBI_DIR = PROJECT_ROOT / "powerbi"

# Ensure output directories exist
DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
EDA_CHARTS_DIR.mkdir(parents=True, exist_ok=True)
POWERBI_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 4. Constants (from SRS §3 — Assumptions & Decisions Log)
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
ANCHOR_DATE = "2024-01-01"  # Data-as-of date for synthetic time dimension

# Replacement cost multipliers keyed by JobLevel (SRS §7.4)
REPLACEMENT_COST_MULTIPLIERS = {
    1: 0.50,
    2: 0.75,
    3: 1.00,
    4: 1.50,
    5: 2.00,
}

# Expected dataset shape after download
EXPECTED_ROWS = 1470
EXPECTED_COLS = 35

# Expected column names in the raw Kaggle CSV (SRS §5.1)
EXPECTED_COLUMNS = [
    "Age", "Attrition", "BusinessTravel", "DailyRate", "Department",
    "DistanceFromHome", "Education", "EducationField", "EmployeeCount",
    "EmployeeNumber", "EnvironmentSatisfaction", "Gender", "HourlyRate",
    "JobInvolvement", "JobLevel", "JobRole", "JobSatisfaction",
    "MaritalStatus", "MonthlyIncome", "MonthlyRate", "NumCompaniesWorked",
    "Over18", "OverTime", "PercentSalaryHike", "PerformanceRating",
    "RelationshipSatisfaction", "StandardHours", "StockOptionLevel",
    "TotalWorkingYears", "TrainingTimesLastYear", "WorkLifeBalance",
    "YearsAtCompany", "YearsInCurrentRole", "YearsSinceLastPromotion",
    "YearsWithCurrManager",
]

# Columns to drop during cleaning (constant, zero analytical value — SRS §5.2)
COLUMNS_TO_DROP = ["EmployeeCount", "Over18", "StandardHours"]

# Salary band labels (quartile-based — SRS §3)
SALARY_BAND_LABELS = ["Low", "Medium", "High", "Very High"]

# Tenure bucket bins and labels (SRS §7.2)
TENURE_BINS = [0, 2, 5, 10, float("inf")]
TENURE_LABELS = ["0-2", "3-5", "6-10", "10+"]

# Random Forest hyperparameters (SRS §7.3)
RF_N_ESTIMATORS = 200
RF_MAX_DEPTH = 10
RF_CLASS_WEIGHT = "balanced"

# High-risk threshold: top 20% by risk score (SRS §3)
HIGH_RISK_PERCENTILE = 80  # np.percentile cutoff


# ---------------------------------------------------------------------------
# 5. Database connection helpers
# ---------------------------------------------------------------------------
def get_sqlalchemy_engine(database: str = None):
    """
    Return a SQLAlchemy engine connected to the specified MySQL database.
    If database is None, connects without selecting a database
    (useful for CREATE DATABASE statements).
    """
    db = database or MYSQL_DATABASE
    url = (
        f"mysql+mysqlconnector://{MYSQL_USER}:{MYSQL_PASSWORD}"
        f"@{MYSQL_HOST}:{MYSQL_PORT}/{db}"
    )
    return create_engine(url, echo=False)


def get_sqlalchemy_engine_no_db():
    """
    Return a SQLAlchemy engine connected to MySQL server
    without selecting any database (for CREATE DATABASE).
    """
    url = (
        f"mysql+mysqlconnector://{MYSQL_USER}:{MYSQL_PASSWORD}"
        f"@{MYSQL_HOST}:{MYSQL_PORT}/"
    )
    return create_engine(url, echo=False)


def get_mysql_connection(database: str = None):
    """
    Return a raw mysql-connector-python connection.
    Useful for executing DDL scripts or transactions
    that are awkward with SQLAlchemy ORM.
    """
    return mysql.connector.connect(
        host=MYSQL_HOST,
        port=MYSQL_PORT,
        user=MYSQL_USER,
        password=MYSQL_PASSWORD,
        database=database or MYSQL_DATABASE,
    )


def get_mysql_connection_no_db():
    """
    Return a raw mysql-connector-python connection
    without selecting a database.
    """
    return mysql.connector.connect(
        host=MYSQL_HOST,
        port=MYSQL_PORT,
        user=MYSQL_USER,
        password=MYSQL_PASSWORD,
    )
