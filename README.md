# HR Attrition & Retention Cost Analysis

This repository contains an end-to-end data pipeline and predictive analytics solution for tracking employee attrition and quantifying its financial impact. The project cleans and imports the IBM HR Attrition dataset into a normalized MySQL relational database, trains a machine learning classifier to score attrition risk, precomputes counterfactual policy scenarios, and generates business reports.

## Project Architecture & Pipeline

The system is designed with a decoupled architecture where each phase runs independently and idempotently:

```
hr-attrition-analysis/
├── data/
│   └── raw/
│       └── hr_attrition_raw.csv           # Immutable raw CSV reference
├── sql/
│   ├── 01_schema.sql                      # Database DDL script
│   └── 02_load_data.py                    # End-to-end orchestrator
├── src/
│   ├── config.py                          # Global configuration and DB engines
│   ├── data_acquisition.py                # Dataset download (Kaggle API)
│   ├── data_cleaning.py                   # Data cleaning and column mapping
│   ├── etl_load.py                        # MySQL transactional ETL loading
│   ├── synthetic_time_dimension.py        # Date-mapping from YearsAtCompany
│   ├── eda.py                             # Exploratory visuals and statistics
│   ├── feature_engineering.py             # Binning and one-hot encoding
│   ├── train_model.py                     # Random Forest training and metrics
│   ├── risk_scoring.py                    # Actual/counterfactual scoring
│   ├── replacement_cost.py                # Replacement cost exposure models
│   └── generate_excel_report.py           # openpyxl multi-sheet formatting
├── outputs/
│   ├── eda_charts/                        # Visualized plots (PNG)
│   ├── model_evaluation.txt               # Evaluation reports & importances
│   ├── feature_importances.csv            # Tabular feature weights
│   ├── chi_square_overtime_attrition.txt  # Statistical independence output
│   ├── financial_exposure_summary.txt     # Business cost aggregate numbers
│   └── HR_Attrition_Report.xlsx           # Interactive executive workbook
├── powerbi/
│   ├── PowerBI_Setup_Guide.md             # Interactive dashboard guidelines
│   └── dax_measures.md                    # Reference file for DAX measures
```

---

## Technical Stack

- **Core Runtime:** Python 3.10+
- **Data Engineering:** Pandas, NumPy, SQLAlchemy, mysql-connector-python
- **Analytics & ML:** Scikit-Learn (Random Forest), SciPy (Chi-Square)
- **Data Visualization:** Matplotlib, Seaborn
- **Corporate Reporting:** Microsoft Excel (automated using openpyxl), Power BI Desktop

---

## Configuration & Setup

### 1. Installation
Clone the repository and install the required dependencies:
```bash
pip install -r requirements.txt
```

### 2. Environment Variables
Create a `.env` file in the root directory to store your database credentials (do not commit this file to git):
```ini
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_USER=your_username
MYSQL_PASSWORD=your_password
MYSQL_DATABASE=hr_attrition
```

### 3. Dataset Download (Kaggle API)
To pull the raw IBM dataset, make sure your `kaggle.json` token is placed in your home directory (`~/.kaggle/kaggle.json` or `C:\Users\<Username>\.kaggle\kaggle.json`).

---

## Running the Pipeline

You can run the entire pipeline end-to-end with the orchestrator script:
```bash
python sql/02_load_data.py
```

If you have already downloaded the dataset or want to bypass Kaggle:
```bash
python sql/02_load_data.py --skip-download
```

You can also run individual steps in the `src/` directory to debug or check intermediate outputs:
```bash
python src/data_acquisition.py
python src/data_cleaning.py
python src/etl_load.py
python src/synthetic_time_dimension.py
python src/eda.py
python src/train_model.py
python src/risk_scoring.py
python src/replacement_cost.py
python src/generate_excel_report.py
```

---

## Database Schema Design

The database uses a normalized 6-table core structure to organize employee details efficiently and avoid data redundancy:

- **`departments`**: Master lookup table for company departments.
- **`job_roles`**: Master lookup table for job roles and corresponding `JobLevel` categories.
- **`employees`**: Centered table containing demographics and key variables.
- **`compensation`**: Stores financial details, quartile-derived salary bands, and computed replacement costs.
- **`satisfaction_scores`**: Houses categorical ratings for environment, work-life balance, and job satisfaction.
- **`tenure_history`**: Tracks years at company, years in current role, promotion history, and relationship with managers.

### Analytical Extensions
- **`monthly_snapshot`**: Fact table supporting historical line-chart trends.
- **`risk_scores`**: Holds output risk percentages and counterfactual scores.

---

## Methodology & Design Decisions

### 1. Synthetic Time Dimension
Because the raw dataset is a static slice of employee history, it contains duration fields (like `YearsAtCompany`) but lacks calendar dates. To allow monthly trend analysis, we back-calculate join dates:
* **Formula:** `join_date = anchor_date (2024-01-01) - (YearsAtCompany * 365.25 days) + random_jitter(±14 days)`
* **Jitter:** Adds a uniform variation of up to 14 days to prevent join events from stacking on the first day of each month.
* This provides a reproducible, trace-verified timeline linked directly to real employee tenure.

### 2. Attrition Risk Classification
We use a Random Forest model configured with balanced class weights to address the imbalanced nature of the dataset (~16% attrition):
* **Model Output:** We calculate an integer risk score from `0` to `100` based on predicted class probability.
* **Counterfactual Prediction:** For every employee, a second score (`risk_score_no_overtime`) is generated with `OverTime` forced to `0`. Comparing actual vs. counterfactual risk scores highlights the specific influence of overtime on individual attrition probability.

### 3. Replacement Cost Estimation
To estimate the financial impact of employee departures, we use a tiered multiplier of annual salary linked to the complexity of replacing the role:
* **Job Level 1:** 0.5x annual salary (entry-level / junior)
* **Job Level 2:** 0.75x annual salary (professional)
* **Job Level 3:** 1.0x annual salary (mid-management)
* **Job Level 4:** 1.5x annual salary (senior / specialized)
* **Job Level 5:** 2.0x annual salary (executive / leadership)

Aggregate risk exposure is evaluated by summing these costs across the top 20% highest-risk employees.

---

## Dashboard & Report Assets

* **Automated Excel Workbook (`outputs/HR_Attrition_Report.xlsx`):** A polished spreadsheet containing high-level summaries, department lists, overtime statistics, historical trends, and a target cohort list of high-risk employees. Includes frozen headers, numeric formats, and embedded visualizations.
* **Power BI Dashboard:** Follow the instructions in `powerbi/PowerBI_Setup_Guide.md` to link Power BI directly to your local MySQL database. The dashboard includes a live What-If slider that dynamically simulates how reducing overtime impacts aggregate risk scores and replacement costs.
