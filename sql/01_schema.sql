-- ============================================================================
-- 01_schema.sql — MySQL schema for the HR Attrition Analysis system
--
-- Creates the hr_attrition database with a 6-table normalized core schema
-- (SRS §6.3) plus the monthly_snapshot synthetic time dimension table
-- (SRS §6.5) and the risk_scores ML output table (SRS §7.3).
--
-- Total: 8 tables (6 core + 1 synthetic time + 1 ML output)
-- ============================================================================

CREATE DATABASE IF NOT EXISTS hr_attrition;
USE hr_attrition;

-- ---------------------------------------------------------------------------
-- Core Schema — 6 normalized tables
-- ---------------------------------------------------------------------------

-- 1. Departments lookup table
CREATE TABLE IF NOT EXISTS departments (
    department_id     INT AUTO_INCREMENT PRIMARY KEY,
    department_name   VARCHAR(50) NOT NULL UNIQUE
) ENGINE=InnoDB;

-- 2. Job roles lookup table (includes job_level from source data)
CREATE TABLE IF NOT EXISTS job_roles (
    job_role_id       INT AUTO_INCREMENT PRIMARY KEY,
    job_role_name     VARCHAR(50) NOT NULL UNIQUE,
    job_level         INT NOT NULL   -- 1 to 5, from source data
) ENGINE=InnoDB;

-- 3. Employees — central fact table with FK to departments and job_roles
CREATE TABLE IF NOT EXISTS employees (
    employee_number    INT PRIMARY KEY,              -- from source EmployeeNumber, natural key
    age                INT NOT NULL,
    gender             VARCHAR(10) NOT NULL,
    marital_status     VARCHAR(20) NOT NULL,
    education          INT NOT NULL,                 -- 1-5 ordinal from source
    education_field    VARCHAR(30) NOT NULL,
    distance_from_home INT NOT NULL,
    business_travel    VARCHAR(30) NOT NULL,
    over_time          TINYINT(1) NOT NULL,          -- 1 = Yes, 0 = No
    attrition          VARCHAR(3) NOT NULL,           -- 'Yes' / 'No', kept for readability
    attrition_flag     TINYINT(1) NOT NULL,           -- 1 = Yes, 0 = No, for modeling
    department_id      INT NOT NULL,
    job_role_id        INT NOT NULL,
    FOREIGN KEY (department_id) REFERENCES departments(department_id),
    FOREIGN KEY (job_role_id) REFERENCES job_roles(job_role_id)
) ENGINE=InnoDB;

-- 4. Compensation — one-to-one with employees
CREATE TABLE IF NOT EXISTS compensation (
    employee_number       INT PRIMARY KEY,
    monthly_income        INT NOT NULL,
    daily_rate            INT NOT NULL,
    hourly_rate           INT NOT NULL,
    monthly_rate          INT NOT NULL,
    percent_salary_hike   INT NOT NULL,
    stock_option_level    INT NOT NULL,              -- 0-3 from source
    salary_band           VARCHAR(15) NOT NULL,      -- 'Low'/'Medium'/'High'/'Very High', derived
    estimated_replacement_cost INT DEFAULT NULL,     -- populated by replacement_cost.py (SRS §7.4)
    FOREIGN KEY (employee_number) REFERENCES employees(employee_number)
) ENGINE=InnoDB;

-- 5. Satisfaction scores — one-to-one with employees
CREATE TABLE IF NOT EXISTS satisfaction_scores (
    employee_number            INT PRIMARY KEY,
    environment_satisfaction   INT NOT NULL,         -- 1-4
    job_satisfaction           INT NOT NULL,          -- 1-4
    relationship_satisfaction  INT NOT NULL,          -- 1-4
    work_life_balance          INT NOT NULL,          -- 1-4
    job_involvement            INT NOT NULL,          -- 1-4
    performance_rating         INT NOT NULL,          -- 1-4
    FOREIGN KEY (employee_number) REFERENCES employees(employee_number)
) ENGINE=InnoDB;

-- 6. Tenure history — one-to-one with employees
CREATE TABLE IF NOT EXISTS tenure_history (
    employee_number            INT PRIMARY KEY,
    total_working_years        INT NOT NULL,
    years_at_company           INT NOT NULL,
    years_in_current_role      INT NOT NULL,
    years_since_last_promotion INT NOT NULL,
    years_with_curr_manager    INT NOT NULL,
    num_companies_worked       INT NOT NULL,
    training_times_last_year   INT NOT NULL,
    FOREIGN KEY (employee_number) REFERENCES employees(employee_number)
) ENGINE=InnoDB;

-- ---------------------------------------------------------------------------
-- Synthetic Time Dimension — SRS §6.5
-- ---------------------------------------------------------------------------

-- 7. Monthly snapshot — one row per employee per month they were active
CREATE TABLE IF NOT EXISTS monthly_snapshot (
    snapshot_id      INT AUTO_INCREMENT PRIMARY KEY,
    employee_number  INT NOT NULL,
    snapshot_month   DATE NOT NULL,                  -- always the 1st of the month, e.g. '2022-03-01'
    is_active        TINYINT(1) NOT NULL,            -- 1 = employed this month
    is_exit_month    TINYINT(1) NOT NULL DEFAULT 0,  -- 1 if this is the month they left
    FOREIGN KEY (employee_number) REFERENCES employees(employee_number),
    INDEX idx_snapshot_month (snapshot_month),
    INDEX idx_snapshot_employee (employee_number)
) ENGINE=InnoDB;

-- ---------------------------------------------------------------------------
-- ML Output — SRS §7.3
-- ---------------------------------------------------------------------------

-- 8. Risk scores — populated by risk_scoring.py
CREATE TABLE IF NOT EXISTS risk_scores (
    employee_number         INT PRIMARY KEY,
    risk_score              INT NOT NULL,            -- 0-100, actual
    risk_score_no_overtime  INT NOT NULL,            -- 0-100, counterfactual
    is_high_risk            TINYINT(1) NOT NULL,     -- top 20% flag
    FOREIGN KEY (employee_number) REFERENCES employees(employee_number)
) ENGINE=InnoDB;
