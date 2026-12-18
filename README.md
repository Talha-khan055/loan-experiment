# Microfinance Loan Reminder Experiment – Data Validation

## Project Overview

This project analyzes a simulated A/B test for Roshan Microfinance.

The experiment aims to evaluate whether a new SMS reminder schedule reduces missed loan instalments.

This repository includes a Python data validation script that checks the quality of the simulated experiment dataset before analysis.

## Dataset

Dataset file: `data/loan_data.csv`

The dataset contains 500 simulated customer records.

Main columns:

| Column | Description |
|---|---|
| customer_id | Unique customer identifier |
| loan_amount | Customer loan amount |
| treatment | 0 = Control group, 1 = Treatment group |
| outcome | Experiment outcome (0 or 1) |

## Data Quality Checks

The validation script checks:

1. Required columns are present.
2. Missing values.
3. Duplicate customer IDs.
4. Negative or invalid loan amounts.
5. Invalid outcome values (only 0 and 1 are allowed).
6. Invalid treatment values (only 0 and 1 are allowed).
7. Treatment/control group balance.

The group balance check requires the smaller group to be at least 80% of the larger group.

## How to Run the Validation Script

From the project root directory, run:

```bash
python scripts/validate_data.py
```

The script prints a PASS/FAIL result for each check and saves the report to:

`reports/data_quality_report.csv`

If any validation check fails, the script exits with a non-zero exit code.

## Successful Validation Results

The original dataset passed all seven checks.

- Total checks: 7
- Passed: 7
- Failed: 0
- Control group: 259 customers
- Treatment group: 241 customers
- Balance ratio: 0.93

## Failure Test Demonstration

A deliberately broken sample dataset is provided at:

`data/broken_sample.csv`

It contains missing values, duplicate customer IDs, a negative loan amount, an invalid outcome, and an imbalanced treatment/control distribution.

Run the test:

```bash
python scripts/validate_data.py data/broken_sample.csv
```

Check the exit code in PowerShell:

```powershell
echo $LASTEXITCODE
```

Expected exit code:

```text
1
```

The broken sample produced:

- Total checks: 7
- Passed: 2
- Failed: 5
- Exit code: 1

This demonstrates that the validation script detects data quality problems and exits with a non-zero code when checks fail.

## Data Quality Report

The generated data quality report is available here:

[View Data Quality Report](reports/data_quality_report.csv)

## Technologies Used

- Python
- Pandas
- Git
- GitHub

## Project Structure

```text
loan-experiment/
│
├── data/
│   ├── loan_data.csv
│   └── broken_sample.csv
│
├── reports/
│   └── data_quality_report.csv
│
├── scripts/
│   └── validate_data.py
│
├── README.md
└── generate_data.py
```
## A/B Test Analysis

### Method
The A/B test compares missed instalment rates between the treatment group and control group. A missed instalment is defined as `outcome = 0`.

The analysis calculates:
- Treatment and control missed instalment rates.
- Effect size (treatment rate minus control rate).
- 95% confidence interval using the Newcombe-Wilson method.
- P-value using the chi-square test.

### Results
- Treatment missed rate: 24.90%
- Control missed rate: 64.09%
- Effect size: -39.20 percentage points.
- 95% confidence interval: -46.73 to -30.83 percentage points.
- P-value: less than 0.0001.

### Sensitivity Checks

Two sensitivity checks were performed:

1. **Outlier check:** Loan amount outliers were excluded using the 1.5 × IQR rule. No records were removed, so the effect size remained -39.20 percentage points and the p-value remained unchanged.

2. **Alternative metric:** Successful instalment rates (`outcome = 1`) were compared instead of missed instalment rates. The effect changed to +39.20 percentage points because successful and missed instalments are complementary outcomes.

### Output

The main analysis and sensitivity results are saved in `reports/ab_test_results.json` for the dashboard to load.

### How to Run

```bash
python scripts/ab_test.py
```
### How to Run
```bash
python scripts/ab_test.py
```