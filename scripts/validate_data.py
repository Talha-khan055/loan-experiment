
import pandas as pd
import sys
from pathlib import Path

# Find the main project folder
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset location
DATA_FILE = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE_DIR / "data" / "loan_data.csv"
# Required columns
REQUIRED_COLUMNS = [
    "customer_id",
    "loan_amount",
    "treatment",
    "outcome"
]

# Store validation results
results = []


def check_result(check_name, passed, message):
    """Save and print the result of a validation check."""

    status = "PASS" if passed else "FAIL"

    results.append({
        "check": check_name,
        "status": status,
        "details": message
    })

    print(f"[{status}] {check_name}: {message}")


def validate_data():

    print("\n===== DATA QUALITY VALIDATION =====\n")

    # Check whether the dataset exists
    if not DATA_FILE.exists():
        print(f"[FAIL] Dataset not found: {DATA_FILE}")
        return False

    df = pd.read_csv(DATA_FILE)

    # Check required columns
    missing_columns = [
        col for col in REQUIRED_COLUMNS if col not in df.columns
    ]

    if missing_columns:
        check_result(
            "Required columns",
            False,
            f"Missing columns: {missing_columns}"
        )
        return False

    check_result(
        "Required columns",
        True,
        "All required columns are present."
    )

    # 1. Check missing values
    missing_count = int(df[REQUIRED_COLUMNS].isnull().sum().sum())

    check_result(
        "Missing values",
        missing_count == 0,
        f"Found {missing_count} missing values."
    )

    # 2. Check duplicate customer IDs
    duplicate_count = int(df["customer_id"].duplicated().sum())

    check_result(
        "Duplicate customer IDs",
        duplicate_count == 0,
        f"Found {duplicate_count} duplicate customer IDs."
    )

    # 3. Check impossible loan amounts
    invalid_loan_count = int(
        (pd.to_numeric(df["loan_amount"], errors="coerce") < 0).sum()
        + pd.to_numeric(df["loan_amount"], errors="coerce").isnull().sum()
    )

    check_result(
        "Loan amount range",
        invalid_loan_count == 0,
        f"Found {invalid_loan_count} negative or invalid loan amounts."
    )

    # 4. Check outcome values
    valid_outcomes = pd.to_numeric(df["outcome"], errors="coerce")
    invalid_outcome_count = int(
        (~valid_outcomes.isin([0, 1])).sum()
    )

    check_result(
        "Outcome values",
        invalid_outcome_count == 0,
        f"Found {invalid_outcome_count} invalid outcome values."
    )

    # 5. Check treatment values
    valid_treatment = pd.to_numeric(df["treatment"], errors="coerce")
    invalid_treatment_count = int(
        (~valid_treatment.isin([0, 1])).sum()
    )

    check_result(
        "Treatment values",
        invalid_treatment_count == 0,
        f"Found {invalid_treatment_count} invalid treatment values."
    )

    # 6. Check treatment/control balance
    group_counts = valid_treatment.value_counts()
    control_count = int(group_counts.get(0, 0))
    treatment_count = int(group_counts.get(1, 0))

    total_groups = control_count + treatment_count

    if total_groups == 0:
        balance_passed = False
        balance_message = "No valid treatment/control groups found."
    else:
        balance_ratio = min(control_count, treatment_count) / max(
            control_count, treatment_count
        )

        # Groups must be within a 20% relative difference
        balance_passed = balance_ratio >= 0.80

        balance_message = (
            f"Control: {control_count}, Treatment: {treatment_count}. "
            f"Balance ratio: {balance_ratio:.2f}."
        )

    check_result(
        "Treatment/control balance",
        balance_passed,
        balance_message
    )

    # Print final summary
    passed_count = sum(
        result["status"] == "PASS" for result in results
    )
    failed_count = sum(
        result["status"] == "FAIL" for result in results
    )

    print("\n===== VALIDATION SUMMARY =====")
    print(f"Total checks: {len(results)}")
    print(f"Passed: {passed_count}")
    print(f"Failed: {failed_count}")

    # Save data quality report
    report_file = BASE_DIR / "reports" / "data_quality_report.csv"
    report_file.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(results).to_csv(report_file, index=False)

    print(f"\nReport saved to: {report_file}")

    return failed_count == 0


if __name__ == "__main__":
    try:
        success = validate_data()
        sys.exit(0 if success else 1)
    except Exception as error:
        print(f"\n[FAIL] Validation could not complete: {error}")
        sys.exit(1)
