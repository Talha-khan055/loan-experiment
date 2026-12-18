
import pandas as pd
import numpy as np
import json
from pathlib import Path
from scipy.stats import chi2_contingency


# Project folders
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "loan_data.csv"
REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_FILE)

# Validate required columns
required_columns = ["customer_id", "loan_amount", "treatment", "outcome"]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing required column: {column}")

if df[required_columns].isnull().any().any():
    raise ValueError("Dataset contains missing values.")

if not set(df["treatment"].unique()).issubset({0, 1}):
    raise ValueError("Treatment must contain only 0 and 1.")

if not set(df["outcome"].unique()).issubset({0, 1}):
    raise ValueError("Outcome must contain only 0 and 1.")

if (df["loan_amount"] < 0).any():
    raise ValueError("Loan amounts cannot be negative.")

# outcome 0 = missed instalment
# outcome 1 = successful instalment
# treatment 1 = treatment group
# treatment 0 = control group


def wilson_interval(successes, total):
    """Calculate a 95% Wilson confidence interval."""
    z = 1.96
    p = successes / total
    denominator = 1 + z**2 / total

    center = (p + z**2 / (2 * total)) / denominator
    margin = (
        z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2))
        / denominator
    )

    return center - margin, center + margin


def analyse(data, event_value=0):
    """Compare the selected outcome between treatment and control."""

    treatment = data[data["treatment"] == 1]
    control = data[data["treatment"] == 0]

    if len(treatment) == 0 or len(control) == 0:
        raise ValueError("Both groups must contain records.")

    treatment_events = int((treatment["outcome"] == event_value).sum())
    control_events = int((control["outcome"] == event_value).sum())

    treatment_rate = treatment_events / len(treatment)
    control_rate = control_events / len(control)

    # Effect size: treatment rate minus control rate
    effect = treatment_rate - control_rate

    # Wilson confidence intervals
    t_low, t_high = wilson_interval(treatment_events, len(treatment))
    c_low, c_high = wilson_interval(control_events, len(control))

    # Newcombe-Wilson 95% confidence interval
    ci_low = effect - np.sqrt(
        (treatment_rate - t_low)**2 +
        (c_high - control_rate)**2
    )

    ci_high = effect + np.sqrt(
        (t_high - treatment_rate)**2 +
        (control_rate - c_low)**2
    )

    # Chi-square statistical test
    table = [
        [treatment_events, len(treatment) - treatment_events],
        [control_events, len(control) - control_events]
    ]

    chi2, p_value, _, _ = chi2_contingency(
        table, correction=False
    )

    return {
        "records": len(data),
        "treatment_group": {
            "customers": len(treatment),
            "event_count": treatment_events,
            "event_rate": treatment_rate
        },
        "control_group": {
            "customers": len(control),
            "event_count": control_events,
            "event_rate": control_rate
        },
        "effect_size": effect,
        "effect_percentage_points": effect * 100,
        "confidence_interval_95": {
            "lower": ci_low,
            "upper": ci_high
        },
        "p_value": float(p_value)
    }


# MAIN ANALYSIS: Missed instalment rate
main_results = analyse(df, event_value=0)


# SENSITIVITY CHECK 1: Exclude loan amount outliers
q1 = df["loan_amount"].quantile(0.25)
q3 = df["loan_amount"].quantile(0.75)
iqr = q3 - q1

lower_limit = q1 - 1.5 * iqr
upper_limit = q3 + 1.5 * iqr

filtered_df = df[
    (df["loan_amount"] >= lower_limit) &
    (df["loan_amount"] <= upper_limit)
].copy()

outlier_results = analyse(filtered_df, event_value=0)


# SENSITIVITY CHECK 2: Use successful instalment rate
success_results = analyse(df, event_value=1)


# Record sensitivity findings
sensitivity = {
    "outlier_check": {
        "method": "Exclude loan amount outliers using the 1.5 x IQR rule",
        "records_removed": len(df) - len(filtered_df),
        "records_remaining": len(filtered_df),
        "effect_percentage_points": outlier_results["effect_percentage_points"],
        "p_value": outlier_results["p_value"],
        "change_in_effect_percentage_points": (
            outlier_results["effect_percentage_points"]
            - main_results["effect_percentage_points"]
        )
    },
    "alternative_metric_check": {
        "method": "Compare successful instalment rate (outcome = 1)",
        "effect_percentage_points": success_results["effect_percentage_points"],
        "p_value": success_results["p_value"],
        "change_in_effect_percentage_points": (
            success_results["effect_percentage_points"]
            - main_results["effect_percentage_points"]
        )
    }
}


# Save results for the dashboard
final_results = {
    "metric": "Missed instalment rate (outcome = 0)",
    "effect_definition": "Treatment rate minus control rate",
    "statistical_test": "Chi-square test of independence",
    "confidence_interval_method": "Newcombe-Wilson 95% confidence interval",
    "main_analysis": main_results,
    "sensitivity_check": sensitivity
}

output_file = REPORT_DIR / "ab_test_results.json"

with open(output_file, "w") as file:
    json.dump(final_results, file, indent=4)


# Print main results
print("\n===== A/B TEST RESULTS =====")
print(
    f"Treatment missed rate: "
    f"{main_results['treatment_group']['event_rate']:.2%}"
)
print(
    f"Control missed rate: "
    f"{main_results['control_group']['event_rate']:.2%}"
)
print(
    f"Effect size: "
    f"{main_results['effect_percentage_points']:.2f} percentage points"
)
print(
    "95% CI: "
    f"{main_results['confidence_interval_95']['lower'] * 100:.2f} to "
    f"{main_results['confidence_interval_95']['upper'] * 100:.2f} percentage points"
)

p = main_results["p_value"]
print(f"P-value: {p:.6f}" if p >= 0.0001 else "P-value: less than 0.0001")


# Print sensitivity results
print("\n===== SENSITIVITY CHECKS =====")

print("\n1. Outlier check")
print(f"Records removed: {sensitivity['outlier_check']['records_removed']}")
print(
    f"Effect size: "
    f"{sensitivity['outlier_check']['effect_percentage_points']:.2f} percentage points"
)

print("\n2. Alternative metric: Successful instalment rate")
print(
    f"Effect size: "
    f"{sensitivity['alternative_metric_check']['effect_percentage_points']:.2f} percentage points"
)
print(
    f"Change in effect: "
    f"{sensitivity['alternative_metric_check']['change_in_effect_percentage_points']:.2f} percentage points"
)

print(f"\nResults saved to: {output_file}")
