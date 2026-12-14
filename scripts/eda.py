
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/loan_data.csv")

# 1. Basic information
print("\n===== DATASET INFORMATION =====")
print(df.info())

# 2. Statistical summary
print("\n===== STATISTICAL SUMMARY =====")
print(df.describe())

# 3. Treatment distribution
print("\n===== TREATMENT DISTRIBUTION =====")
print(df["treatment"].value_counts())

# 4. Outcome distribution
print("\n===== OUTCOME DISTRIBUTION =====")
print(df["outcome"].value_counts())

# 5. Average loan amount
print("\n===== AVERAGE LOAN AMOUNT =====")
print(df["loan_amount"].mean())

# 6. Treatment vs Outcome
print("\n===== TREATMENT AND OUTCOME =====")
print(pd.crosstab(df["treatment"], df["outcome"]))

# 7. Treatment visualization
sns.countplot(data=df, x="treatment")
plt.title("Treatment Distribution")
plt.savefig("reports/treatment_distribution.png")
plt.show()

# 8. Outcome visualization
sns.countplot(data=df, x="outcome")
plt.title("Outcome Distribution")
plt.savefig("reports/outcome_distribution.png")
plt.show()

print("\nEDA completed successfully!")

# 9. Save analysis summary

summary = {
    "total_customers": len(df),
    "average_loan_amount": df["loan_amount"].mean(),
    "treatment_customers": (df["treatment"] == 1).sum(),
    "control_customers": (df["treatment"] == 0).sum(),
    "successful_outcomes": (df["outcome"] == 1).sum(),
    "unsuccessful_outcomes": (df["outcome"] == 0).sum()
}

summary_df = pd.DataFrame([summary])

summary_df.to_csv(
    "reports/eda_summary.csv",
    index=False
)

print("\nEDA summary saved successfully!")
