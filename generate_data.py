
import pandas as pd
import numpy as np

np.random.seed(42)

# Generate 500 customer records
n = 500

data = {
    "customer_id": range(1001, 1001 + n),
    "loan_amount": np.random.randint(1000, 10001, n),
    "treatment": np.random.randint(0, 2, n)
}

df = pd.DataFrame(data)

# Generate outcomes
probability = np.where(
    df["treatment"] == 1,
    0.75,
    0.35
)

df["outcome"] = np.random.binomial(1, probability)

# Save CSV file
df.to_csv("data/loan_data.csv", index=False)

print("Dataset created successfully!")
print("Total records:", len(df))
print("\nFirst 10 records:")
print(df.head(10))
print("\nDataset information:")
print(df.info())
