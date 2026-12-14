
import joblib
import pandas as pd

# 1. Load the trained model
model = joblib.load("models/loan_model.pkl")

print("===== CUSTOMER OUTCOME PREDICTION =====")

# 2. Get customer information
loan_amount = float(input("Enter loan amount: "))

treatment = int(input("Enter treatment (1 = Yes, 0 = No): "))

# 3. Validate inputs
if loan_amount <= 0:
    raise ValueError("Loan amount must be greater than zero.")

if treatment not in [0, 1]:
    raise ValueError("Treatment must be 0 or 1.")

# 4. Prepare input data
new_customer = pd.DataFrame({
    "loan_amount": [loan_amount],
    "treatment": [treatment]
})

# 5. Make prediction
prediction = model.predict(new_customer)

# 6. Display result
print("\n===== PREDICTION RESULT =====")

if prediction[0] == 1:
    print("Predicted outcome: SUCCESSFUL")
else:
    print("Predicted outcome: UNSUCCESSFUL")

# 7. Display prediction probability
probability = model.predict_proba(new_customer)

print(
    "Estimated probability of success:",
    round(probability[0][1] * 100, 2),
    "%"
)
