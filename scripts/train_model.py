
import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# 1. Load dataset
df = pd.read_csv("data/loan_data.csv")

print("Dataset loaded successfully!")
print("Total records:", len(df))

# 2. Select input features and target
X = df[["loan_amount", "treatment"]]
y = df["outcome"]

# 3. Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# 4. Create Logistic Regression model
model = LogisticRegression()

# 5. Train the model
model.fit(X_train, y_train)

print("\nModel trained successfully!")

# 6. Make predictions
y_pred = model.predict(X_test)

# 7. Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\n===== MODEL PERFORMANCE =====")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\n===== CONFUSION MATRIX =====")
print(confusion_matrix(y_test, y_pred))

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(y_test, y_pred))

# 8. Save trained model
Path("models").mkdir(exist_ok=True)

joblib.dump(model, "models/loan_model.pkl")

print("\nModel saved successfully!")
print("Location: models/loan_model.pkl")
