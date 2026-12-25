import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split

Path("reports").mkdir(exist_ok=True)

# Load dataset and final model
df = pd.read_csv("data/processed/medibuddy_merged.csv")
model = joblib.load("models/final_model.pkl")

X = df.drop(columns=["Policy no.", "charges_usd"])
y = df["charges_usd"]

# Recreate the original test split
_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Generate test-set predictions
predictions = model.predict(X_test)

report = X_test.copy()
report.insert(0, "Policy no.", df.loc[X_test.index, "Policy no."])
report["Actual_Charges"] = y_test
report["Predicted_Charges"] = predictions
report["Prediction_Error"] = (
    report["Actual_Charges"] - report["Predicted_Charges"]
)
report["Absolute_Error"] = report["Prediction_Error"].abs()

report = report.sort_values("Policy no.")

report.to_csv(
    "reports/test_predictions.csv",
    index=False
)

print("\n========== PREDICTION REPORT ==========")
print("Total test predictions:", len(report))
print("\nSample predictions:")
print(report.head(10).to_string(index=False))

print("\nMean absolute error:", round(report["Absolute_Error"].mean(), 2))
print("\nReport saved: reports/test_predictions.csv")
