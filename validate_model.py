import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

Path("models").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv("data/processed/medibuddy_merged.csv")

X = df.drop(columns=["Policy no.", "charges_usd"])
y = df["charges_usd"]

# Hold out test data until final evaluation
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Load previously trained models
baseline = joblib.load("models/best_model_initial.pkl")
tuned = joblib.load("models/best_model_tuned.pkl")

models = {
    "Baseline Gradient Boosting": baseline,
    "Tuned Gradient Boosting": tuned
}

# Identical folds for fair comparison
cv = KFold(n_splits=5, shuffle=True, random_state=42)

scoring = {
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "r2": "r2"
}

print("\n========== CROSS-VALIDATION COMPARISON ==========")

results = []

for name, model in models.items():
    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1
    )

    cv_rmse = -scores["test_rmse"].mean()
    cv_mae = -scores["test_mae"].mean()
    cv_r2 = scores["test_r2"].mean()

    results.append({
        "Model": name,
        "CV_RMSE": cv_rmse,
        "CV_MAE": cv_mae,
        "CV_R2": cv_r2
    })

    print(f"\n{name}")
    print(f"CV RMSE: {cv_rmse:.2f}")
    print(f"CV MAE:  {cv_mae:.2f}")
    print(f"CV R2:   {cv_r2:.4f}")

results_df = pd.DataFrame(results)
results_df = results_df.sort_values("CV_RMSE")

# Select using cross-validation only
best_name = results_df.iloc[0]["Model"]
best_model = models[best_name]

print("\nSelected model:", best_name)

# One final evaluation on the untouched test set
predictions = best_model.predict(X_test)

test_mae = mean_absolute_error(y_test, predictions)
test_rmse = np.sqrt(mean_squared_error(y_test, predictions))
test_r2 = r2_score(y_test, predictions)

print("\n========== FINAL TEST RESULTS ==========")
print(f"MAE:  {test_mae:.2f}")
print(f"RMSE: {test_rmse:.2f}")
print(f"R2:   {test_r2:.4f}")

# Save selected model
joblib.dump(best_model, "models/final_model.pkl")

# Save validation reports
results_df.to_csv(
    "reports/cross_validation_comparison.csv",
    index=False
)

pd.DataFrame([{
    "Selected_Model": best_name,
    "Test_MAE": test_mae,
    "Test_RMSE": test_rmse,
    "Test_R2": test_r2
}]).to_csv(
    "reports/final_model_metrics.csv",
    index=False
)

print("\n========== FINAL VALIDATION COMPLETED ==========")
print("Final model: models/final_model.pkl")
print("CV report: reports/cross_validation_comparison.csv")
print("Metrics: reports/final_model_metrics.csv")
