import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance

Path("reports").mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv("data/processed/medibuddy_merged.csv")

X = df.drop(columns=["Policy no.", "charges_usd"])
y = df["charges_usd"]

# Recreate the original train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Load baseline Gradient Boosting model
model = joblib.load("models/best_model_initial.pkl")

print("\n========== PERMUTATION IMPORTANCE ==========")

importance = permutation_importance(
    model,
    X_test,
    y_test,
    scoring="neg_root_mean_squared_error",
    n_repeats=20,
    random_state=42,
    n_jobs=-1
)

importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance.importances_mean,
    "Std": importance.importances_std
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print(importance_df.to_string(index=False))

# Save results
importance_df.to_csv(
    "reports/feature_importance.csv",
    index=False
)

# Plot
sns.set_theme(style="whitegrid")

plt.figure(figsize=(9, 6))

sns.barplot(
    data=importance_df,
    x="Importance",
    y="Feature"
)

plt.title("Feature Importance - Gradient Boosting")
plt.xlabel("Increase in RMSE after shuffling")
plt.ylabel("Feature")

plt.tight_layout()
plt.savefig(
    "reports/feature_importance.png",
    dpi=300
)
plt.close()

print("\nFeature importance analysis completed.")
print("Results saved in reports/feature_importance.csv")
print("Chart saved in reports/feature_importance.png")
