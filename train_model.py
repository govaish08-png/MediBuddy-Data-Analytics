import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

Path("models").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)

df = pd.read_csv("data/processed/medibuddy_merged.csv")

TARGET = "charges_usd"

# Policy number is an identifier, not a predictive feature.
X = df.drop(columns=["Policy no.", TARGET])
y = df[TARGET]

print("\n========== MACHINE LEARNING DATA ==========")
print("Features:", X.columns.tolist())
print("Target:", TARGET)
print("Dataset shape:", X.shape)


# --------------------------------------------------
# 2. DEFINE FEATURES
# --------------------------------------------------

numeric_features = ["age", "bmi", "children"]
categorical_features = ["sex", "smoker", "region"]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])


# --------------------------------------------------
# 3. TRAIN / TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# --------------------------------------------------
# 4. DEFINE MODELS
# --------------------------------------------------

models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )
}


# --------------------------------------------------
# 5. TRAIN AND EVALUATE
# --------------------------------------------------

results = []
trained_models = {}

for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    trained_models[name] = pipeline

    print(f"\n========== {name.upper()} ==========")
    print(f"MAE:  {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R2:   {r2:.4f}")


# --------------------------------------------------
# 6. COMPARE MODELS
# --------------------------------------------------

results_df = pd.DataFrame(results)
results_df = results_df.sort_values(by="RMSE")

results_df.to_csv(
    "reports/model_comparison.csv",
    index=False
)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))


# --------------------------------------------------
# 7. SELECT BEST MODEL
# --------------------------------------------------

best_model_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_model_name]

joblib.dump(best_model, "models/best_model_initial.pkl")

print("\nBest model based on test RMSE:", best_model_name)


# --------------------------------------------------
# 8. PREDICTION VS ACTUAL CHART
# --------------------------------------------------

best_predictions = best_model.predict(X_test)

plt.figure(figsize=(8, 6))
plt.scatter(y_test, best_predictions, alpha=0.6)

min_value = min(y_test.min(), best_predictions.min())
max_value = max(y_test.max(), best_predictions.max())

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    linestyle="--"
)

plt.xlabel("Actual Charges")
plt.ylabel("Predicted Charges")
plt.title(f"Actual vs Predicted - {best_model_name}")

plt.tight_layout()
plt.savefig(
    "reports/prediction_vs_actual.png",
    dpi=300
)
plt.close()

print("\n========== TRAINING COMPLETED ==========")
print("Comparison saved: reports/model_comparison.csv")
print("Best initial model saved: models/best_model_initial.pkl")
print("Prediction chart saved: reports/prediction_vs_actual.png")
