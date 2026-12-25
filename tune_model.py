import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Create output folders
Path("models").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)

# Load data
df = pd.read_csv("data/processed/medibuddy_merged.csv")

X = df.drop(columns=["Policy no.", "charges_usd"])
y = df["charges_usd"]

numeric_features = ["age", "bmi", "children"]
categorical_features = ["sex", "smoker", "region"]

# Preprocessing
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

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Complete pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", GradientBoostingRegressor(random_state=42))
])

# Hyperparameter search space
param_distributions = {
    "model__n_estimators": [100, 150, 200, 250, 300, 400],
    "model__learning_rate": [0.01, 0.03, 0.05, 0.07, 0.1],
    "model__max_depth": [2, 3, 4, 5],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4],
    "model__subsample": [0.7, 0.8, 0.9, 1.0]
}

# Randomized search with 5-fold cross-validation
search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_distributions,
    n_iter=20,
    scoring="neg_root_mean_squared_error",
    cv=5,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

print("\n========== HYPERPARAMETER TUNING ==========")
print("Starting 5-fold cross-validation...")

search.fit(X_train, y_train)

# Best cross-validation result
best_model = search.best_estimator_

print("\nBest parameters:")
print(search.best_params_)

print("\nBest cross-validation RMSE:")
print(round(-search.best_score_, 2))

# Evaluate tuned model on the holdout test set
predictions = best_model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\n========== TUNED MODEL TEST RESULTS ==========")
print(f"MAE:  {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2:   {r2:.4f}")

# Save model and tuning results
joblib.dump(best_model, "models/best_model_tuned.pkl")

results = pd.DataFrame(search.cv_results_)
results.to_csv("reports/hyperparameter_search_results.csv", index=False)

summary = pd.DataFrame([{
    "Model": "Tuned Gradient Boosting",
    "CV_RMSE": -search.best_score_,
    "Test_MAE": mae,
    "Test_RMSE": rmse,
    "Test_R2": r2
}])

summary.to_csv("reports/tuned_model_metrics.csv", index=False)

print("\n========== TUNING COMPLETED ==========")
print("Model saved: models/best_model_tuned.pkl")
print("Search results: reports/hyperparameter_search_results.csv")
print("Metrics: reports/tuned_model_metrics.csv")
