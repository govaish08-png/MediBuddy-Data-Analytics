import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Create reports directory if it does not exist
Path("reports").mkdir(exist_ok=True)

# Load processed dataset
df = pd.read_csv("data/processed/medibuddy_merged.csv")

TARGET = "charges_usd"

# Dataset overview
print("\n========== DATASET OVERVIEW ==========")
print("Shape:", df.shape)
print("\nData types:")
print(df.dtypes)

# Data quality checks
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())
print("Duplicate policy numbers:", df["Policy no."].duplicated().sum())

# Statistical summary
print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe(include="all"))

# Average charges analysis
for column in ["sex", "smoker", "region", "children"]:
    print(f"\n========== CHARGES BY {column.upper()} ==========")
    print(df.groupby(column)[TARGET].mean().round(2))

# Chart styling
sns.set_theme(style="whitegrid")

# 1. Charges distribution
plt.figure(figsize=(9, 5))
sns.histplot(df[TARGET], bins=30, kde=True)
plt.title("Distribution of Insurance Charges")
plt.xlabel("Insurance Charges")
plt.ylabel("Number of Policyholders")
plt.tight_layout()
plt.savefig("reports/charges_distribution.png", dpi=300)
plt.close()

# 2. Smoker vs non-smoker
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="smoker", y=TARGET)
plt.title("Insurance Charges: Smokers vs Non-Smokers")
plt.xlabel("Smoker")
plt.ylabel("Insurance Charges")
plt.tight_layout()
plt.savefig("reports/smoker_charges.png", dpi=300)
plt.close()

# 3. Age vs charges
plt.figure(figsize=(9, 5))
sns.scatterplot(
    data=df, x="age", y=TARGET,
    hue="smoker", alpha=0.7
)
plt.title("Age vs Insurance Charges")
plt.tight_layout()
plt.savefig("reports/age_charges.png", dpi=300)
plt.close()

# 4. BMI vs charges
plt.figure(figsize=(9, 5))
sns.scatterplot(
    data=df, x="bmi", y=TARGET,
    hue="smoker", alpha=0.7
)
plt.title("BMI vs Insurance Charges")
plt.tight_layout()
plt.savefig("reports/bmi_charges.png", dpi=300)
plt.close()

print("\n========== EDA COMPLETED ==========")
print("All charts saved in the reports/ folder.")
