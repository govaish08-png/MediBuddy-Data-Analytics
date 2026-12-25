import pandas as pd

# Load the original Excel datasets
personal = pd.read_excel(
    "data/raw/Medibuddy insurance data personal details (1) (2).xlsx"
)

charges = pd.read_excel(
    "data/raw/Medibuddy Insurance Data Price (1) (2).xlsx"
)

# Merge using the common policy number
df = pd.merge(
    charges,
    personal,
    on="Policy no.",
    how="inner",
    validate="one_to_one"
)

# Rename the original charges column
df = df.rename(columns={"charges in INR": "charges_usd"})

# Save the combined dataset
df.to_csv(
    "data/processed/medibuddy_merged.csv",
    index=False
)

print("Dataset merged successfully!")
print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())
print("\nFirst five records:")
print(df.head())
