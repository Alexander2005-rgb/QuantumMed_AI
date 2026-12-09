
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = PROJECT_ROOT / "datasets" / "raw" / "wdbc.csv"

# Load dataset
df = pd.read_csv(DATA_FILE)

print("===== DATASET INFORMATION =====")

print("\nShape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nStatistical summary:")
print(df.describe())

print("\nTarget distribution:")
print(df["diagnosis"].value_counts())

# Class distribution plot
df["diagnosis"].value_counts().plot(
    kind="bar",
    title="Breast Cancer Class Distribution"
)

plt.xlabel("Diagnosis")
plt.ylabel("Number of Samples")
plt.tight_layout()
plt.show()

