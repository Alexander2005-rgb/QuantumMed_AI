
import pandas as pd
from pathlib import Path
from ucimlrepo import fetch_ucirepo

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "datasets" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = RAW_DIR / "wdbc.csv"

def download_wdbc():

    print("Downloading WDBC dataset...")

    # Fetch dataset from UCI
    dataset = fetch_ucirepo(id=17)

    # Extract features and target
    X = dataset.data.features.copy()
    y = dataset.data.targets.copy()

    # Combine features and target
    target = y.iloc[:, 0].rename("diagnosis")

    df = pd.concat([X, target], axis=1)

    # Remove ID column if present
    id_columns = [
        col for col in df.columns
        if str(col).strip().lower() in ["id", "sample_code_number"]
    ]

    df.drop(columns=id_columns, inplace=True)

    # Standardise target labels
    df["diagnosis"] = (
        df["diagnosis"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    # Validate labels
    valid_labels = {"M", "B"}

    if not set(df["diagnosis"].unique()).issubset(valid_labels):
        raise ValueError("Unexpected target labels found.")

    # Save dataset
    df.to_csv(OUTPUT_FILE, index=False)

    print("\nDownload successful!")
    print("Saved at:", OUTPUT_FILE)
    print("Dataset shape:", df.shape)
    print("\nClass distribution:")
    print(df["diagnosis"].value_counts())

    print("\nFirst five records:")
    print(df.head())

    return df


if __name__ == "__main__":
    download_wdbc()
