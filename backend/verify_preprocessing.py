
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

files = [
    ROOT / "datasets/processed/classical/wdbc_train.csv",
    ROOT / "datasets/processed/classical/wdbc_validation.csv",
    ROOT / "datasets/processed/classical/wdbc_test.csv",
    ROOT / "datasets/processed/quantum/wdbc_train_pca.csv",
    ROOT / "datasets/processed/quantum/wdbc_validation_pca.csv",
    ROOT / "datasets/processed/quantum/wdbc_test_pca.csv"
]

for file in files:

    print("\nChecking:", file.name)

    df = pd.read_csv(file)

    print("Shape:", df.shape)
    print("Missing values:", df.isnull().sum().sum())

    print("Diagnosis distribution:")
    print(df["diagnosis"].value_counts().to_dict())

    assert df["diagnosis"].isin([0, 1]).all()
    assert df.isnull().sum().sum() == 0

print("\nAll processed datasets verified!")
