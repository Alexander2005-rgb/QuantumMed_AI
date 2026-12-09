
import numpy as np
import pandas as pd


def clean_features(
    X,
    numeric_ranges,
    category_codes
):
    """
    Apply fixed Alzheimer's feature-cleaning rules.

    No statistics are learned here.
    No records are removed.
    """

    if not isinstance(X, pd.DataFrame):
        raise TypeError(
            "Expected a pandas DataFrame"
        )

    df = X.copy()

    # Convert numeric values and invalid entries.
    df = df.apply(
        pd.to_numeric,
        errors="coerce"
    ).astype(float)

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Validate documented dataset ranges.
    for feature, bounds in numeric_ranges.items():

        if feature not in df.columns:
            continue

        lower, upper = bounds

        invalid = (
            (df[feature] < lower)
            | (df[feature] > upper)
        )

        df.loc[invalid, feature] = np.nan

    # Validate binary and categorical codes.
    for feature, allowed in category_codes.items():

        if feature not in df.columns:
            continue

        invalid = (
            df[feature].notna()
            & ~df[feature].isin(allowed)
        )

        df.loc[invalid, feature] = np.nan

    # Check blood pressure consistency.
    if {
        "SystolicBP",
        "DiastolicBP"
    }.issubset(df.columns):

        invalid_bp = (
            df["SystolicBP"].notna()
            & df["DiastolicBP"].notna()
            & (
                df["SystolicBP"]
                <= df["DiastolicBP"]
            )
        )

        df.loc[
            invalid_bp,
            ["SystolicBP", "DiastolicBP"]
        ] = np.nan

    return df
