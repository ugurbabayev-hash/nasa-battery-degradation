from pathlib import Path
import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "battery_cycle_level_dataset_CLEAN_FINAL.csv"

COLUMNS = ["battery_id", "cycle", "voltage", "temperature", "capacity", "soh", "rul"]
NUMERIC_COLUMNS = COLUMNS[1:]


def check_data(df):
    # make sure all the columns we need are there
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if df.empty:
        raise ValueError("Dataset is empty")

    if df.isnull().any().any():
        raise ValueError("Dataset has missing values")

    # battery ids should be clean strings
    ids = df["battery_id"].astype("string")
    if (ids == "").any():
        raise ValueError("Some battery ids are empty")
    if (ids != ids.str.strip()).any():
        raise ValueError("Some battery ids have leading/trailing spaces")
    if not ids.str.fullmatch(r"B[0-9]{4}").all():
        raise ValueError("Invalid battery ID format")

    if df.duplicated().any():
        raise ValueError("Found duplicate rows")
    if df.duplicated(["battery_id", "cycle"]).any():
        raise ValueError("Found the same battery/cycle more than once")

    for col in NUMERIC_COLUMNS:
        if not pd.api.types.is_any_real_numeric_dtype(df[col]):
            raise ValueError(f"Column '{col}' is not numeric")
        if np.isinf(df[col]).any():
            raise ValueError(f"Column '{col}' has infinite values")

    # check numerical ranges
    if (df["cycle"] <= 0).any() or (df["cycle"] % 1 != 0).any():
        raise ValueError("Cycle numbers must be positive integers")

    for col in ["capacity", "voltage"]:
        if (df[col] <= 0).any():
            raise ValueError(f"Column '{col}' must be positive")

    if (df["rul"] < 0).any() or (df["rul"] % 1 != 0).any():
        raise ValueError("RUL must contain non-negative integers")

    if (df["soh"] < 0).any():
        raise ValueError("SOH cannot be negative")


def load_data(path=DATA_PATH):
    """Load the battery CSV and check it's clean."""
    df = pd.read_csv(path, dtype={"battery_id": "string"})
    check_data(df)
    return df


if __name__ == "__main__":
    df = load_data()
    print("Shape:", df.shape)
    print("Batteries:", df["battery_id"].nunique())