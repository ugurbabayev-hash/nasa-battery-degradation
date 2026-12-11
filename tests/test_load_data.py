import pandas as pd
import pytest

from src.load_data import COLUMNS, check_data


def make_valid_data():
    """Create a small valid dataset for the tests."""
    data = {
        "battery_id": ["B0005", "B0006"],
        "cycle": [1, 1],
        "voltage": [4.1, 4.0],
        "temperature": [25.0, 26.0],
        "capacity": [1.85, 1.90],
        "soh": [0.99, 0.98],
        "rul": [100, 99],
    }
    return pd.DataFrame(data)


# 1. Correct data should pass validation.
def test_valid_data():
    df = make_valid_data()
    assert check_data(df) is None


# 2. A required column must not be missing.
def test_missing_columns():
    df = make_valid_data().drop(columns=["temperature"])

    with pytest.raises(ValueError, match="Missing columns"):
        check_data(df)


# 3. Missing values should be rejected.
def test_missing_values():
    df = make_valid_data()
    df.loc[0, "temperature"] = float("nan")

    with pytest.raises(ValueError, match="Dataset has missing values"):
        check_data(df)


# 4. Completely duplicated rows should be rejected.
def test_duplicate_rows():
    df = make_valid_data()
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="Found duplicate rows"):
        check_data(df)


# 5. One battery cannot have two rows for the same cycle.
def test_duplicate_battery_cycle_pairs():
    df = make_valid_data()
    df.loc[1, "battery_id"] = "B0005"
    df.loc[1, "voltage"] = 3.9

    with pytest.raises(ValueError, match="same battery/cycle more than once"):
        check_data(df)


# 6. Text values in numeric columns should be rejected.
def test_non_numeric_values():
    df = make_valid_data()
    df["voltage"] = df["voltage"].astype(object)
    df.loc[0, "voltage"] = "not-a-number"

    with pytest.raises(ValueError, match="Column 'voltage' is not numeric"):
        check_data(df)


# 7. Infinite values should be rejected.
def test_infinite_values():
    df = make_valid_data()
    df.loc[0, "voltage"] = float("inf")

    with pytest.raises(ValueError, match="Column 'voltage' has infinite values"):
        check_data(df)


# 8. A dataset without rows should be rejected.
def test_empty_dataset():
    df = pd.DataFrame(columns=COLUMNS)

    with pytest.raises(ValueError, match="Dataset is empty"):
        check_data(df)


# 9. Empty battery IDs should be rejected.
def test_empty_battery_id():
    df = make_valid_data()
    df.loc[0, "battery_id"] = ""

    with pytest.raises(ValueError, match="Some battery ids are empty"):
        check_data(df)


# 10. Battery IDs with spaces at the beginning or end should be rejected.
def test_battery_id_with_extra_spaces():
    df = make_valid_data()
    df.loc[0, "battery_id"] = " B0005 "

    with pytest.raises(ValueError, match="leading/trailing spaces"):
        check_data(df)


# 11. Battery IDs must follow the B followed by four digits format.
def test_invalid_battery_id_format():
    df = make_valid_data()
    df.loc[0, "battery_id"] = "XYZ"

    with pytest.raises(ValueError, match="Invalid battery ID format"):
        check_data(df)


# 12. A numeric value is not a valid battery ID.
def test_numeric_battery_id():
    df = make_valid_data()
    df["battery_id"] = df["battery_id"].astype(object)
    df.loc[0, "battery_id"] = 123

    with pytest.raises(ValueError, match="Invalid battery ID format"):
        check_data(df)


# 13. Cycle numbers must be positive whole numbers.
def test_cycle_must_be_positive_integer():
    for value in [0, -1, 1.5]:
        df = make_valid_data()
        df["cycle"] = df["cycle"].astype(float)
        df.loc[0, "cycle"] = value

        with pytest.raises(ValueError, match="Cycle numbers must be positive integers"):
            check_data(df)


# 14. Capacity must be greater than zero.
def test_capacity_must_be_positive():
    for value in [0, -1.0]:
        df = make_valid_data()
        df.loc[0, "capacity"] = value

        with pytest.raises(ValueError, match="Column 'capacity' must be positive"):
            check_data(df)


# 15. Voltage must be greater than zero.
def test_voltage_must_be_positive():
    for value in [0, -1.0]:
        df = make_valid_data()
        df.loc[0, "voltage"] = value

        with pytest.raises(ValueError, match="Column 'voltage' must be positive"):
            check_data(df)


# 16. RUL must be a non-negative whole number.
def test_rul_must_be_non_negative_integer():
    for value in [-1, 2.5]:
        df = make_valid_data()
        df["rul"] = df["rul"].astype(float)
        df.loc[0, "rul"] = value

        with pytest.raises(ValueError, match="RUL must contain non-negative integers"):
            check_data(df)


# 17. RUL equal to zero is allowed.
def test_zero_rul_is_valid():
    df = make_valid_data()
    df.loc[0, "rul"] = 0

    assert check_data(df) is None


# 18. Negative SOH values should be rejected.
def test_negative_soh():
    df = make_valid_data()
    df.loc[0, "soh"] = -0.1

    with pytest.raises(ValueError, match="SOH cannot be negative"):
        check_data(df)


# 19. SOH equal to zero is allowed by the current validation rules.
def test_zero_soh_is_valid():
    df = make_valid_data()
    df.loc[0, "soh"] = 0

    assert check_data(df) is None


# 20. SOH values above one are allowed in this dataset.
def test_soh_above_one_is_valid():
    df = make_valid_data()
    df.loc[0, "soh"] = 1.048527

    assert check_data(df) is None


# 21. Temperature has no fixed range restriction in this project.
def test_negative_temperature_is_valid():
    df = make_valid_data()
    df.loc[0, "temperature"] = -100.0

    assert check_data(df) is None


# 22. Large finite numeric values are not rejected by an arbitrary upper limit.
def test_large_finite_values_are_valid():
    df = make_valid_data()
    df.loc[0, "cycle"] = 1_000_000
    df.loc[0, "voltage"] = 1e100
    df.loc[0, "temperature"] = 1e100
    df.loc[0, "capacity"] = 1e100
    df.loc[0, "rul"] = 1_000_000
    df.loc[0, "soh"] = 1e100

    assert check_data(df) is None


# 23. IDs at the ends of the accepted four-digit format are valid.
def test_valid_battery_id_boundaries():
    df = make_valid_data()
    df["battery_id"] = ["B0000", "B9999"]

    assert check_data(df) is None