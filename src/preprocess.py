from pathlib import Path

import pandas as pd
import yaml

if __package__:
    from .load_data import load_data
else:
    from load_data import load_data

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"


def split_data(df):
    with (ROOT / "config.yaml").open() as file:
        config = yaml.safe_load(file)

    min_rows = config["min_rows"]
    train_percent = config["train_percent"]
    if type(min_rows) is not int or min_rows < 2:
        raise ValueError("min_rows must be an integer of at least 2")
    if type(train_percent) is not int or not 1 <= train_percent < 100:
        raise ValueError("train_percent must be an integer from 1 to 99")

    counts = df.groupby("battery_id").size()
    eligible = counts[counts >= min_rows].index
    if eligible.empty:
        raise ValueError(f"No batteries have at least {min_rows} observations")

    df = df[df["battery_id"].isin(eligible)].sort_values(["battery_id", "cycle"])

    train_parts, test_parts = [], []
    for _, battery in df.groupby("battery_id", sort=False):
        split_index = len(battery) * train_percent // 100
        train_parts.append(battery.iloc[:split_index])
        test_parts.append(battery.iloc[split_index:])

    train = pd.concat(train_parts, ignore_index=True)
    test = pd.concat(test_parts, ignore_index=True)

    if not train.merge(test, on=["battery_id", "cycle"]).empty:
        raise ValueError("Train and test share some battery/cycle rows")

    return train, test


def main():
    train, test = split_data(load_data())

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(PROCESSED_DIR / "train.csv", index=False)
    test.to_csv(PROCESSED_DIR / "test.csv", index=False)

    n_train = train.groupby("battery_id").size()
    n_test = test.groupby("battery_id").size()

    print("Batteries used:")
    for battery_id, n in n_train.items():
        print(f"  {battery_id}: {n} train, {n_test[battery_id]} test")
    print(f"Total: {len(train)} train, {len(test)} test")


if __name__ == "__main__":
    main()
