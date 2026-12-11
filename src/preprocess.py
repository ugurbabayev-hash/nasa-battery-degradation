from pathlib import Path

import pandas as pd

from load_data import load_data

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
MIN_ROWS = 50
TRAIN_PERCENT = 70


def split_data(df):
    # only keep batteries with enough cycles to split meaningfully
    counts = df.groupby("battery_id").size()
    keep = counts[counts >= MIN_ROWS].index
    if keep.empty:
        raise ValueError(f"No batteries have at least {MIN_ROWS} observations")

    df = df[df["battery_id"].isin(keep)].sort_values(["battery_id", "cycle"])

    train_parts, test_parts = [], []
    for _, g in df.groupby("battery_id", sort=False):
        # split each battery on its own timeline: early cycles train,
        # later cycles test (no shuffling, so no future data leaks in)
        cut = len(g) * TRAIN_PERCENT // 100
        train_parts.append(g.iloc[:cut])
        test_parts.append(g.iloc[cut:])

    train = pd.concat(train_parts, ignore_index=True)
    test = pd.concat(test_parts, ignore_index=True)

    # sanity check, the two sets should never overlap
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
    for bid, n in n_train.items():
        print(f"  {bid}: {n} train, {n_test[bid]} test")
    print(f"Total: {len(train)} train, {len(test)} test")


if __name__ == "__main__":
    main()