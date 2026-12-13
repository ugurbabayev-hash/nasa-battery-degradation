import pandas as pd
import pytest

from src.preprocess import split_data


@pytest.fixture(autouse=True)
def split_config(tmp_path, monkeypatch):
    monkeypatch.setattr("src.preprocess.ROOT", tmp_path)
    (tmp_path / "config.yaml").write_text("min_rows: 50\ntrain_percent: 70\n")


def battery(battery_id, size):
    return pd.DataFrame({"battery_id": battery_id, "cycle": range(1, size + 1)})


def test_minimum_observations():
    data = pd.concat([battery("B0001", 49), battery("B0002", 50)])
    train, test = split_data(data)
    assert set(train.battery_id) == set(test.battery_id) == {"B0002"}


def test_chronological_split():
    train, test = split_data(battery("B0001", 50))
    assert train.cycle.tolist() == list(range(1, 36))
    assert test.cycle.tolist() == list(range(36, 51))


def test_proportions_round_down_per_battery():
    data = pd.concat([battery("B0001", 51), battery("B0002", 53)])
    train, test = split_data(data)
    assert train.groupby("battery_id").size().to_dict() == {"B0001": 35, "B0002": 37}
    assert test.groupby("battery_id").size().to_dict() == {"B0001": 16, "B0002": 16}


def test_no_leakage():
    data = pd.concat([battery("B0001", 50), battery("B0002", 60)])
    train, test = split_data(data)
    assert train.merge(test, on=["battery_id", "cycle"]).empty
    last_train = train.groupby("battery_id").cycle.max()
    first_test = test.groupby("battery_id").cycle.min()
    assert (last_train < first_test).all()


def test_unsorted_input():
    data = battery("B0001", 50).sample(frac=1, random_state=42)
    train, test = split_data(data)
    assert train.cycle.tolist() + test.cycle.tolist() == list(range(1, 51))


def test_no_eligible_batteries():
    with pytest.raises(ValueError, match="No batteries"):
        split_data(battery("B0001", 49))
