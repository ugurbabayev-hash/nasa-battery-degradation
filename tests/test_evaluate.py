import math

import pandas as pd
import pytest

from src.evaluate import evaluate_baseline, evaluate_models


@pytest.fixture
def observations():
    return pd.DataFrame({
        "battery_id": "B0001",
        "cycle": [1, 2, 3],
        "capacity": [3.0, 2.0, 1.0],
    })


@pytest.fixture
def params():
    return pd.DataFrame({
        "battery_id": "B0001",
        "model": ["linear", "exponential", "quadratic"],
        "a": [1.0, 2.0, 4.0],
        "b": [0.0, 0.1, -1.0],
        "c": [None, None, 0.0],
    })


def test_metrics(observations, params):
    metrics, predictions = evaluate_models(observations, params)
    linear = metrics.set_index("model").loc["linear"]
    residuals = predictions.loc[predictions.model == "linear", "residual"]
    assert residuals.tolist() == [2, 1, 0]
    assert linear.rmse == pytest.approx(math.sqrt(5 / 3))
    assert linear.mae == pytest.approx(1)
    assert linear.r2 == pytest.approx(-1.5)


def test_perfect_predictions(observations, params):
    metrics, _ = evaluate_models(observations, params)
    perfect = metrics.set_index("model").loc["quadratic"]
    assert perfect.rmse == perfect.mae == 0
    assert perfect.r2 == 1


def test_missing_fit(observations, params):
    with pytest.raises(ValueError, match="Missing or duplicate"):
        evaluate_models(observations, params.iloc[:-1])


def test_duplicate_fit(observations, params):
    duplicate = pd.concat([params, params.iloc[:1]])
    with pytest.raises(ValueError, match="Missing or duplicate"):
        evaluate_models(observations, duplicate)


def test_constant_capacity(observations, params):
    observations["capacity"] = 2.0
    with pytest.raises(ValueError, match="capacity is constant"):
        evaluate_models(observations, params)


def test_non_finite_predictions(observations, params):
    params.loc[0, "a"] = float("inf")
    with pytest.raises(ValueError, match="non-finite predictions"):
        evaluate_models(observations, params)


def test_baseline_uses_last_training_cycle(observations):
    train = pd.DataFrame({
        "battery_id": "B0001", "cycle": [5, 4], "capacity": [1.0, 3.0]
    })
    test = observations.assign(cycle=[6, 7, 8])
    metrics, _ = evaluate_baseline(train, test)
    row = metrics.iloc[0]
    assert row.last_train_capacity == 1
    assert row.rmse == pytest.approx(math.sqrt(5 / 3))
    assert row.mae == pytest.approx(1)
    assert row.r2 == pytest.approx(-1.5)


def test_baseline_weights_batteries_equally():
    train = pd.DataFrame({
        "battery_id": ["A", "B"], "cycle": [1, 1], "capacity": [2.0, 4.0]
    })
    test = pd.DataFrame({
        "battery_id": ["A", "A", "B", "B", "B", "B"],
        "cycle": [2, 3, 2, 3, 4, 5],
        "capacity": [1.0, 3.0, 2.0, 4.0, 2.0, 4.0],
    })
    _, summary = evaluate_baseline(train, test)
    assert summary.mean_rmse.iloc[0] == pytest.approx((1 + math.sqrt(2)) / 2)
    assert summary.mean_mae.iloc[0] == pytest.approx(1)
    assert summary.mean_r2.iloc[0] == pytest.approx(-0.5)
