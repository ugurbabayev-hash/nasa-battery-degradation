import numpy as np
import pandas as pd

if __package__:
    from .models import MODELS, PARAMS_PATH, TRAIN_PATH, predict
else:
    from models import MODELS, PARAMS_PATH, TRAIN_PATH, predict

TEST_PATH = TRAIN_PATH.with_name("test.csv")
TABLES = PARAMS_PATH.parent
METRICS = ["rmse", "mae", "r2"]


def score(actual, residuals, battery_id):
    squared_errors = residuals ** 2
    total_variation = np.sum((actual - actual.mean()) ** 2)

    if total_variation == 0:
        raise ValueError(f"{battery_id}: R² is undefined, test capacity is constant")

    rmse = np.sqrt(squared_errors.mean())
    mae = np.abs(residuals).mean()
    r2 = 1 - squared_errors.sum() / total_variation

    return rmse, mae, r2


def evaluate_baseline(train, test):
    last_capacity = train.sort_values("cycle").groupby("battery_id")["capacity"].last()
    rows = []
    for battery_id, group in test.groupby("battery_id"):
        actual = group["capacity"].to_numpy()
        prediction = last_capacity.loc[battery_id]
        rows.append((battery_id, prediction, *score(actual, actual - prediction, battery_id)))

    metrics = pd.DataFrame(rows, columns=["battery_id", "last_train_capacity", *METRICS])
    summary = pd.DataFrame([metrics[METRICS].mean()]).add_prefix("mean_")
    return metrics, summary


def evaluate_models(test, params):
    # Each battery needs exactly one fit per model.
    batteries = test["battery_id"].unique()
    expected = {(battery_id, model) for battery_id in batteries for model in MODELS}
    found = set(zip(params["battery_id"], params["model"]))

    if len(params) != len(expected) or found != expected:
        raise ValueError("Missing or duplicate model fits")

    metric_rows = []
    prediction_frames = []
    groups = test.groupby("battery_id")

    for fit in params.itertuples(index=False):
        battery = groups.get_group(fit.battery_id)
        cycles = battery["cycle"].to_numpy()
        actual = battery["capacity"].to_numpy()

        coefficients = (fit.a, fit.b, fit.c) if fit.model == "quadratic" else (fit.a, fit.b)
        predicted = predict(fit.model, cycles, coefficients)

        if not np.isfinite(predicted).all():
            raise ValueError(f"{fit.battery_id} {fit.model}: non-finite predictions")

        residuals = actual - predicted
        rmse, mae, r2 = score(actual, residuals, fit.battery_id)

        metric_rows.append((fit.battery_id, fit.model, rmse, mae, r2))

        prediction_frames.append(pd.DataFrame({
            "battery_id": fit.battery_id,
            "cycle": cycles,
            "model": fit.model,
            "actual_capacity": actual,
            "predicted_capacity": predicted,
            "residual": residuals,
        }))

    metrics = pd.DataFrame(metric_rows, columns=["battery_id", "model", *METRICS])
    predictions = pd.concat(prediction_frames, ignore_index=True)

    return metrics, predictions


def main():
    train = pd.read_csv(TRAIN_PATH, dtype={"battery_id": "string"})
    test = pd.read_csv(TEST_PATH, dtype={"battery_id": "string"})
    params = pd.read_csv(PARAMS_PATH, dtype={"battery_id": "string"})

    metrics, predictions = evaluate_models(test, params)

    comparison = metrics.groupby("model")[METRICS].mean().add_prefix("mean_")
    comparison = comparison.sort_values("mean_rmse")

    baseline, summary = evaluate_baseline(train, test)
    baseline.to_csv(TABLES / "baseline_metrics.csv", index=False)
    summary.to_csv(TABLES / "baseline_summary.csv", index=False)
    metrics.to_csv(TABLES / "model_metrics.csv", index=False)
    comparison.to_csv(TABLES / "model_comparison.csv")
    predictions.to_csv(TABLES / "predictions.csv", index=False)

    best = comparison.index[0]
    print(f"Evaluated {len(metrics)} fits")
    print(f"Best model by mean RMSE: {best} ({comparison.loc[best, 'mean_rmse']:.6f})")


if __name__ == "__main__":
    main()
