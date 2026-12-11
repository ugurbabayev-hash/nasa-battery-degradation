import numpy as np
import pandas as pd

if __package__:
    from .models import MODELS, PARAMS_PATH, ROOT, predict
else:
    from models import MODELS, PARAMS_PATH, ROOT, predict

TEST_PATH = ROOT / "data" / "processed" / "test.csv"
TABLES = PARAMS_PATH.parent
METRICS = ["rmse", "mae", "r2"]


def evaluate_models(test, params):
    # every test battery should have exactly one fit per model
    expected = {(bid, m) for bid in test["battery_id"].unique() for m in MODELS}
    found = set(zip(params["battery_id"], params["model"]))

    if len(params) != len(expected) or found != expected:
        raise ValueError("Missing or duplicate model fits")

    metric_rows = []
    pred_frames = []
    groups = test.groupby("battery_id")

    for fit in params.itertuples(index=False):
        g = groups.get_group(fit.battery_id)
        x = g["cycle"].to_numpy()
        y = g["capacity"].to_numpy()

        # only the quadratic has a c coefficient
        coefs = (fit.a, fit.b, fit.c) if fit.model == "quadratic" else (fit.a, fit.b)
        pred = predict(fit.model, x, coefs)

        if not np.isfinite(pred).all():
            raise ValueError(f"{fit.battery_id} {fit.model}: non-finite predictions")

        resid = y - pred
        sq_err = resid ** 2
        ss_tot = np.sum((y - y.mean()) ** 2)

        if ss_tot == 0:
            raise ValueError(f"{fit.battery_id}: R² is undefined, test capacity is constant")

        rmse = np.sqrt(sq_err.mean())
        mae = np.abs(resid).mean()
        r2 = 1 - sq_err.sum() / ss_tot

        metric_rows.append((fit.battery_id, fit.model, rmse, mae, r2))

        pred_frames.append(pd.DataFrame({
            "battery_id": fit.battery_id,
            "cycle": x,
            "model": fit.model,
            "actual_capacity": y,
            "predicted_capacity": pred,
            "residual": resid,
        }))

    metrics = pd.DataFrame(metric_rows, columns=["battery_id", "model", *METRICS])
    predictions = pd.concat(pred_frames, ignore_index=True)

    return metrics, predictions


def main():
    test = pd.read_csv(TEST_PATH, dtype={"battery_id": "string"})
    params = pd.read_csv(PARAMS_PATH, dtype={"battery_id": "string"})

    metrics, predictions = evaluate_models(test, params)

    # average metrics across batteries and rank models by RMSE
    comparison = metrics.groupby("model")[METRICS].mean().add_prefix("mean_")
    comparison = comparison.sort_values("mean_rmse")

    metrics.to_csv(TABLES / "model_metrics.csv", index=False)
    comparison.to_csv(TABLES / "model_comparison.csv")
    predictions.to_csv(TABLES / "predictions.csv", index=False)

    best = comparison.index[0]
    print(f"Evaluated {len(metrics)} fits")
    print(f"Best model by mean RMSE: {best} ({comparison.iloc[0]['mean_rmse']:.6f})")


if __name__ == "__main__":
    main()