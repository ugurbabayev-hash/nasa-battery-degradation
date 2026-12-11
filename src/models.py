from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeWarning, curve_fit

ROOT = Path(__file__).resolve().parent.parent
TRAIN_PATH = ROOT / "data" / "processed" / "train.csv"
PARAMS_PATH = ROOT / "results" / "tables" / "model_parameters.csv"
MODELS = ("linear", "exponential", "quadratic")


def exponential(x, a, b):
    return a * np.exp(-b * x)


def predict(model, cycles, params):
    # params are ordered a, b (and c for quadratic)
    x = np.asarray(cycles, dtype=float)
    if model == "exponential":
        return exponential(x, *params)
    if model in ("linear", "quadratic"):
        return np.polynomial.polynomial.polyval(x, params)
    raise ValueError(f"Unknown model: {model}")


def fit_model(model, cycles, capacity):
    if model not in MODELS:
        raise ValueError(f"Unknown model: {model}")

    x = np.asarray(cycles, dtype=float)
    y = np.asarray(capacity, dtype=float)

    n_params = 3 if model == "quadratic" else 2
    if np.unique(x).size < n_params:
        raise ValueError(f"Need at least {n_params} distinct cycles")

    if model == "exponential":
        # turn the "could not estimate covariance" warning into a real error
        # so a bad fit gets caught instead of silently saved
        with warnings.catch_warnings():
            warnings.simplefilter("error", OptimizeWarning)
            params, _ = curve_fit(exponential, x, y, p0=(y.mean(), 0.0))
    else:
        params, diag = np.polynomial.polynomial.polyfit(
            x, y, deg=n_params - 1, full=True
        )
        # diag[1] is the rank of the design matrix
        if diag[1] < n_params:
            raise ValueError("Polynomial fit is rank deficient")

    if not np.isfinite(params).all():
        raise ValueError("Fit gave non-finite parameters")
    return params


def main():
    train = pd.read_csv(TRAIN_PATH, dtype={"battery_id": "string"})

    rows = []
    n_failed = 0

    for bid, g in train.groupby("battery_id"):
        for model in MODELS:
            try:
                params = fit_model(model, g["cycle"], g["capacity"])
            except (ValueError, RuntimeError, OptimizeWarning, np.linalg.LinAlgError) as e:
                print(f"{bid} {model} fit failed: {e}", file=sys.stderr)
                n_failed += 1
                continue

            # linear and exponential have no c, so fill it with NaN
            a, b, *rest = params
            c = rest[0] if rest else np.nan
            rows.append((bid, model, a, b, c))

    if not rows:
        raise SystemExit("No successful fits to save")

    PARAMS_PATH.parent.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(rows, columns=["battery_id", "model", "a", "b", "c"])
    out.to_csv(PARAMS_PATH, index=False)

    print(f"Saved {len(rows)} fits to {PARAMS_PATH}")
    if n_failed:
        raise SystemExit(f"{n_failed} fits failed")


if __name__ == "__main__":
    main()