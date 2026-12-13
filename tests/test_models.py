import numpy as np
import pytest
from scipy.optimize import OptimizeWarning

from src.models import MODELS, exponential, fit_model, predict


# 1. Check that all three expected models are listed.
def test_models_tuple():
    assert MODELS == ("linear", "exponential", "quadratic")


# 2. Exponential function should equal a at cycle 0 and decrease for positive b.
def test_exponential_basic_behavior():
    x = np.array([0.0, 10.0, 20.0])
    y = exponential(x, a=2.0, b=0.05)

    assert y[0] == pytest.approx(2.0)
    assert y[1] < y[0]
    assert y[2] < y[1]


# 3. Linear prediction should follow y = a + b * x.
def test_predict_linear():
    cycles = np.array([0, 5, 10])
    preds = predict("linear", cycles, [2.0, -0.01])

    expected = np.array([2.0, 1.95, 1.90])
    assert preds == pytest.approx(expected)


# 4. Quadratic prediction should follow y = a + b * x + c * x^2.
def test_predict_quadratic():
    cycles = np.array([0, 2, 4])
    preds = predict("quadratic", cycles, [2.0, -0.02, -0.001])

    expected = np.array([2.0, 1.956, 1.904])
    assert preds == pytest.approx(expected)


# 5. Exponential prediction should match a * exp(-b * x).
def test_predict_exponential():
    cycles = np.array([0, 10, 20])
    preds = predict("exponential", cycles, [2.0, 0.01])

    expected = 2.0 * np.exp(-0.01 * cycles)
    assert preds == pytest.approx(expected)


# 6. Unknown model name in predict should raise ValueError.
def test_predict_unknown_model():
    with pytest.raises(ValueError, match="Unknown model"):
        predict("cubic", [1, 2, 3], [1.0, 0.1])


# 7. Linear fit should recover exact parameters on clean linear data.
def test_fit_linear_exact():
    cycles = np.arange(1, 21, dtype=float)
    true_params = np.array([2.0, -0.005])
    capacity = true_params[0] + true_params[1] * cycles

    params = fit_model("linear", cycles, capacity)
    assert len(params) == 2
    assert params == pytest.approx(true_params)


# 8. Quadratic fit should recover exact parameters on clean quadratic data.
def test_fit_quadratic_exact():
    cycles = np.arange(1, 21, dtype=float)
    true_params = np.array([2.0, -0.002, -0.0001])
    capacity = true_params[0] + true_params[1] * cycles + true_params[2] * (cycles ** 2)

    params = fit_model("quadratic", cycles, capacity)
    assert len(params) == 3
    assert params == pytest.approx(true_params)


# 9. Exponential fit should recover parameters on clean exponential decay data.
def test_fit_exponential_exact():
    cycles = np.arange(1, 51, dtype=float)
    a_true, b_true = 2.0, 0.008
    capacity = a_true * np.exp(-b_true * cycles)

    params = fit_model("exponential", cycles, capacity)
    assert len(params) == 2
    assert params == pytest.approx([a_true, b_true], rel=1e-6)


# 10. Fitted predictions on noisy data should stay close to the true trend.
def test_fit_and_predict_with_noise():
    rng = np.random.default_rng(42)
    cycles = np.arange(1, 51, dtype=float)
    true_cap = 2.0 - 0.005 * cycles
    noisy_cap = true_cap + rng.normal(0.0, 0.005, size=len(cycles))

    params = fit_model("linear", cycles, noisy_cap)
    preds = predict("linear", cycles, params)

    assert preds == pytest.approx(true_cap, abs=0.01)


# 11. Unknown model name in fit_model should raise ValueError.
def test_fit_unknown_model():
    with pytest.raises(ValueError, match="Unknown model"):
        fit_model("logarithmic", [1, 2, 3], [2.0, 1.9, 1.8])


# 12. Too few distinct cycles should raise ValueError.
def test_fit_too_few_distinct_cycles():
    # Linear and exponential need at least 2 distinct cycles.
    for model in ("linear", "exponential"):
        with pytest.raises(ValueError, match="Need at least 2 distinct cycles"):
            fit_model(model, [1, 1, 1], [1.9, 1.89, 1.88])

    # Quadratic needs at least 3 distinct cycles.
    with pytest.raises(ValueError, match="Need at least 3 distinct cycles"):
        fit_model("quadratic", [1, 2, 2], [2.0, 1.95, 1.94])


# 13. Non-finite capacity values (NaN or inf) should be rejected.
def test_fit_rejects_non_finite_values():
    cycles = [1.0, 2.0, 3.0, 4.0]
    bad_capacity = [2.0, np.nan, 1.9, 1.85]

    for model in MODELS:
        with pytest.raises((ValueError, RuntimeError)):
            fit_model(model, cycles, bad_capacity)


# 14. Exponential fit with only two points should fail because covariance cannot be estimated.
def test_exponential_fit_two_points_raises():
    with pytest.raises(OptimizeWarning):
        fit_model("exponential", [1.0, 2.0], [2.0, 1.95])
