import numpy as np
import pytest

from ctrp.modeling.evaluate import (
    bootstrap_ci,
    calibration_slope_intercept,
    compute_metrics,
    expected_calibration_error,
    precision_at_top,
)

rng = np.random.default_rng(0)


def test_perfect_predictions():
    y = np.array([0, 0, 1, 1])
    m = compute_metrics(y, np.array([0.0, 0.0, 1.0, 1.0]))
    assert m["roc_auc"] == 1.0 and m["pr_auc"] == 1.0 and m["brier"] == 0.0
    assert m["base_rate"] == 0.5 and m["n"] == 4


def test_constant_prediction_has_chance_auc_and_pr_auc_equal_base_rate():
    y = (rng.random(1000) < 0.2).astype(int)
    m = compute_metrics(y, np.full(1000, 0.2))
    assert m["roc_auc"] == 0.5
    assert m["pr_auc"] == pytest.approx(y.mean())
    assert np.isnan(m["calibration_slope"])


def test_single_class_raises():
    with pytest.raises(ValueError):
        compute_metrics(np.zeros(5), np.full(5, 0.1))


def test_calibrated_predictions_have_small_ece_and_unit_slope():
    p = rng.uniform(0.01, 0.99, 50_000)
    y = (rng.random(50_000) < p).astype(int)
    assert expected_calibration_error(y, p) < 0.01
    slope, intercept = calibration_slope_intercept(y, p)
    assert slope == pytest.approx(1.0, abs=0.05) and intercept == pytest.approx(0.0, abs=0.05)


def test_overconfident_predictions_have_slope_below_one():
    p_true = rng.uniform(0.05, 0.95, 50_000)
    y = (rng.random(50_000) < p_true).astype(int)
    logit = np.log(p_true / (1 - p_true))
    p_over = 1 / (1 + np.exp(-2 * logit))  # twice as extreme
    slope, _ = calibration_slope_intercept(y, p_over)
    assert slope == pytest.approx(0.5, abs=0.05)
    assert expected_calibration_error(y, p_over) > 0.05


def test_precision_at_top():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    p = np.linspace(1, 0, 10)
    assert precision_at_top(y, p, 0.1) == 1.0
    assert precision_at_top(y, p, 0.3) == pytest.approx(2 / 3)


def test_bootstrap_ci_contains_estimate_and_is_reproducible():
    p = rng.uniform(0, 1, 2000)
    y = (rng.random(2000) < p).astype(int)
    a = bootstrap_ci(y, p, n_samples=200, seed=1)
    b = bootstrap_ci(y, p, n_samples=200, seed=1)
    assert a == b
    point = compute_metrics(y, p)
    for name, (lo, hi) in a.items():
        assert lo <= point[name] <= hi
