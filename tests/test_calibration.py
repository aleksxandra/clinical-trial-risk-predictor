import pickle

import numpy as np
import pytest
from sklearn.metrics import brier_score_loss

from ctrp.modeling.calibration import (
    CalibratedModel,
    Calibrator,
    compare_calibration,
    crossval_calibration,
    select_calibration,
)

rng = np.random.default_rng(0)


def miscalibrated(n=20_000):
    p_true = rng.uniform(0.02, 0.6, n)
    y = (rng.random(n) < p_true).astype(int)
    p_model = np.clip(p_true * 1.5, 0, 0.99)  # systematically too high
    return p_model, y


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_calibration_improves_brier_out_of_fold(method):
    p, y = miscalibrated()
    oof = crossval_calibration(p, y, ["none", method], n_splits=5, seed=0)
    assert brier_score_loss(y, oof[method]) < brier_score_loss(y, oof["none"])
    assert np.all((oof[method] >= 0) & (oof[method] <= 1))


def test_none_is_identity():
    p = rng.uniform(0, 1, 100)
    assert np.array_equal(Calibrator("none").fit(p, p > 0.5).transform(p), p)


def test_out_of_fold_scores_are_honest_for_isotonic():
    """With labels unrelated to scores, in-sample isotonic looks better than chance;
    out-of-fold it must not (it is never scored on rows it was fitted on)."""
    p = rng.uniform(0, 1, 2000)
    y = (rng.random(2000) < 0.2).astype(int)
    in_sample = brier_score_loss(y, Calibrator("isotonic").fit(p, y).transform(p))
    oof = brier_score_loss(y, crossval_calibration(p, y, ["isotonic"], 5, 0)["isotonic"])
    constant = brier_score_loss(y, np.full_like(p, y.mean()))
    assert in_sample < constant < oof + 1e-3


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        Calibrator("platt")


@pytest.mark.parametrize(
    ("briers", "gain", "expected"),
    [
        ({"none": 0.160, "sigmoid": 0.150, "isotonic": 0.149}, 0.0005, "isotonic"),
        ({"none": 0.160, "sigmoid": 0.150, "isotonic": 0.1498}, 0.0005, "sigmoid"),
        ({"none": 0.1600, "sigmoid": 0.1598, "isotonic": 0.1597}, 0.0005, "none"),
        ({"none": 0.150, "sigmoid": 0.160, "isotonic": 0.170}, 0.0, "none"),
    ],
)
def test_select_calibration_prefers_simpler_unless_clearly_better(briers, gain, expected):
    metrics = {m: {"brier": b} for m, b in briers.items()}
    assert select_calibration(metrics, gain) == expected


def test_compare_calibration_returns_metrics_per_method():
    p, y = miscalibrated(5000)
    out = compare_calibration(p, y, ["none", "sigmoid", "isotonic"], n_splits=5, seed=0)
    assert set(out) == {"none", "sigmoid", "isotonic"}
    assert out["sigmoid"]["ece"] < out["none"]["ece"]


class _Fixed:
    def predict_proba(self, x):
        p = np.asarray(x, dtype=float).ravel()
        return np.column_stack([1 - p, p])


def test_calibrated_model_outputs_valid_probabilities_and_pickles():
    p, y = miscalibrated(2000)
    model = CalibratedModel(_Fixed(), Calibrator("sigmoid").fit(p, y))
    out = model.predict_proba(p)
    assert out.shape == (2000, 2) and np.allclose(out.sum(axis=1), 1)
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict_proba(p), out)
