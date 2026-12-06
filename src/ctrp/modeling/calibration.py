"""Post-hoc probability calibration fitted on the validation period.

Comparing methods on the same rows a calibrator was fitted on would favour isotonic regression
(it can memorise). :func:`crossval_calibration` therefore scores each method out-of-fold with
K-fold CV *inside* the validation period; the chosen method is then refitted on all of it.
"""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from ctrp.modeling.evaluate import compute_metrics

_EPS = 1e-6
METHOD_COMPLEXITY = {"none": 0, "sigmoid": 1, "isotonic": 2}


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, _EPS, 1 - _EPS)
    return np.log(p / (1 - p)).reshape(-1, 1)


class Calibrator:
    """Maps raw scores to probabilities: ``none``, ``sigmoid`` (Platt) or ``isotonic``."""

    def __init__(self, method: str = "none") -> None:
        if method not in METHOD_COMPLEXITY:
            raise ValueError(f"Unknown calibration method {method!r}")
        self.method = method

    def fit(self, p, y) -> Calibrator:
        p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=int)
        if self.method == "sigmoid":
            self.model_ = LogisticRegression(C=np.inf).fit(_logit(p), y)
        elif self.method == "isotonic":
            self.model_ = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
        return self

    def transform(self, p) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        if self.method == "sigmoid":
            return self.model_.predict_proba(_logit(p))[:, 1]
        if self.method == "isotonic":
            return self.model_.predict(p)
        return p


def crossval_calibration(p, y, methods, n_splits: int = 5, seed: int = 0) -> dict[str, np.ndarray]:
    """Out-of-fold calibrated predictions for each method (each row calibrated by a model that
    never saw it)."""
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=int)
    out = {m: np.empty_like(p) for m in methods}
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fit_idx, eval_idx in folds.split(p.reshape(-1, 1), y):
        for method in methods:
            cal = Calibrator(method).fit(p[fit_idx], y[fit_idx])
            out[method][eval_idx] = cal.transform(p[eval_idx])
    return out


def select_calibration(metrics: dict[str, dict], min_brier_gain: float) -> str:
    """Lowest out-of-fold Brier score; a more complex method must win by ``min_brier_gain``."""
    best = None
    for method in sorted(metrics, key=METHOD_COMPLEXITY.__getitem__):
        if best is None or metrics[method]["brier"] < metrics[best]["brier"] - min_brier_gain:
            best = method
    return best


def compare_calibration(p, y, methods, n_splits: int, seed: int) -> dict[str, dict]:
    oof = crossval_calibration(p, y, methods, n_splits=n_splits, seed=seed)
    return {m: compute_metrics(y, oof[m]) for m in methods}


class CalibratedModel:
    """A fitted pipeline followed by a fitted calibrator (pickle-able)."""

    def __init__(self, pipeline, calibrator: Calibrator) -> None:
        self.pipeline = pipeline
        self.calibrator = calibrator

    def predict_proba(self, x) -> np.ndarray:
        p = self.calibrator.transform(self.pipeline.predict_proba(x)[:, 1])
        return np.column_stack([1 - p, p])
