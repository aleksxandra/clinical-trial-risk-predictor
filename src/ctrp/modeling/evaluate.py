"""Evaluation metrics: discrimination, calibration and a business-oriented top-k precision."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

_EPS = 1e-6


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Weighted mean |observed rate - mean prediction| over equal-width probability bins."""
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in np.unique(bins):
        mask = bins == b
        ece += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(ece)


def calibration_slope_intercept(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Logistic recalibration of logit(p): slope 1 and intercept 0 mean perfect calibration.

    Slope < 1 indicates over-confident (too extreme) predictions.
    """
    logit = np.log(np.clip(p, _EPS, 1 - _EPS) / (1 - np.clip(p, _EPS, 1 - _EPS)))
    if np.allclose(logit, logit[0]):
        return float("nan"), float("nan")
    model = LogisticRegression(C=np.inf).fit(  # unpenalised
        logit.reshape(-1, 1), y
    )
    return float(model.coef_[0, 0]), float(model.intercept_[0])


def precision_at_top(y: np.ndarray, p: np.ndarray, fraction: float = 0.1) -> float:
    """Share of positives among the ``fraction`` highest-risk trials (stable tie-breaking)."""
    k = max(1, int(round(fraction * len(p))))
    top = np.argsort(-p, kind="stable")[:k]
    return float(y[top].mean())


def compute_metrics(y, p) -> dict[str, float]:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    if len(np.unique(y)) < 2:
        raise ValueError("Metrics need both classes present")
    slope, intercept = calibration_slope_intercept(y, p)
    return {
        "n": int(len(y)),
        "base_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, _EPS, 1 - _EPS))),
        "ece": expected_calibration_error(y, p),
        "calibration_slope": slope,
        "calibration_intercept": intercept,
        "mean_prediction": float(p.mean()),
        "precision_at_10pct": precision_at_top(y, p, 0.1),
    }


BOOTSTRAP_METRICS: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "roc_auc": roc_auc_score,
    "pr_auc": average_precision_score,
    "brier": brier_score_loss,
}


def bootstrap_ci(
    y, p, n_samples: int = 500, alpha: float = 0.05, seed: int = 0
) -> dict[str, tuple[float, float]]:
    """Percentile bootstrap confidence intervals for ROC-AUC, PR-AUC and Brier score."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {name: [] for name in BOOTSTRAP_METRICS}
    for _ in range(n_samples):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        for name, fn in BOOTSTRAP_METRICS.items():
            draws[name].append(fn(y[idx], p[idx]))
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {
        name: (float(np.percentile(v, lo)), float(np.percentile(v, hi)))
        for name, v in draws.items()
    }
