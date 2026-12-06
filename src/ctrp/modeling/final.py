"""Model selection, calibration and the one-time test evaluation.

:func:`select_and_calibrate` uses the training and validation periods only. The test period is
read exclusively by :func:`evaluate_on_test`, which the CLI runs once, after every choice
(model family, hyperparameters, calibration method) has been fixed.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from ctrp.config import Config
from ctrp.features.preprocess import build_preprocessor
from ctrp.modeling.calibration import (
    CalibratedModel,
    Calibrator,
    compare_calibration,
    select_calibration,
)
from ctrp.modeling.evaluate import bootstrap_ci, compute_metrics
from ctrp.modeling.pipeline import (
    make_lgbm_estimator,
    make_lgbm_model,
    make_logistic_model,
    make_prior_model,
    sample_lgbm_params,
)
from ctrp.modeling.split import TEST, TRAIN, VALIDATION, split_table
from ctrp.modeling.train import cross_validate, xy
from ctrp.modeling.tuning import cross_validate_shared

Log = Callable[[str], None]


def _cv_summary(folds: pd.DataFrame) -> dict[str, float]:
    return {
        f"{m}_{stat}": float(getattr(folds[m], stat)())
        for m in ("roc_auc", "pr_auc", "brier")
        for stat in ("mean", "std")
    }


def tune_logistic(train: pd.DataFrame, cfg: Config, log: Log) -> tuple[float, pd.DataFrame]:
    metric = cfg.modeling.selection_metric
    results = {}
    for c in cfg.modeling.logreg_c_grid:
        log(f"logreg CV: C={c:g}")
        results[c] = cross_validate(make_logistic_model(cfg, c=c), train, cfg)
    best = max(results, key=lambda c: results[c][metric].mean())
    return best, results[best]


def tune_lgbm(
    train: pd.DataFrame, cfg: Config, log: Log
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Random search on the expanding-window folds; returns best params, its folds, leaderboard."""
    candidates = sample_lgbm_params(cfg.modeling.lgbm_n_iter, cfg.modeling.random_state)
    pre = build_preprocessor(
        text_svd_components=cfg.features.text_svd_components,
        tfidf_min_df=cfg.features.tfidf_min_df,
        random_state=cfg.modeling.random_state,
    )
    estimators = {
        f"lgbm_{i:02d}": make_lgbm_estimator(p, cfg.modeling.random_state)
        for i, p in enumerate(candidates)
    }
    folds = cross_validate_shared(pre, estimators, train, cfg, log)
    metric = cfg.modeling.selection_metric
    board = pd.DataFrame(
        [{"name": n, **candidates[i], **_cv_summary(folds[n])} for i, n in enumerate(estimators)]
    ).sort_values(f"{metric}_mean", ascending=False, ignore_index=True)
    best_name = board.loc[0, "name"]
    best_params = candidates[list(estimators).index(best_name)]
    return best_params, folds[best_name], board


def select_and_calibrate(table: pd.DataFrame, cfg: Config, log: Log = lambda _: None) -> dict:
    """Tune both families on train CV, pick the better one, calibrate it on validation."""
    splits = split_table(table, cfg.split)  # no test period
    train, valid = splits[TRAIN], splits[VALIDATION]
    metric = cfg.modeling.selection_metric

    best_c, lr_folds = tune_logistic(train, cfg, log)
    best_params, lgbm_folds, board = tune_lgbm(train, cfg, log)
    family = "lgbm" if lgbm_folds[metric].mean() > lr_folds[metric].mean() else "logreg"
    log(f"Selected family: {family} (mean CV {metric})")

    x_tr, y_tr = xy(train, cfg.target.name)
    x_va, y_va = xy(valid, cfg.target.name)
    models = {
        "prior": make_prior_model().fit(x_tr, y_tr),
        "logreg": make_logistic_model(cfg, c=best_c).fit(x_tr, y_tr),
        "lgbm": make_lgbm_model(cfg, best_params).fit(x_tr, y_tr),
    }
    validation = {n: compute_metrics(y_va, m.predict_proba(x_va)[:, 1]) for n, m in models.items()}

    raw_valid = models[family].predict_proba(x_va)[:, 1]
    calibration = compare_calibration(
        raw_valid,
        y_va,
        cfg.modeling.calibration_methods,
        n_splits=cfg.modeling.calibration_cv_folds,
        seed=cfg.modeling.random_state,
    )
    method = select_calibration(calibration, cfg.modeling.calibration_min_brier_gain)
    log(f"Selected calibration: {method}")
    final = CalibratedModel(models[family], Calibrator(method).fit(raw_valid, y_va))
    return {
        "n_train": len(train),
        "n_validation": len(valid),
        "cv": {
            "logreg": {"C": best_c, **_cv_summary(lr_folds)},
            "lgbm": {"params": best_params, **_cv_summary(lgbm_folds)},
        },
        "lgbm_leaderboard": board,
        "family": family,
        "validation_uncalibrated": validation,
        "calibration_oof": calibration,
        "calibration_method": method,
        "models": models,
        "final": final,
    }


def evaluate_on_test(table: pd.DataFrame, selection: dict, cfg: Config) -> dict:
    """One-time evaluation on the holdout test period (models are already fitted and frozen)."""
    test = split_table(table, cfg.split, include_test=True)[TEST]
    x_te, y_te = xy(test, cfg.target.name)
    models = selection["models"]
    family = selection["family"]
    predictions = {
        "final": selection["final"].predict_proba(x_te)[:, 1],
        "uncalibrated": models[family].predict_proba(x_te)[:, 1],
        "logreg": models["logreg"].predict_proba(x_te)[:, 1],
        "prior": models["prior"].predict_proba(x_te)[:, 1],
    }
    metrics = {}
    for name, p in predictions.items():
        metrics[name] = {
            **compute_metrics(y_te, p),
            "ci95": bootstrap_ci(
                y_te, p, cfg.modeling.bootstrap_samples, seed=cfg.modeling.random_state
            ),
        }
    return {
        "n_test": len(test),
        "y": np.asarray(y_te),
        "predictions": predictions,
        "metrics": metrics,
    }
