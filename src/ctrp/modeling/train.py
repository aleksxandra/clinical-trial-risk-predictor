"""Baseline training: expanding-window CV on the training period, then train -> validation.

Never touches the test period (holdout); see ``ctrp.modeling.split``.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from ctrp.config import Config
from ctrp.features.registry import ALL_FEATURES
from ctrp.modeling.evaluate import bootstrap_ci, compute_metrics
from ctrp.modeling.pipeline import make_logistic_model, make_prior_model
from ctrp.modeling.split import TRAIN, VALIDATION, expanding_window_folds, split_table


def xy(frame: pd.DataFrame, target: str) -> tuple[pd.DataFrame, np.ndarray]:
    return frame[ALL_FEATURES], frame[target].astype(int).to_numpy()


def cross_validate(model: Pipeline, train: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Metrics of ``model`` on each expanding-window fold (fresh clone fitted per fold)."""
    x, y = xy(train, cfg.target.name)
    rows = []
    for fold in expanding_window_folds(train, cfg.split):
        fitted = clone(model).fit(x.iloc[fold.train_idx], y[fold.train_idx])
        p = fitted.predict_proba(x.iloc[fold.valid_idx])[:, 1]
        rows.append(
            {
                "validation_year": fold.validation_year,
                "n_train": len(fold.train_idx),
                **compute_metrics(y[fold.valid_idx], p),
            }
        )
    return pd.DataFrame(rows)


def run_baselines(
    table: pd.DataFrame, cfg: Config, log: Callable[[str], None] = lambda _: None
) -> dict:
    """CV-select the logistic regression C, refit on train, evaluate on validation.

    Returns CV results per candidate, the selected C and validation metrics with bootstrap CIs.
    """
    splits = split_table(table, cfg.split)  # holdout: no test period here
    train, valid = splits[TRAIN], splits[VALIDATION]
    metric = cfg.modeling.selection_metric

    candidates: dict[str, Pipeline] = {"prior": make_prior_model()}
    for c in cfg.modeling.logreg_c_grid:
        candidates[f"logreg_C={c:g}"] = make_logistic_model(cfg, c=c)

    cv = {}
    for name, model in candidates.items():
        log(f"CV: {name}")
        cv[name] = cross_validate(model, train, cfg)

    logreg_names = [n for n in candidates if n.startswith("logreg")]
    best = max(logreg_names, key=lambda n: cv[n][metric].mean())
    log(f"Selected {best} (best mean CV {metric}); refitting on full train")

    x_tr, y_tr = xy(train, cfg.target.name)
    x_va, y_va = xy(valid, cfg.target.name)
    validation = {}
    fitted_models = {}
    for name in ("prior", best):
        fitted = clone(candidates[name]).fit(x_tr, y_tr)
        p = fitted.predict_proba(x_va)[:, 1]
        validation[name] = {
            **compute_metrics(y_va, p),
            "ci95": bootstrap_ci(
                y_va, p, cfg.modeling.bootstrap_samples, seed=cfg.modeling.random_state
            ),
        }
        fitted_models[name] = fitted
    return {
        "n_train": len(train),
        "n_validation": len(valid),
        "cv": cv,
        "selected": best,
        "validation": validation,
        "models": fitted_models,
    }
