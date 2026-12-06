"""Hyperparameter search on the expanding-window folds with shared preprocessing.

For each fold the (expensive) preprocessor - TF-IDF + SVD, encoders - is fitted once on the
fold's training rows only, and every candidate estimator is then fitted on that transformed
matrix. This is equivalent to running each full Pipeline per fold (verified in
tests/test_tuning.py) but avoids refitting TF-IDF for every candidate.
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd
from sklearn.base import BaseEstimator, clone

from ctrp.config import Config
from ctrp.modeling.evaluate import compute_metrics
from ctrp.modeling.split import expanding_window_folds
from ctrp.modeling.train import xy


def cross_validate_shared(
    preprocessor: BaseEstimator,
    estimators: dict[str, BaseEstimator],
    train: pd.DataFrame,
    cfg: Config,
    log: Callable[[str], None] = lambda _: None,
) -> dict[str, pd.DataFrame]:
    x, y = xy(train, cfg.target.name)
    rows: dict[str, list[dict]] = {name: [] for name in estimators}
    for fold in expanding_window_folds(train, cfg.split):
        log(f"fold {fold.validation_year}: fitting preprocessor on {len(fold.train_idx)} rows")
        pre = clone(preprocessor).fit(x.iloc[fold.train_idx])
        x_tr = pre.transform(x.iloc[fold.train_idx])
        x_va = pre.transform(x.iloc[fold.valid_idx])
        for name, estimator in estimators.items():
            p = clone(estimator).fit(x_tr, y[fold.train_idx]).predict_proba(x_va)[:, 1]
            rows[name].append(
                {
                    "validation_year": fold.validation_year,
                    "n_train": len(fold.train_idx),
                    **compute_metrics(y[fold.valid_idx], p),
                }
            )
    return {name: pd.DataFrame(r) for name, r in rows.items()}
