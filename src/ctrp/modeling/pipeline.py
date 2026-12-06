"""Model pipelines. Every fitted step (encoders, imputers, TF-IDF/SVD, model) sits inside one
sklearn ``Pipeline``, so ``fit`` on the training rows is the only place anything is learned."""

from __future__ import annotations

from typing import Any

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from ctrp.config import Config
from ctrp.features.preprocess import build_preprocessor


def make_prior_model() -> Pipeline:
    """Predicts the training base rate for every trial (reference for all metrics)."""
    return Pipeline([("model", DummyClassifier(strategy="prior"))])


def make_logistic_model(
    cfg: Config, c: float = 1.0, exclude: frozenset[str] = frozenset()
) -> Pipeline:
    pre = build_preprocessor(
        text_svd_components=cfg.features.text_svd_components,
        tfidf_min_df=cfg.features.tfidf_min_df,
        random_state=cfg.modeling.random_state,
        linear=True,
        exclude=exclude,
    )
    model = LogisticRegression(C=c, max_iter=5000, random_state=cfg.modeling.random_state)
    return Pipeline([("pre", pre), ("model", model)])


# Random-search space for LightGBM. Kept small and conservative: ~21k training rows and a weak
# signal favour shallow trees, strong leaf-size limits and subsampling.
LGBM_SEARCH_SPACE: dict[str, list[Any]] = {
    "num_leaves": [7, 15, 31, 63],
    "min_child_samples": [20, 50, 100, 200],
    "learning_rate": [0.01, 0.02, 0.05, 0.1],
    "n_estimators": [100, 200, 400, 800],
    "colsample_bytree": [0.5, 0.7, 0.9],
    "subsample": [0.7, 0.9, 1.0],
    "reg_lambda": [0.0, 1.0, 5.0, 10.0],
}


def sample_lgbm_params(n_iter: int, seed: int) -> list[dict[str, Any]]:
    """``n_iter`` distinct random configurations from :data:`LGBM_SEARCH_SPACE`."""
    rng = np.random.default_rng(seed)
    seen: set[tuple] = set()
    out: list[dict[str, Any]] = []
    while len(out) < n_iter:
        params = {k: v[rng.integers(len(v))] for k, v in LGBM_SEARCH_SPACE.items()}
        key = tuple(params.values())
        if key not in seen:
            seen.add(key)
            out.append({k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()})
    return out


def make_lgbm_estimator(params: dict[str, Any], random_state: int = 0) -> LGBMClassifier:
    return LGBMClassifier(
        **params,
        subsample_freq=1,
        random_state=random_state,
        n_jobs=4,
        deterministic=True,
        force_row_wise=True,
        verbose=-1,
    )


def make_lgbm_model(cfg: Config, params: dict[str, Any]) -> Pipeline:
    """Tree preprocessing (NaN kept, LightGBM handles missing values) + LightGBM."""
    pre = build_preprocessor(
        text_svd_components=cfg.features.text_svd_components,
        tfidf_min_df=cfg.features.tfidf_min_df,
        random_state=cfg.modeling.random_state,
        linear=False,
    )
    return Pipeline(
        [("pre", pre), ("model", make_lgbm_estimator(params, cfg.modeling.random_state))]
    )
