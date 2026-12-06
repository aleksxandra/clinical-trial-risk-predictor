import numpy as np
import pandas as pd
import pytest

from ctrp.features.preprocess import build_preprocessor
from ctrp.modeling.pipeline import (
    LGBM_SEARCH_SPACE,
    make_lgbm_estimator,
    make_lgbm_model,
    sample_lgbm_params,
)
from ctrp.modeling.split import TRAIN, VALIDATION, split_table
from ctrp.modeling.train import cross_validate, xy
from ctrp.modeling.tuning import cross_validate_shared
from tests.fast_config import fast_config
from tests.synthetic import make_feature_table

PARAMS = {
    "num_leaves": 7,
    "min_child_samples": 20,
    "learning_rate": 0.05,
    "n_estimators": 100,
    "colsample_bytree": 0.9,
    "subsample": 0.9,
    "reg_lambda": 1.0,
}


@pytest.fixture(scope="module")
def table():
    return make_feature_table(n=1500, seed=4, signal=True)


@pytest.fixture
def cfg(tmp_path):
    return fast_config(tmp_path)


def test_sample_params_distinct_valid_and_reproducible():
    a, b = sample_lgbm_params(10, seed=1), sample_lgbm_params(10, seed=1)
    assert a == b
    assert len({tuple(p.values()) for p in a}) == 10
    for params in a:
        assert all(params[k] in v for k, v in LGBM_SEARCH_SPACE.items())


def test_shared_preprocessing_cv_equals_full_pipeline_cv(table, cfg):
    train = split_table(table, cfg.split)[TRAIN]
    pre = build_preprocessor(
        text_svd_components=cfg.features.text_svd_components,
        tfidf_min_df=cfg.features.tfidf_min_df,
        random_state=cfg.modeling.random_state,
    )
    shared = cross_validate_shared(pre, {"m": make_lgbm_estimator(PARAMS)}, train, cfg)["m"]
    full = cross_validate(make_lgbm_model(cfg, PARAMS), train, cfg)
    pd.testing.assert_frame_equal(shared, full)


def test_lgbm_learns_signal_and_handles_missing_values(table, cfg):
    s = split_table(table, cfg.split)
    x, y = xy(s[TRAIN], "y_terminated")
    xv, yv = xy(s[VALIDATION], "y_terminated")
    model = make_lgbm_model(cfg, PARAMS).fit(x, y)
    from sklearn.metrics import roc_auc_score

    assert roc_auc_score(yv, model.predict_proba(xv)[:, 1]) > 0.70
    xv = xv.assign(max_age_years=np.nan, has_dmc=np.nan, phase="UNSEEN")
    assert np.isfinite(model.predict_proba(xv)).all()


def test_lgbm_is_deterministic(table, cfg):
    s = split_table(table, cfg.split)
    x, y = xy(s[TRAIN], "y_terminated")
    xv, _ = xy(s[VALIDATION], "y_terminated")
    a = make_lgbm_model(cfg, PARAMS).fit(x, y).predict_proba(xv)
    b = make_lgbm_model(cfg, PARAMS).fit(x, y).predict_proba(xv)
    np.testing.assert_array_equal(a, b)
