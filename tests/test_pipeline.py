import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from ctrp.config import load_config
from ctrp.features.registry import ALL_FEATURES
from ctrp.modeling.pipeline import make_logistic_model, make_prior_model
from ctrp.modeling.split import TEST, TRAIN, VALIDATION, split_table
from ctrp.modeling.train import run_baselines, xy
from tests.synthetic import make_feature_table

CFG = load_config("configs/default.yaml")


@pytest.fixture(scope="module")
def table():
    return make_feature_table(n=1500, seed=2, signal=True)


@pytest.fixture(scope="module")
def splits(table):
    return split_table(table, CFG.split, include_test=True)


@pytest.fixture(scope="module")
def fitted_logreg(splits):
    x, y = xy(splits[TRAIN], "y_terminated")
    return make_logistic_model(CFG, c=0.1).fit(x, y)


def test_probabilities_are_valid(fitted_logreg, splits):
    x, _ = xy(splits[VALIDATION], "y_terminated")
    p = fitted_logreg.predict_proba(x)
    assert p.shape == (len(x), 2)
    assert np.all((p >= 0) & (p <= 1)) and np.allclose(p.sum(axis=1), 1)


def test_pipeline_learns_injected_signal(fitted_logreg, splits):
    x, y = xy(splits[VALIDATION], "y_terminated")
    # Theoretical ceiling for the injected masking signal is ~0.79 (1/3 open-label trials with
    # risk 0.55 vs 0.08); ~100 validation rows add noise, so require a clear margin over 0.5.
    assert roc_auc_score(y, fitted_logreg.predict_proba(x)[:, 1]) > 0.70


def test_missing_values_and_unseen_categories_are_handled(fitted_logreg, splits):
    x, _ = xy(splits[VALIDATION], "y_terminated")
    x = x.copy()
    x["max_age_years"] = np.nan
    x["sponsor_term_rate_smoothed"] = np.nan
    x["phase"] = "PHASE_NEVER_SEEN"
    x["eligibility_criteria"] = ""
    p = fitted_logreg.predict_proba(x)[:, 1]
    assert np.isfinite(p).all()


def test_fit_is_deterministic(splits):
    x, y = xy(splits[TRAIN], "y_terminated")
    xv, _ = xy(splits[VALIDATION], "y_terminated")
    a = make_logistic_model(CFG, c=0.1).fit(x, y).predict_proba(xv)
    b = make_logistic_model(CFG, c=0.1).fit(x, y).predict_proba(xv)
    np.testing.assert_array_equal(a, b)


def test_serialization_roundtrip(fitted_logreg, splits, tmp_path):
    x, _ = xy(splits[VALIDATION], "y_terminated")
    joblib.dump(fitted_logreg, tmp_path / "m.joblib")
    loaded = joblib.load(tmp_path / "m.joblib")
    np.testing.assert_array_equal(fitted_logreg.predict_proba(x), loaded.predict_proba(x))


def test_prior_model_predicts_training_base_rate(splits):
    x, y = xy(splits[TRAIN], "y_terminated")
    xv, _ = xy(splits[VALIDATION], "y_terminated")
    p = make_prior_model().fit(x, y).predict_proba(xv)[:, 1]
    assert np.allclose(p, y.mean())


def test_feature_order_does_not_matter(fitted_logreg, splits):
    x, _ = xy(splits[VALIDATION], "y_terminated")
    shuffled = x[list(reversed(ALL_FEATURES))]
    np.testing.assert_allclose(
        fitted_logreg.predict_proba(x), fitted_logreg.predict_proba(shuffled)
    )


def test_run_baselines_never_uses_the_test_period(table):
    """Corrupt every test-period row: CV, selection and validation results must not change."""
    is_test = table["first_submit_date"] >= pd.Timestamp(CFG.split.test[0])
    assert is_test.sum() > 50
    corrupted = table.copy()
    corrupted.loc[is_test, "y_terminated"] = 1 - corrupted.loc[is_test, "y_terminated"]
    corrupted.loc[is_test, "eligibility_criteria"] = "garbage future text"
    corrupted.loc[is_test, "masking"] = "FUTURE_CATEGORY"

    a, b = run_baselines(table, CFG), run_baselines(corrupted, CFG)
    assert a["selected"] == b["selected"]
    for name in a["cv"]:
        pd.testing.assert_frame_equal(a["cv"][name], b["cv"][name])
    for name in a["validation"]:
        assert a["validation"][name]["roc_auc"] == b["validation"][name]["roc_auc"]
        assert a["validation"][name]["brier"] == b["validation"][name]["brier"]


def test_run_baselines_reports_cv_and_validation(table):
    result = run_baselines(table, CFG)
    assert set(result["validation"]) == {"prior", result["selected"]}
    assert result["selected"].startswith("logreg_C=")
    assert len(result["cv"]["prior"]) == len(CFG.split.cv_validation_years)
    best = result["validation"][result["selected"]]
    assert best["roc_auc"] > result["validation"]["prior"]["roc_auc"]
    lo, hi = best["ci95"]["roc_auc"]
    assert lo <= best["roc_auc"] <= hi
    assert TEST not in result
