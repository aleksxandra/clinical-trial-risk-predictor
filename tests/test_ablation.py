import numpy as np
import pandas as pd
import pytest

from ctrp.features.preprocess import build_preprocessor
from ctrp.features.registry import ALL_FEATURES
from ctrp.features.text import TEXT_COLUMN, TEXT_STAT_FEATURES
from ctrp.modeling.ablation import VARIANTS, paired_bootstrap_delta, run_ablation
from ctrp.modeling.pipeline import make_logistic_model
from ctrp.modeling.split import TRAIN, VALIDATION, split_table
from ctrp.modeling.train import xy
from tests.fast_config import fast_config
from tests.synthetic import make_feature_table


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    return fast_config(tmp_path_factory.mktemp("cfg"))


@pytest.fixture(scope="module")
def table():
    return make_feature_table(n=1500, seed=10, signal=True)


def test_preprocessor_exclude_removes_columns_and_text_block(table):
    x = table[ALL_FEATURES]
    pre = build_preprocessor(
        text_svd_components=3, tfidf_min_df=1, exclude=frozenset({TEXT_COLUMN, "masking"})
    ).fit(x)
    names = list(pre.get_feature_names_out())
    assert not any(n.startswith("text__") for n in names)
    assert not any(n.startswith("cat__masking_") for n in names)
    assert any(n.startswith("cat__phase_") for n in names)


def test_excluded_features_have_no_influence(table, cfg):
    s = split_table(table, cfg.split)
    x, y = xy(s[TRAIN], "y_terminated")
    xv, _ = xy(s[VALIDATION], "y_terminated")
    model = make_logistic_model(cfg, c=1.0, exclude=VARIANTS["no_text"]).fit(x, y)
    changed = xv.assign(
        **{TEXT_COLUMN: "anything else"}, **dict.fromkeys(TEXT_STAT_FEATURES, 999.0)
    )
    np.testing.assert_array_equal(model.predict_proba(xv), model.predict_proba(changed))


def test_variants_only_reference_registered_features():
    for exclude in VARIANTS.values():
        assert exclude <= set(ALL_FEATURES)
    assert VARIANTS["full"] == frozenset()


def test_paired_bootstrap_delta():
    rng = np.random.default_rng(0)
    y = (rng.random(3000) < 0.2).astype(int)
    weak = rng.random(3000) + 0.2 * y
    strong = rng.random(3000) + 1.0 * y
    same = paired_bootstrap_delta(y, weak, weak, n_samples=100, seed=0)
    assert same["roc_auc"] == (0.0, 0.0, 0.0)
    better = paired_bootstrap_delta(y, weak, strong, n_samples=100, seed=0)
    assert better["pr_auc"][1] > 0 and better["roc_auc"][1] > 0


def test_run_ablation_detects_removal_of_the_signal(table, cfg):
    variants = {"full": frozenset(), "no_masking": frozenset({"masking"})}
    train = split_table(table, cfg.split)[TRAIN]
    result = run_ablation(train, cfg, c=1.0, variants=variants)
    summary = result["summary"].set_index("variant")
    assert np.isnan(summary.loc["full"].get("delta_roc_auc", np.nan))
    assert summary.loc["no_masking", "delta_roc_auc_hi"] < 0  # significantly worse
    per_fold = result["per_fold"]
    assert len(per_fold) == len(variants) * len(cfg.split.cv_validation_years)
    assert isinstance(per_fold, pd.DataFrame)
