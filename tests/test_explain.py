import json

import numpy as np
import pytest
from typer.testing import CliRunner

from ctrp.cli import app
from ctrp.features.registry import ALL_FEATURES
from ctrp.features.text import TEXT_COLUMN
from ctrp.modeling.explain import (
    TEXT_LSA_GROUP,
    global_importance,
    group_contributions,
    linear_contributions,
    standardized_coefficients,
    transformed_to_original,
    tree_contributions,
)
from ctrp.modeling.pipeline import make_lgbm_model, make_logistic_model
from ctrp.modeling.split import TRAIN, VALIDATION, split_table
from ctrp.modeling.train import xy
from tests.fast_config import fast_config, write_fast_config
from tests.synthetic import make_feature_table

LGBM_PARAMS = {
    "num_leaves": 7,
    "min_child_samples": 20,
    "learning_rate": 0.05,
    "n_estimators": 100,
    "colsample_bytree": 0.9,
    "subsample": 0.9,
    "reg_lambda": 1.0,
}


def logit(p):
    return np.log(p / (1 - p))


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    cfg = fast_config(tmp_path_factory.mktemp("cfg"))
    s = split_table(make_feature_table(n=1500, seed=8, signal=True), cfg.split)
    x_tr, y_tr = xy(s[TRAIN], "y_terminated")
    x_va, _ = xy(s[VALIDATION], "y_terminated")
    return {
        "cfg": cfg,
        "x_tr": x_tr,
        "x_va": x_va,
        "logreg": make_logistic_model(cfg, c=1.0).fit(x_tr, y_tr),
        "lgbm": make_lgbm_model(cfg, LGBM_PARAMS).fit(x_tr, y_tr),
    }


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("cat__phase_PHASE2_3", "phase"),
        ("cat__intervention_model_SINGLE_GROUP", "intervention_model"),
        ("cat__sponsor_class_infrequent_sklearn", "sponsor_class"),
        ("num__n_arms", "n_arms"),
        ("num__missingindicator_max_age_years", "max_age_years"),
        ("text__elig_svd_7", TEXT_LSA_GROUP),
    ],
)
def test_transformed_names_map_to_original_features(name, expected):
    assert transformed_to_original([name]) == [expected]


def test_linear_shap_has_local_accuracy(data):
    phi, base = linear_contributions(data["logreg"], data["x_va"], background=data["x_tr"])
    p = data["logreg"].predict_proba(data["x_va"])[:, 1]
    np.testing.assert_allclose(base + phi.sum(axis=1), logit(p), atol=1e-8)


def test_tree_shap_has_local_accuracy(data):
    phi, base = tree_contributions(data["lgbm"], data["x_va"])
    p = data["lgbm"].predict_proba(data["x_va"])[:, 1]
    np.testing.assert_allclose(base + phi.sum(axis=1), logit(p), atol=1e-6)


def test_linear_shap_averages_to_zero_on_background(data):
    phi, _ = linear_contributions(data["logreg"], data["x_tr"], background=data["x_tr"])
    np.testing.assert_allclose(phi.mean(axis=0), 0.0, atol=1e-10)


def test_grouping_preserves_row_totals_and_uses_registered_names(data):
    phi, _ = linear_contributions(data["logreg"], data["x_va"], background=data["x_tr"])
    grouped = group_contributions(phi)
    np.testing.assert_allclose(grouped.sum(axis=1), phi.sum(axis=1))
    assert set(grouped.columns) <= (set(ALL_FEATURES) - {TEXT_COLUMN}) | {TEXT_LSA_GROUP}
    assert TEXT_LSA_GROUP in grouped.columns


def test_injected_signal_is_the_top_feature(data):
    phi, _ = linear_contributions(data["logreg"], data["x_va"], background=data["x_tr"])
    assert global_importance(group_contributions(phi)).index[0] == "masking"
    tree_phi, _ = tree_contributions(data["lgbm"], data["x_va"])
    assert global_importance(group_contributions(tree_phi)).index[0] == "masking"


def test_standardized_coefficients_cover_all_transformed_columns(data):
    coefs = standardized_coefficients(data["logreg"])
    assert len(coefs) == len(data["logreg"].named_steps["pre"].get_feature_names_out())
    assert coefs.index.str.startswith("elig_svd_").sum() == data["cfg"].features.text_svd_components


def test_cli_explain_and_ablation(tmp_path):
    runner = CliRunner()
    table = make_feature_table(n=1500, seed=9, signal=True)
    features = tmp_path / "processed"
    features.mkdir()
    table.to_parquet(features / "features_2026-01-01.parquet", index=False)
    common = [
        "--snapshot-date",
        "2026-01-01",
        "--config",
        str(write_fast_config(tmp_path)),
        "--features-dir",
        str(features),
    ]
    models, assets = str(tmp_path / "models"), str(tmp_path / "assets")
    final = runner.invoke(app, ["final", *common, "--out-dir", models, "--assets-dir", assets])
    assert final.exit_code == 0, final.output

    result = runner.invoke(
        app, ["explain", *common, "--models-dir", models, "--assets-dir", assets]
    )
    assert result.exit_code == 0, result.output
    report = json.loads((tmp_path / "models" / "explain_2026-01-01.json").read_text())
    assert next(iter(report["importance_logreg"])) == "masking"
    for name in ("shap_importance_logreg.png", "coefficients_logreg.png"):
        assert (tmp_path / "assets" / name).stat().st_size > 10_000

    result = runner.invoke(app, ["ablation", *common, "--models-dir", models])
    assert result.exit_code == 0, result.output
    ablation = json.loads((tmp_path / "models" / "ablation_2026-01-01.json").read_text())
    assert [r["variant"] for r in ablation["summary"]][0] == "full"
