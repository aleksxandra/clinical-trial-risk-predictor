import json

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from ctrp.cli import app
from ctrp.modeling.final import evaluate_on_test, select_and_calibrate
from tests.fast_config import fast_config, write_fast_config
from tests.synthetic import make_feature_table

runner = CliRunner()


@pytest.fixture(scope="module")
def table():
    return make_feature_table(n=1500, seed=6, signal=True)


def test_selection_never_uses_test_period(table, tmp_path):
    cfg = fast_config(tmp_path)
    is_test = table["first_submit_date"] >= pd.Timestamp(cfg.split.test[0])
    corrupted = table.copy()
    corrupted.loc[is_test, "y_terminated"] = 1 - corrupted.loc[is_test, "y_terminated"]
    corrupted.loc[is_test, "eligibility_criteria"] = "garbage"
    a, b = select_and_calibrate(table, cfg), select_and_calibrate(corrupted, cfg)
    assert a["family"] == b["family"] and a["calibration_method"] == b["calibration_method"]
    assert a["cv"] == b["cv"]
    assert a["calibration_oof"] == b["calibration_oof"]


def test_evaluate_on_test_reports_all_models_with_ci(table, tmp_path):
    cfg = fast_config(tmp_path)
    sel = select_and_calibrate(table, cfg)
    res = evaluate_on_test(table, sel, cfg)
    assert set(res["metrics"]) == {"final", "uncalibrated", "logreg", "prior"}
    n_test = int((table["first_submit_date"] >= pd.Timestamp(cfg.split.test[0])).sum())
    assert res["n_test"] == n_test
    for m in res["metrics"].values():
        lo, hi = m["ci95"]["pr_auc"]
        assert lo <= m["pr_auc"] <= hi
        assert 0 <= m["precision_at_10pct"] <= 1
    assert res["metrics"]["final"]["roc_auc"] > 0.65


def test_cli_final_writes_report_and_figures_and_refuses_second_run(table, tmp_path):
    features = tmp_path / "processed"
    features.mkdir()
    table.to_parquet(features / "features_2026-01-01.parquet", index=False)
    args = [
        "final",
        "--snapshot-date",
        "2026-01-01",
        "--config",
        str(write_fast_config(tmp_path)),
        "--features-dir",
        str(features),
        "--out-dir",
        str(tmp_path / "models"),
        "--assets-dir",
        str(tmp_path / "assets"),
    ]
    first = runner.invoke(app, args)
    assert first.exit_code == 0, first.output
    report = json.loads((tmp_path / "models" / "final_2026-01-01.json").read_text())
    assert report["family"] in {"lgbm", "logreg"} and "test" in report
    for name in ("roc_test.png", "pr_test.png", "calibration_test.png"):
        assert (tmp_path / "assets" / name).stat().st_size > 10_000

    preds = pd.read_parquet(tmp_path / "models" / "final_2026-01-01_test_predictions.parquet")
    assert len(preds) == report["n_test"]
    redraw = runner.invoke(
        app,
        [
            "plots",
            "--snapshot-date",
            "2026-01-01",
            "--config",
            str(write_fast_config(tmp_path)),
            "--out-dir",
            str(tmp_path / "models"),
            "--assets-dir",
            str(tmp_path / "redrawn"),
        ],
    )
    assert redraw.exit_code == 0, redraw.output
    assert (tmp_path / "redrawn" / "calibration_test.png").exists()

    second = runner.invoke(app, args)
    assert second.exit_code == 1 and "already used" in second.output
    no_reason = runner.invoke(app, [*args, "--force"])
    assert no_reason.exit_code == 1 and "requires --reason" in no_reason.output
    assert np.isfinite(report["test"]["final"]["brier"])
    assert report["evaluation_round"] == 1 and report["previous_rounds"] == []

    rerun = runner.invoke(app, [*args, "--force", "--reason", "leakage audit"])
    assert rerun.exit_code == 0, rerun.output
    models = tmp_path / "models"
    new = json.loads((models / "final_2026-01-01.json").read_text())
    archived = json.loads((models / "final_2026-01-01.round1.json").read_text())
    assert archived == report
    assert new["evaluation_round"] == 2 and new["reason"] == "leakage audit"
    assert new["previous_rounds"][0]["round"] == 1
    assert new["previous_rounds"][0]["test_final"] == report["test"]["final"]
