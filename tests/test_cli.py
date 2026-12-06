import json
from pathlib import Path

import httpx
import respx
from typer.testing import CliRunner

from ctrp.cli import app
from ctrp.config import load_config
from ctrp.data.client import BASE_URL, ClinicalTrialsClient
from ctrp.data.estimate import counts_by_start_year

FIXTURES = Path(__file__).parent / "fixtures"
URL = f"{BASE_URL}/studies"
runner = CliRunner()


def fixture_studies():
    return [json.loads(p.read_text()) for p in sorted(FIXTURES.glob("*.json"))]


@respx.mock
def test_fetch_sample_downloads_one_page_and_reports_summary(tmp_path):
    route = respx.get(URL).mock(
        return_value=httpx.Response(
            200,
            json={"studies": fixture_studies(), "nextPageToken": "more", "totalCount": 999},
        )
    )
    result = runner.invoke(
        app,
        ["fetch", "--sample", "3", "--raw-dir", str(tmp_path), "--snapshot-date", "2026-01-01"],
    )
    assert result.exit_code == 0, result.output
    assert route.call_count == 1  # --sample stops after one page despite nextPageToken
    params = route.calls[0].request.url.params
    assert params["pageSize"] == "3"
    assert "Locations" not in params["fields"] and "ConditionBrowseModule" in params["fields"]
    assert "3 pass the cohort rules" in result.output
    assert "y_terminated positive rate: 66.7%" in result.output
    assert list(tmp_path.glob("2026-01-01/*/page_0001.json"))


@respx.mock
def test_fetch_sample_is_cached_second_run_makes_no_requests(tmp_path):
    route = respx.get(URL).mock(
        return_value=httpx.Response(200, json={"studies": fixture_studies(), "totalCount": 3})
    )
    args = ["fetch", "--sample", "3", "--raw-dir", str(tmp_path), "--snapshot-date", "2026-01-01"]
    assert runner.invoke(app, args).exit_code == 0
    assert runner.invoke(app, args).exit_code == 0
    assert route.call_count == 1


def test_fetch_rejects_sample_above_page_limit():
    assert runner.invoke(app, ["fetch", "--sample", "5000"]).exit_code != 0


@respx.mock
def test_counts_by_start_year_computes_rates_and_censoring_share(tmp_path):
    cfg = load_config("configs/default.yaml")

    def reply(request):
        q = request.url.params
        status = q.get("filter.overallStatus")
        counts = {None: 100, "COMPLETED": 60, "TERMINATED": 15, "WITHDRAWN": 5, "UNKNOWN": 10}
        return httpx.Response(200, json={"studies": [], "totalCount": counts[status]})

    respx.get(URL).mock(side_effect=reply)
    client = ClinicalTrialsClient(str(tmp_path), rate_per_minute=60000, sleep=lambda s: None)
    df = counts_by_start_year(client, cfg)
    assert len(df) == 14 and df["start_year"].min() == 2005 and df["start_year"].max() == 2018
    first = df.iloc[0]
    assert first["other_unfinished"] == 10
    assert first["n_final"] == 80
    assert first["pct_terminated_or_withdrawn"] == 25.0
    assert first["pct_unfinished_of_all"] == 10.0


@respx.mock
def test_build_writes_feature_table_from_cached_snapshot(tmp_path):
    import pandas as pd

    from ctrp.features.registry import ALL_FEATURES

    respx.get(URL).mock(
        return_value=httpx.Response(200, json={"studies": fixture_studies(), "totalCount": 3})
    )
    raw, out = tmp_path / "raw", tmp_path / "processed"
    common = ["--raw-dir", str(raw), "--snapshot-date", "2026-01-01"]
    assert runner.invoke(app, ["fetch", *common]).exit_code == 0
    result = runner.invoke(app, ["build", *common, "--out-dir", str(out)])
    assert result.exit_code == 0, result.output
    table = pd.read_parquet(out / "features_2026-01-01.parquet")
    assert list(table.columns) == ["nct_id", "first_submit_date", "y_terminated", *ALL_FEATURES]
    # all three fixtures are prospective registrations of 2013 starts
    assert set(table["nct_id"]) == {"NCT01809964", "NCT01765114", "NCT01455922"}


def test_build_without_snapshot_fails_clearly(tmp_path):
    result = runner.invoke(
        app, ["build", "--raw-dir", str(tmp_path), "--snapshot-date", "2026-01-01"]
    )
    assert result.exit_code != 0
    assert isinstance(result.exception, FileNotFoundError)
