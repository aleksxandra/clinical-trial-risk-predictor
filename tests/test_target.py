import datetime as dt
from pathlib import Path

import pandas as pd
import pytest

from ctrp.config import load_config
from ctrp.labeling.cohort import advanced_filter, cohort_query, select_cohort
from ctrp.labeling.target import add_target, make_target

CFG = load_config("configs/default.yaml")


def row(nct, status="COMPLETED", phase="PHASE3", start="2012-06-01", submit="2012-01-01"):
    return {
        "nct_id": nct,
        "overall_status": status,
        "phase": phase,
        "start_date": pd.Timestamp(start) if start else pd.NaT,
        "first_submit_date": pd.Timestamp(submit) if submit else pd.NaT,
    }


# ---- target -----------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("status", "expected"),
    [("COMPLETED", 0), ("TERMINATED", 1), ("WITHDRAWN", 1)],
)
def test_final_statuses_map_to_label(status, expected):
    label = make_target(pd.Series([status]), CFG.target)
    assert label.iloc[0] == expected


@pytest.mark.parametrize(
    "status",
    ["RECRUITING", "UNKNOWN", "ACTIVE_NOT_RECRUITING", "SUSPENDED", "NOT_YET_RECRUITING", None],
)
def test_non_final_statuses_get_na_not_zero(status):
    assert pd.isna(make_target(pd.Series([status]), CFG.target).iloc[0])


def test_target_dtype_is_nullable_int_and_preserves_index():
    s = pd.Series(["COMPLETED", "TERMINATED"], index=[10, 20])
    label = make_target(s, CFG.target)
    assert str(label.dtype) == "Int8" and list(label.index) == [10, 20]


def test_add_target_does_not_mutate_input():
    df = pd.DataFrame([row("NCT1")])
    out = add_target(df, CFG.target)
    assert "y_terminated" not in df.columns and "y_terminated" in out.columns


# ---- cohort selection -------------------------------------------------------------------
def test_select_cohort_filters_phase_status_and_dates():
    df = pd.DataFrame(
        [
            row("NCT_ok_p2", phase="PHASE2"),
            row("NCT_ok_p23", phase="PHASE2_3", status="TERMINATED"),
            row("NCT_phase1", phase="PHASE1|PHASE2"),
            row("NCT_phase_none", phase=None),
            row("NCT_recruiting", status="RECRUITING"),
            row("NCT_unknown", status="UNKNOWN"),
            row("NCT_no_start", start=None),
            row("NCT_no_submit", submit=None),
            row("NCT_too_early", start="2004-12-31"),
            row("NCT_too_late", start="2019-01-01"),
        ]
    )
    out = select_cohort(df, CFG)
    assert sorted(out["nct_id"]) == ["NCT_ok_p2", "NCT_ok_p23"]
    assert out.set_index("nct_id").loc["NCT_ok_p23", "y_terminated"] == 1


def test_select_cohort_window_boundaries_are_inclusive():
    df = pd.DataFrame(
        [
            row("A", start="2005-01-01", submit="2004-12-01"),
            row("B", start="2018-12-31", submit="2018-12-01"),
        ]
    )
    assert sorted(select_cohort(df, CFG)["nct_id"]) == ["A", "B"]


def test_select_cohort_keeps_only_prospective_registrations():
    df = pd.DataFrame(
        [
            row("before_start", start="2012-06-01", submit="2011-01-15"),
            row("same_day", start="2012-06-01", submit="2012-06-01"),
            row("exactly_1m_after", start="2012-06-01", submit="2012-07-01"),
            row("1m_1d_after", start="2012-06-01", submit="2012-07-02"),
            row("years_after", start="2010-01-01", submit="2015-03-01"),
        ]
    )
    assert sorted(select_cohort(df, CFG)["nct_id"]) == [
        "before_start",
        "exactly_1m_after",
        "same_day",
    ]


def test_registration_lag_is_configurable(tmp_path):
    text = Path("configs/default.yaml").read_text()
    path = tmp_path / "c.yaml"
    path.write_text(
        text.replace("max_registration_lag_months: 1", "max_registration_lag_months: 0")
    )
    cfg0 = load_config(path)
    df = pd.DataFrame([row("A", start="2012-06-01", submit="2012-06-02")])
    assert len(select_cohort(df, cfg0)) == 0
    assert len(select_cohort(df, CFG)) == 1


def test_select_cohort_drops_duplicate_nct_ids():
    df = pd.DataFrame([row("A"), row("A")])
    assert len(select_cohort(df, CFG)) == 1


def test_select_cohort_on_empty_input():
    empty = pd.DataFrame(columns=list(row("X")))
    assert len(select_cohort(empty, CFG)) == 0


# ---- query construction -----------------------------------------------------------------
def test_advanced_filter_contains_all_cohort_rules():
    q = advanced_filter(CFG, dt.date(2005, 1, 1), dt.date(2018, 12, 31))
    assert "AREA[Phase](PHASE2 OR PHASE3)" in q
    assert "NOT AREA[Phase]PHASE1" in q
    assert "AREA[StudyType]INTERVENTIONAL" in q
    assert "RANGE[2005-01-01,2018-12-31]" in q


def test_cohort_query_uses_final_statuses_by_default_and_allows_override():
    assert cohort_query(CFG)["filter.overallStatus"] == "COMPLETED|TERMINATED|WITHDRAWN"
    assert cohort_query(CFG, statuses=("UNKNOWN",))["filter.overallStatus"] == "UNKNOWN"


# ---- config -----------------------------------------------------------------------------
def test_default_config_values():
    assert CFG.cohort.max_registration_lag_months == 1
    assert CFG.cohort.start_date_min == dt.date(2005, 1, 1)
    assert CFG.cohort.start_date_max == dt.date(2018, 12, 31)
    assert set(CFG.target.positive_statuses) == {"TERMINATED", "WITHDRAWN"}
    assert "Locations" not in " ".join(CFG.api.fields)


def test_config_rejects_overlapping_target_statuses(tmp_path):
    text = Path("configs/default.yaml").read_text()
    text = text.replace(
        "negative_statuses: [COMPLETED]", "negative_statuses: [COMPLETED, TERMINATED]"
    )
    bad = tmp_path / "bad.yaml"
    bad.write_text(text)
    with pytest.raises(ValueError, match="both positive and negative"):
        load_config(bad)


def test_split_periods_from_config():
    periods = CFG.split.periods()
    assert periods["train"] == (dt.date(2005, 1, 1), dt.date(2013, 12, 31))
    assert periods["validation"] == (dt.date(2015, 1, 1), dt.date(2015, 12, 31))
    assert periods["test"][0] == dt.date(2017, 1, 1)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("validation: [2015-01-01, 2015-12-31]", "validation: [2013-06-01, 2015-12-31]"),
        ("test: [2017-01-01, 2019-12-31]", "test: [2017-01-01, 2016-12-31]"),
    ],
)
def test_config_rejects_overlapping_or_inverted_split(tmp_path, old, new):
    path = tmp_path / "c.yaml"
    path.write_text(Path("configs/default.yaml").read_text().replace(old, new))
    with pytest.raises(ValueError):
        load_config(path)
