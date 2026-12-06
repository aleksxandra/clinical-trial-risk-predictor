import datetime as dt
import json
from pathlib import Path

import pandas as pd
import pytest

from ctrp.data.parse import (
    FORBIDDEN_API_FIELDS,
    LABEL_TIMING_COLUMNS,
    PARSED_COLUMNS,
    end_of_period,
    normalize_phase,
    parse_age_years,
    parse_date,
    parse_label_timing,
    parse_label_timings,
    parse_studies,
    parse_study,
)

FIXTURES = Path(__file__).parent / "fixtures"


def load(prefix: str) -> dict:
    (path,) = FIXTURES.glob(f"{prefix}_*.json")
    return json.loads(path.read_text())


# ---- real records ---------------------------------------------------------------------
def test_completed_record_is_flattened_correctly():
    row = parse_study(load("completed"))
    assert row["nct_id"] == "NCT01809964"
    assert row["overall_status"] == "COMPLETED"
    assert row["phase"] == "PHASE2"
    assert row["allocation"] == "RANDOMIZED"
    assert row["masking"] == "DOUBLE"
    assert row["n_masked_roles"] == 2
    assert row["min_age_years"] == 30.0 and row["max_age_years"] == 60.0
    assert row["start_date"] == dt.date(2013, 3, 1)
    assert row["start_date_precision"] == "month"
    assert isinstance(row["first_submit_date"], dt.date)
    assert row["n_primary_outcomes"] >= 1


def test_terminated_record_keeps_label_source_and_design_fields():
    row = parse_study(load("terminated"))
    assert row["overall_status"] == "TERMINATED"
    assert row["intervention_types"] == ["DRUG"]
    assert row["n_arms"] == 1 and row["n_interventions"] == 1
    assert row["conditions"] == ["Genital Herpes"] and row["n_conditions"] == 1
    assert row["mesh_terms"] == ["Herpes Genitalis"]
    assert "Infections" in row["mesh_ancestors"]
    assert row["has_dmc"] is False
    assert row["eligibility_criteria"].startswith("Inclusion Criteria")


def test_withdrawn_record_with_missing_oversight_module_gives_none():
    study = load("withdrawn")
    assert "oversightModule" not in study["protocolSection"]
    row = parse_study(study)
    assert row["overall_status"] == "WITHDRAWN"
    assert row["has_dmc"] is None and row["is_fda_regulated_drug"] is None


# ---- leakage policy -------------------------------------------------------------------
@pytest.mark.parametrize("prefix", ["completed", "terminated", "withdrawn"])
def test_parsed_output_contains_no_forbidden_fields(prefix):
    row = parse_study(load(prefix))
    assert list(row) == PARSED_COLUMNS
    lowered = {c.replace("_", "").lower() for c in row}
    for forbidden in FORBIDDEN_API_FIELDS:
        assert forbidden.lower() not in lowered
    banned_words = {"enrollment", "locations", "completion", "results", "why", "stopped"}
    for col in row:
        words = set(col.split("_"))
        assert not words & banned_words, col
        assert not col.startswith("last_update")


def test_values_of_forbidden_fields_never_reach_the_output():
    study = load("terminated")
    status = study["protocolSection"]["statusModule"]
    assert status["whyStopped"] == "insufficient patient recruitment"
    dumped = json.dumps(parse_study(study), default=str)
    assert "insufficient patient recruitment" not in dumped
    assert "University Hospital Zurich" not in dumped


# ---- robustness -----------------------------------------------------------------------
def test_minimal_record_does_not_raise():
    row = parse_study({"protocolSection": {"identificationModule": {"nctId": "NCT00000001"}}})
    assert row["nct_id"] == "NCT00000001"
    assert row["phase"] is None and row["start_date"] is None
    assert row["conditions"] == [] and row["n_arms"] == 0 and row["n_masked_roles"] == 0
    assert row["has_placebo_arm"] is False


@pytest.mark.parametrize("record", [{}, {"protocolSection": {}}, {"protocolSection": None}])
def test_record_without_nct_id_is_rejected(record):
    with pytest.raises(ValueError):
        parse_study(record)


def test_null_valued_modules_are_tolerated():
    study = {
        "protocolSection": {
            "identificationModule": {"nctId": "NCT00000002"},
            "designModule": {"designInfo": None},
            "armsInterventionsModule": {"armGroups": None, "interventions": None},
            "eligibilityModule": None,
        },
        "derivedSection": None,
    }
    assert parse_study(study)["n_arms"] == 0


def test_placebo_and_active_comparator_flags():
    study = {
        "protocolSection": {
            "identificationModule": {"nctId": "NCT00000003"},
            "armsInterventionsModule": {
                "armGroups": [{"type": "PLACEBO_COMPARATOR"}, {"type": "EXPERIMENTAL"}]
            },
        }
    }
    row = parse_study(study)
    assert row["has_placebo_arm"] is True and row["has_active_comparator_arm"] is False


# ---- dates ----------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("raw", "expected", "precision"),
    [
        ("2015-03-17", dt.date(2015, 3, 17), "day"),
        ("2015-03", dt.date(2015, 3, 1), "month"),
        ("2015", dt.date(2015, 1, 1), "year"),
        (" 2015-03 ", dt.date(2015, 3, 1), "month"),
    ],
)
def test_parse_date_handles_partial_dates_deterministically(raw, expected, precision):
    assert parse_date(raw) == (expected, precision)


@pytest.mark.parametrize("raw", [None, "", "March 2015", "2015-13", "2015-02-30", "15-03", 2015])
def test_parse_date_invalid_returns_none(raw):
    assert parse_date(raw) == (None, None)


# ---- ages / phases --------------------------------------------------------------------
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("18 Years", 18.0),
        ("1 Year", 1.0),
        ("6 Months", 0.5),
        ("52 Weeks", pytest.approx(364 / 365.25, abs=1e-3)),
        ("N/A", None),
        (None, None),
        ("", None),
        ("old", None),
        ("5 Parsecs", None),
    ],
)
def test_parse_age_years(raw, expected):
    assert parse_age_years(raw) == expected


@pytest.mark.parametrize(
    ("phases", "expected"),
    [
        (["PHASE2"], "PHASE2"),
        (["PHASE3"], "PHASE3"),
        (["PHASE2", "PHASE3"], "PHASE2_3"),
        (["PHASE3", "PHASE2"], "PHASE2_3"),
        (["PHASE1", "PHASE2"], "PHASE1|PHASE2"),
        (None, None),
        ([], None),
    ],
)
def test_normalize_phase(phases, expected):
    assert normalize_phase(phases) == expected


# ---- dataframe ------------------------------------------------------------------------
def test_parse_studies_returns_fixed_schema_dataframe():
    studies = [load("completed"), load("terminated"), load("withdrawn")]
    df = parse_studies(studies)
    assert list(df.columns) == PARSED_COLUMNS
    assert len(df) == 3 and df["nct_id"].is_unique
    assert pd.api.types.is_datetime64_any_dtype(df["first_submit_date"])
    assert pd.api.types.is_datetime64_any_dtype(df["start_date"])


def test_parse_studies_empty_input_keeps_schema():
    assert list(parse_studies([]).columns) == PARSED_COLUMNS


# ---- label timing (separate table, history computation only) ------------------------------
@pytest.mark.parametrize(
    ("value", "precision", "expected"),
    [
        (dt.date(2015, 3, 1), "month", dt.date(2015, 3, 31)),
        (dt.date(2016, 2, 1), "month", dt.date(2016, 2, 29)),
        (dt.date(2015, 12, 1), "month", dt.date(2015, 12, 31)),
        (dt.date(2015, 1, 1), "year", dt.date(2015, 12, 31)),
        (dt.date(2015, 3, 17), "day", dt.date(2015, 3, 17)),
        (None, None, None),
    ],
)
def test_end_of_period_is_conservative(value, precision, expected):
    assert end_of_period(value, precision) == expected


def test_label_timing_uses_completion_date_end_of_month():
    timing = parse_label_timing(load("terminated"))  # completionDate "2014-08"
    assert timing == {"nct_id": "NCT01765114", "outcome_known_date": dt.date(2014, 8, 31)}


def test_label_timing_falls_back_to_last_update():
    study = {
        "protocolSection": {
            "identificationModule": {"nctId": "NCT1"},
            "statusModule": {"lastUpdatePostDateStruct": {"date": "2013-05-07"}},
        }
    }
    assert parse_label_timing(study)["outcome_known_date"] == dt.date(2013, 5, 7)


def test_label_timings_dataframe():
    df = parse_label_timings([load("completed"), load("withdrawn")])
    assert list(df.columns) == LABEL_TIMING_COLUMNS
    assert pd.api.types.is_datetime64_any_dtype(df["outcome_known_date"])
    assert df["outcome_known_date"].notna().all()
