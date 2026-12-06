import numpy as np
import pandas as pd

from ctrp.features.structured import (
    CATEGORICAL_FEATURES,
    INTERVENTION_FEATURES,
    MISSING,
    STRUCTURED_NUMERIC_FEATURES,
    build_structured_features,
    therapeutic_areas,
)


def test_output_columns_and_index(parsed_fixtures):
    out = build_structured_features(parsed_fixtures)
    assert list(out.columns) == CATEGORICAL_FEATURES + STRUCTURED_NUMERIC_FEATURES
    assert out.index.equals(parsed_fixtures.index)


def test_real_record_values(parsed_fixtures):
    out = build_structured_features(parsed_fixtures).set_index(parsed_fixtures["nct_id"])
    term = out.loc["NCT01765114"]
    assert term["phase"] == "PHASE2" and term["masking"] == "NONE"
    assert term["itype_drug"] == 1.0 and term["itype_device"] == 0.0
    assert term["ta_infectious"] == 1.0 and term["ta_none"] == 0.0
    assert term["has_dmc"] == 0.0
    assert term["age_span_years"] == 47.0 and term["has_upper_age_limit"] == 1.0
    assert np.isnan(out.loc["NCT01455922", "has_dmc"])  # missing oversight module -> NaN


def test_missing_categoricals_become_explicit_category(synthetic_cohort):
    out = build_structured_features(synthetic_cohort)
    assert (out["allocation"] == MISSING).any()
    assert out[CATEGORICAL_FEATURES].notna().all().all()


def test_no_upper_age_limit_is_flagged():
    df = pd.DataFrame(
        {
            "min_age_years": [18.0],
            "max_age_years": [np.nan],
        }
    )
    row = _minimal_row(df)
    out = build_structured_features(row)
    assert out.loc[0, "has_upper_age_limit"] == 0.0 and np.isnan(out.loc[0, "age_span_years"])


def test_therapeutic_area_mapping():
    assert therapeutic_areas(["Breast Neoplasms"], ["Neoplasms", "Skin Diseases"]) == {"oncology"}
    assert therapeutic_areas(
        ["Asthma"], ["Respiratory Tract Diseases", "Immune System Diseases"]
    ) == {
        "respiratory",
        "immune",
    }
    assert therapeutic_areas([], None) == set()


def test_features_are_row_wise_independent(synthetic_cohort):
    """Dropping other rows must not change a row's features (no cross-row statistics)."""
    full = build_structured_features(synthetic_cohort)
    subset = build_structured_features(synthetic_cohort.iloc[:10])
    pd.testing.assert_frame_equal(full.iloc[:10], subset)


def test_intervention_multi_hot(synthetic_cohort):
    out = build_structured_features(synthetic_cohort)
    assert set(np.unique(out[INTERVENTION_FEATURES].to_numpy())) <= {0.0, 1.0}
    assert (out[INTERVENTION_FEATURES].sum(axis=1) >= 1).all()


def _minimal_row(extra: pd.DataFrame) -> pd.DataFrame:
    base = {
        "phase": "PHASE2",
        "allocation": None,
        "intervention_model": None,
        "primary_purpose": None,
        "masking": None,
        "sponsor_class": None,
        "sex": None,
        "n_masked_roles": 0,
        "n_arms": 0,
        "n_interventions": 0,
        "n_collaborators": 0,
        "n_conditions": 0,
        "keywords": [[]],
        "n_primary_outcomes": 0,
        "n_secondary_outcomes": 0,
        "has_placebo_arm": False,
        "has_active_comparator_arm": False,
        "has_dmc": None,
        "healthy_volunteers": None,
        "intervention_types": [[]],
        "mesh_terms": [[]],
        "mesh_ancestors": [[]],
    }
    df = pd.DataFrame(base, index=[0])
    for col in extra:
        df[col] = extra[col].to_numpy()
    return df
