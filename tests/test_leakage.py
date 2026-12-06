"""Guards against data leakage. If one of these fails, do not "fix" the test - fix the data flow."""

import numpy as np
import pandas as pd
import pytest

from ctrp.config import load_config
from ctrp.data.parse import FORBIDDEN_API_FIELDS, LABEL_TIMING_COLUMNS, PARSED_COLUMNS
from ctrp.features.build import META_COLUMNS, build_feature_table, build_history_table
from ctrp.features.historical import HISTORY_FEATURES
from ctrp.features.preprocess import build_preprocessor
from ctrp.features.registry import (
    ALL_FEATURES,
    FORBIDDEN_FEATURES,
    LeakageError,
    check_feature_columns,
)
from tests.synthetic import make_synthetic_cohort, make_timings

CFG = load_config("configs/default.yaml")


def features_for(cohort: pd.DataFrame, timings: pd.DataFrame) -> pd.DataFrame:
    history = build_history_table(cohort, timings, CFG.target)
    table = build_feature_table(cohort.assign(y_terminated=0), history, CFG.target)
    return table.set_index("nct_id")


# ---- registry ---------------------------------------------------------------------------
def test_whitelist_and_forbidden_list_are_disjoint():
    assert not set(ALL_FEATURES) & FORBIDDEN_FEATURES


def test_forbidden_list_covers_api_fields_label_timing_and_label():
    assert set(FORBIDDEN_API_FIELDS) <= FORBIDDEN_FEATURES
    assert set(LABEL_TIMING_COLUMNS) <= FORBIDDEN_FEATURES
    assert {"overall_status", "y_terminated", "start_date", "first_submit_date"} <= (
        FORBIDDEN_FEATURES
    )
    assert {"n_primary_outcomes", "n_secondary_outcomes"} <= FORBIDDEN_FEATURES


def test_label_timing_never_part_of_parsed_feature_source():
    assert not (set(LABEL_TIMING_COLUMNS) - {"nct_id"}) & set(PARSED_COLUMNS)


@pytest.mark.parametrize(
    "column",
    [
        "overall_status",
        "start_date",
        "outcome_known_date",
        "enrollment_count",
        "n_locations",
        "is_fda_regulated_drug",
        "n_secondary_outcomes",
        "some_new_feature",
    ],
)
def test_check_feature_columns_rejects_bad_columns(column):
    with pytest.raises(LeakageError):
        check_feature_columns([*ALL_FEATURES, column])


def test_feature_table_has_exactly_registered_columns(synthetic_cohort):
    table = features_for(synthetic_cohort, make_timings(synthetic_cohort))
    feature_cols = [c for c in table.columns if c not in META_COLUMNS + ["y_terminated"]]
    assert feature_cols == ALL_FEATURES
    check_feature_columns(feature_cols)


# ---- future invariance --------------------------------------------------------------------
@pytest.mark.parametrize("cutoff", ["2008-06-01", "2011-01-01", "2014-01-01"])
def test_features_of_past_trials_ignore_any_change_in_the_future(cutoff):
    """Rewrite everything that happens at/after T; features of trials registered before T
    must be bit-for-bit identical."""
    t = pd.Timestamp(cutoff)
    cohort = make_synthetic_cohort(n=400, seed=3)
    timings = make_timings(cohort, seed=3)
    before = features_for(cohort, timings)

    rng = np.random.default_rng(99)
    future_cohort = cohort.copy()
    future_timings = timings.copy()
    # (a) flip outcomes of every trial whose outcome became known at/after T
    resolved_later = future_timings["outcome_known_date"] >= t
    future_cohort.loc[resolved_later.to_numpy(), "overall_status"] = rng.choice(
        ["COMPLETED", "TERMINATED"], resolved_later.sum()
    )
    # (b) rewrite every trial registered at/after T (new text, sponsor, design)
    registered_later = future_cohort["first_submit_date"] >= t
    future_cohort.loc[registered_later, "sponsor_name"] = "Acme Inc."
    future_cohort.loc[registered_later, "eligibility_criteria"] = "completely different text"
    future_cohort.loc[registered_later, "phase"] = "PHASE3"
    # (c) add brand-new future trials of existing sponsors with instant outcomes
    extra = make_synthetic_cohort(n=50, seed=7).assign(
        nct_id=lambda d: "NEW" + d["nct_id"], first_submit_date=t + pd.Timedelta(days=1)
    )
    extra_timings = pd.DataFrame(
        {"nct_id": extra["nct_id"], "outcome_known_date": t + pd.Timedelta(days=2)}
    )
    after = features_for(
        pd.concat([future_cohort, extra], ignore_index=True),
        pd.concat([future_timings, extra_timings], ignore_index=True),
    )

    past_ids = cohort.loc[cohort["first_submit_date"] < t, "nct_id"]
    assert len(past_ids) > 20
    pd.testing.assert_frame_equal(
        before.loc[past_ids].drop(columns="y_terminated"),
        after.loc[past_ids].drop(columns="y_terminated"),
    )


def test_history_features_do_change_when_past_outcomes_change():
    """Sanity check that the invariance test above is not vacuous."""
    cohort = make_synthetic_cohort(n=400, seed=3)
    timings = make_timings(cohort, seed=3)
    base = features_for(cohort, timings)
    flipped = cohort.assign(
        overall_status=cohort["overall_status"].map(
            {"COMPLETED": "TERMINATED", "TERMINATED": "COMPLETED", "WITHDRAWN": "COMPLETED"}
        )
    )
    changed = features_for(flipped, timings)
    assert not base[HISTORY_FEATURES].equals(changed[HISTORY_FEATURES])


# ---- fitted transformers see training data only ---------------------------------------------
def _split(table: pd.DataFrame):
    train = table[table["first_submit_date"] < pd.Timestamp("2012-01-01")]
    test = table[table["first_submit_date"] >= pd.Timestamp("2012-01-01")]
    return train, test


def test_tfidf_vocabulary_and_categories_come_from_train_only(synthetic_cohort):
    table = features_for(synthetic_cohort, make_timings(synthetic_cohort)).reset_index()
    train, test = _split(table)
    test = test.copy()
    test["eligibility_criteria"] = test["eligibility_criteria"] + " zzfuturetoken"
    test["phase"] = "PHASE4_UNSEEN"

    pre = build_preprocessor(text_svd_components=5, tfidf_min_df=1, min_category_frequency=1)
    pre.fit(train[ALL_FEATURES])
    vocab = pre.named_transformers_["text"].vectorizer_.vocabulary_
    assert "zzfuturetoken" not in vocab
    phase_categories = pre.named_transformers_["cat"].categories_[0]
    assert "PHASE4_UNSEEN" not in phase_categories
    # unseen values do not crash; an unseen phase activates no phase column
    out = pd.DataFrame(pre.transform(test[ALL_FEATURES]), columns=pre.get_feature_names_out())
    assert len(out) == len(test)
    assert (out.filter(like="cat__phase_") == 0).all().all()


def test_fitted_preprocessor_is_independent_of_test_rows(synthetic_cohort):
    table = features_for(synthetic_cohort, make_timings(synthetic_cohort)).reset_index()
    train, test = _split(table)
    altered_test = test.assign(eligibility_criteria="entirely different future text")

    def fit_transform_train(_test):
        pre = build_preprocessor(text_svd_components=5, tfidf_min_df=1, min_category_frequency=1)
        pre.fit(train[ALL_FEATURES])  # the test frame is deliberately unused
        return pre.transform(train[ALL_FEATURES])

    np.testing.assert_array_equal(fit_transform_train(test), fit_transform_train(altered_test))


def test_preprocessor_output_names_contain_no_forbidden_columns(synthetic_cohort):
    table = features_for(synthetic_cohort, make_timings(synthetic_cohort)).reset_index()
    pre = build_preprocessor(text_svd_components=5, tfidf_min_df=1, min_category_frequency=1)
    pre.fit(table[ALL_FEATURES])
    names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
    assert not set(names) & FORBIDDEN_FEATURES
    assert any(n.startswith("elig_svd_") for n in names)
