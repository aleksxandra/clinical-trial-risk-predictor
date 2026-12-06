import numpy as np
import pandas as pd
import pytest

from ctrp.features.historical import normalize_sponsor, sponsor_history_features

D = pd.Timestamp


def hist(rows):
    return pd.DataFrame(
        rows, columns=["nct_id", "sponsor_name", "first_submit_date", "outcome_known_date", "label"]
    )


def focal(rows):
    return pd.DataFrame(rows, columns=["nct_id", "sponsor_name", "first_submit_date"])


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Pfizer Inc.", "pfizer"),
        ("PFIZER", "pfizer"),
        ("Novartis Pharmaceuticals Corporation", "novartis pharmaceuticals"),
        ("Hoffmann-La Roche", "hoffmann la roche"),
        ("Bayer AG", "bayer"),
        ("AG", "ag"),  # never reduced to an empty name
        (None, None),
        ("  ", None),
    ],
)
def test_normalize_sponsor(raw, expected):
    assert normalize_sponsor(raw) == expected


def test_counts_only_trials_registered_and_resolved_before_t0():
    h = hist(
        [
            ("A1", "Acme Inc.", D("2008-01-01"), D("2009-01-01"), 1),  # counted
            ("A2", "ACME", D("2008-06-01"), D("2009-06-01"), 0),  # counted (same sponsor key)
            ("A3", "Acme", D("2009-01-01"), D("2012-01-01"), 1),  # resolved after t0
            ("A4", "Acme", D("2010-06-01"), D("2010-07-01"), 1),  # registered after t0
            ("B1", "Other", D("2005-01-01"), D("2006-01-01"), 1),  # other sponsor
        ]
    )
    out = sponsor_history_features(focal([("F", "Acme Inc", D("2010-01-01"))]), h, smoothing=0)
    assert out.loc[0, "sponsor_n_prior_resolved"] == 2
    assert out.loc[0, "sponsor_n_prior_terminated"] == 1
    assert out.loc[0, "sponsor_term_rate_smoothed"] == pytest.approx(0.5)


def test_event_on_t0_is_not_counted():
    h = hist([("A1", "Acme", D("2008-01-01"), D("2010-01-01"), 1)])
    out = sponsor_history_features(focal([("F", "Acme", D("2010-01-01"))]), h)
    assert out.loc[0, "sponsor_n_prior_resolved"] == 0


def test_trial_never_counts_in_its_own_history_even_with_inconsistent_dates():
    # outcome date before registration date (data error) must still not leak its own label
    h = hist([("F", "Acme", D("2010-01-01"), D("2009-01-01"), 1)])
    out = sponsor_history_features(focal([("F", "Acme", D("2010-01-01"))]), h)
    assert out.loc[0, "sponsor_n_prior_resolved"] == 0


def test_new_sponsor_gets_point_in_time_global_prior():
    h = hist(
        [
            ("X1", "S1", D("2005-01-01"), D("2006-01-01"), 1),
            ("X2", "S2", D("2005-01-01"), D("2006-01-01"), 0),
            ("X3", "S3", D("2005-01-01"), D("2006-01-01"), 0),
            ("X4", "S4", D("2005-01-01"), D("2015-01-01"), 1),  # resolved after t0
        ]
    )
    out = sponsor_history_features(focal([("F", "Brand New", D("2010-01-01"))]), h)
    # global prior = (1 + 1) / (3 + 2) using only the 3 events resolved before t0
    assert out.loc[0, "sponsor_term_rate_smoothed"] == pytest.approx(2 / 5)


def test_missing_sponsor_name_and_empty_history():
    out = sponsor_history_features(focal([("F", None, D("2010-01-01"))]), hist([]))
    assert out.loc[0, "sponsor_n_prior_resolved"] == 0
    assert out.loc[0, "sponsor_term_rate_smoothed"] == pytest.approx(0.5)


def test_smoothing_shrinks_towards_prior():
    h = hist([(f"A{i}", "Acme", D("2005-01-01"), D("2006-01-01"), 1) for i in range(2)])
    f = focal([("F", "Acme", D("2010-01-01"))])
    raw = sponsor_history_features(f, h, smoothing=0).loc[0, "sponsor_term_rate_smoothed"]
    shrunk = sponsor_history_features(f, h, smoothing=10).loc[0, "sponsor_term_rate_smoothed"]
    assert raw == 1.0 and shrunk < raw


def test_preserves_focal_index_and_ignores_incomplete_history_rows():
    h = hist(
        [
            ("A1", "Acme", D("2005-01-01"), pd.NaT, 1),
            ("A2", "Acme", D("2005-01-01"), D("2006-01-01"), np.nan),
        ]
    )
    f = focal([("F", "Acme", D("2010-01-01"))]).set_axis([42])
    out = sponsor_history_features(f, h)
    assert list(out.index) == [42] and out.loc[42, "sponsor_n_prior_resolved"] == 0
