import datetime as dt

import numpy as np
import pandas as pd
import pytest

from ctrp.config import load_config
from ctrp.modeling.split import (
    EXCLUDED,
    GAP,
    TEST,
    TRAIN,
    VALIDATION,
    assign_period,
    expanding_window_folds,
    split_table,
)
from tests.synthetic import make_feature_table

CFG = load_config("configs/default.yaml")


@pytest.mark.parametrize(
    ("date", "expected"),
    [
        ("2004-12-31", EXCLUDED),
        ("2005-01-01", TRAIN),
        ("2013-12-31", TRAIN),
        ("2014-01-01", GAP),
        ("2014-12-31", GAP),
        ("2015-01-01", VALIDATION),
        ("2015-12-31", VALIDATION),
        ("2016-06-30", GAP),
        ("2017-01-01", TEST),
        ("2019-12-31", TEST),
        ("2020-01-01", EXCLUDED),
    ],
)
def test_assign_period_boundaries(date, expected):
    assert assign_period(pd.Series([pd.Timestamp(date)]), CFG.split).iloc[0] == expected


def test_missing_date_is_excluded():
    assert assign_period(pd.Series([pd.NaT]), CFG.split).iloc[0] == EXCLUDED


@pytest.fixture(scope="module")
def table():
    return make_feature_table(n=600, seed=5)


def test_split_is_ordered_disjoint_and_gapped(table):
    s = split_table(table, CFG.split, include_test=True)
    train, valid, test = s[TRAIN], s[VALIDATION], s[TEST]
    assert train["first_submit_date"].max() < valid["first_submit_date"].min()
    assert valid["first_submit_date"].max() < test["first_submit_date"].min()
    # embargo gaps of a full year on both sides of validation
    assert (valid["first_submit_date"].min() - train["first_submit_date"].max()).days > 365
    assert (test["first_submit_date"].min() - valid["first_submit_date"].max()).days > 365
    ids = [set(df["nct_id"]) for df in (train, valid, test)]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])


def test_test_period_is_not_returned_by_default(table):
    assert set(split_table(table, CFG.split)) == {TRAIN, VALIDATION}


def test_split_preserves_all_columns(table):
    s = split_table(table, CFG.split)
    assert list(s[TRAIN].columns) == list(table.columns)


def test_expanding_window_folds(table):
    train = split_table(table, CFG.split)[TRAIN]
    folds = expanding_window_folds(train, CFG.split)
    assert [f.validation_year for f in folds] == [2011, 2012, 2013]
    years = train["first_submit_date"].dt.year.to_numpy()
    sizes = []
    for fold in folds:
        assert np.all(years[fold.valid_idx] == fold.validation_year)
        # one embargo year between fold training data and fold validation year
        assert years[fold.train_idx].max() <= fold.validation_year - 2
        assert not set(fold.train_idx) & set(fold.valid_idx)
        sizes.append(len(fold.train_idx))
    assert sizes == sorted(sizes) and len(set(sizes)) == len(sizes)  # expanding


def test_folds_never_reach_validation_or_test_period(table):
    train = split_table(table, CFG.split)[TRAIN]
    for fold in expanding_window_folds(train, CFG.split):
        used = train.iloc[np.concatenate([fold.train_idx, fold.valid_idx])]
        assert used["first_submit_date"].max() <= pd.Timestamp(CFG.split.train[1])


def test_empty_fold_raises():
    train = pd.DataFrame({"first_submit_date": pd.to_datetime(["2012-03-01", "2013-03-01"])})
    with pytest.raises(ValueError, match="Empty CV fold"):
        expanding_window_folds(train, CFG.split)


def test_config_rejects_cv_year_outside_train(tmp_path):
    from pathlib import Path

    text = Path("configs/default.yaml").read_text()
    path = tmp_path / "c.yaml"
    path.write_text(text.replace("[2011, 2012, 2013]", "[2011, 2015]"))
    with pytest.raises(ValueError, match="CV validation year"):
        load_config(path)
    assert CFG.split.train[1] == dt.date(2013, 12, 31)
