"""Time-based split on ``first_submit_date`` and expanding-window CV folds.

The test period is a holdout: :func:`split_table` returns it only when explicitly asked with
``include_test=True``. Model selection (CV) and validation code paths never request it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ctrp.config import SplitConfig

DATE_COLUMN = "first_submit_date"
TRAIN, VALIDATION, TEST, GAP, EXCLUDED = "train", "validation", "test", "gap", "excluded"


def assign_period(dates: pd.Series, cfg: SplitConfig) -> pd.Series:
    """Label each date as train / validation / test / gap (embargo) / excluded (before train)."""
    out = pd.Series(GAP, index=dates.index, dtype=object)
    for name, (start, end) in cfg.periods().items():
        out[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))] = name
    out[dates < pd.Timestamp(cfg.train[0])] = EXCLUDED
    out[dates > pd.Timestamp(cfg.test[1])] = EXCLUDED
    out[dates.isna()] = EXCLUDED
    return out


def split_table(
    table: pd.DataFrame, cfg: SplitConfig, *, include_test: bool = False
) -> dict[str, pd.DataFrame]:
    """Split the feature table; the test period is only returned with ``include_test=True``."""
    period = assign_period(table[DATE_COLUMN], cfg)
    names = [TRAIN, VALIDATION] + ([TEST] if include_test else [])
    return {name: table[period == name].reset_index(drop=True) for name in names}


@dataclass(frozen=True)
class Fold:
    validation_year: int
    train_idx: np.ndarray
    valid_idx: np.ndarray


def expanding_window_folds(train: pd.DataFrame, cfg: SplitConfig) -> list[Fold]:
    """Folds inside the training period: train on years <= Y - gap - 1, validate on year Y."""
    years = train[DATE_COLUMN].dt.year.to_numpy()
    folds = []
    for year in cfg.cv_validation_years:
        train_idx = np.flatnonzero(years <= year - cfg.cv_gap_years - 1)
        valid_idx = np.flatnonzero(years == year)
        if len(train_idx) == 0 or len(valid_idx) == 0:
            raise ValueError(f"Empty CV fold for validation year {year}")
        folds.append(Fold(year, train_idx, valid_idx))
    return folds
