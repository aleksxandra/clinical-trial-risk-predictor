"""Cohort definition: API query construction and post-parse selection."""

from __future__ import annotations

import datetime as dt
from typing import Any

import pandas as pd

from ctrp.config import Config
from ctrp.labeling.target import add_target


def advanced_filter(cfg: Config, start_min: dt.date, start_max: dt.date) -> str:
    """Build the ``filter.advanced`` expression for Phase II / II-III / III interventional trials.

    ``NOT AREA[Phase]PHASE1`` removes Phase I/II trials so that the API-side query matches the
    code-side phase filter (``cfg.cohort.phases``).
    """
    return (
        "AREA[Phase](PHASE2 OR PHASE3) AND NOT AREA[Phase]PHASE1 "
        f"AND AREA[StudyType]{cfg.cohort.study_type} "
        f"AND AREA[StartDate]RANGE[{start_min.isoformat()},{start_max.isoformat()}]"
    )


def cohort_query(
    cfg: Config,
    *,
    start_min: dt.date | None = None,
    start_max: dt.date | None = None,
    statuses: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Query parameters (without paging) selecting the cohort from API v2."""
    params: dict[str, Any] = {
        "filter.advanced": advanced_filter(
            cfg, start_min or cfg.cohort.start_date_min, start_max or cfg.cohort.start_date_max
        ),
        "filter.overallStatus": "|".join(statuses or cfg.cohort.final_statuses),
    }
    return params


def select_cohort(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Apply cohort rules to parsed studies and attach the target column.

    Keeps: allowed phases, final statuses, known start and first-submit dates, start date inside
    the configured window, and prospective registrations only (first submission at most
    ``max_registration_lag_months`` after the start date). ``start_date`` is used here for
    selection only; it must not be turned into features. Duplicated NCT ids are dropped
    (first occurrence wins).
    """
    c = cfg.cohort
    start = df["start_date"]
    mask = (
        df["phase"].isin(c.phases)
        & df["overall_status"].isin(c.final_statuses)
        & df["first_submit_date"].notna()
        & start.notna()
        & (start >= pd.Timestamp(c.start_date_min))
        & (start <= pd.Timestamp(c.start_date_max))
        & (df["first_submit_date"] <= start + pd.DateOffset(months=c.max_registration_lag_months))
    )
    selected = df[mask].drop_duplicates(subset="nct_id").reset_index(drop=True)
    return add_target(selected, cfg.target)
