"""Cheap record-count estimates (one request per cell, ``pageSize=1``) used before big downloads."""

from __future__ import annotations

import datetime as dt

import pandas as pd

from ctrp.config import Config
from ctrp.data.client import ClinicalTrialsClient
from ctrp.labeling.cohort import cohort_query

COUNT_STATUSES = ("COMPLETED", "TERMINATED", "WITHDRAWN", "UNKNOWN")


def _count(client: ClinicalTrialsClient, cfg: Config, year: int, status: str | None) -> int:
    params = cohort_query(
        cfg,
        start_min=dt.date(year, 1, 1),
        start_max=dt.date(year, 12, 31),
        statuses=(status,) if status else None,
    )
    if status is None:
        del params["filter.overallStatus"]  # all statuses
    params.update({"pageSize": 1, "countTotal": "true", "fields": "NCTId"})
    return int(client.get_json("/studies", params).get("totalCount", 0))


def counts_by_start_year(client: ClinicalTrialsClient, cfg: Config) -> pd.DataFrame:
    """Per start year: all trials, COMPLETED/TERMINATED/WITHDRAWN/UNKNOWN, and the remainder.

    ``other_unfinished`` = RECRUITING, ACTIVE_NOT_RECRUITING, SUSPENDED, ... (outcome not yet
    known). Its share per year is the right-censoring diagnostic.
    """
    rows = []
    for year in range(cfg.cohort.start_date_min.year, cfg.cohort.start_date_max.year + 1):
        row: dict[str, int] = {"start_year": year, "all": _count(client, cfg, year, None)}
        for status in COUNT_STATUSES:
            row[status.lower()] = _count(client, cfg, year, status)
        rows.append(row)
    df = pd.DataFrame(rows)
    df["other_unfinished"] = df["all"] - df[
        ["completed", "terminated", "withdrawn", "unknown"]
    ].sum(axis=1)
    final = df["completed"] + df["terminated"] + df["withdrawn"]
    df["n_final"] = final
    df["pct_terminated_or_withdrawn"] = (100 * (df["terminated"] + df["withdrawn"]) / final).round(
        1
    )
    df["pct_unfinished_of_all"] = (100 * df["other_unfinished"] / df["all"]).round(1)
    return df
