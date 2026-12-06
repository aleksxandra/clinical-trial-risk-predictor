"""Target definition: ``y_terminated`` = TERMINATED or WITHDRAWN (1) vs COMPLETED (0)."""

from __future__ import annotations

import pandas as pd

from ctrp.config import TargetConfig


def make_target(status: pd.Series, cfg: TargetConfig) -> pd.Series:
    """Map ``overall_status`` to a nullable 0/1 label.

    Statuses that are neither positive nor negative (e.g. RECRUITING, UNKNOWN) get ``<NA>``
    rather than 0: an unfinished trial must never be silently counted as a success.
    """
    label = pd.Series(pd.NA, index=status.index, dtype="Int8", name=cfg.name)
    label[status.isin(cfg.positive_statuses)] = 1
    label[status.isin(cfg.negative_statuses)] = 0
    return label


def add_target(df: pd.DataFrame, cfg: TargetConfig) -> pd.DataFrame:
    out = df.copy()
    out[cfg.name] = make_target(out["overall_status"], cfg)
    return out
