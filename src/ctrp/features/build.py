"""Assemble the model table: meta columns, target and all registered features."""

from __future__ import annotations

import pandas as pd

from ctrp.config import TargetConfig
from ctrp.features.historical import sponsor_history_features
from ctrp.features.registry import ALL_FEATURES, check_feature_columns
from ctrp.features.structured import build_structured_features
from ctrp.features.text import TEXT_COLUMN, build_text_stats
from ctrp.labeling.target import make_target

META_COLUMNS = ["nct_id", "first_submit_date"]


def build_history_table(
    parsed: pd.DataFrame, timings: pd.DataFrame, target: TargetConfig
) -> pd.DataFrame:
    """All downloaded trials with a final outcome and the date that outcome became known.

    Uses every downloaded trial (including retrospective registrations, which are not in the
    modelling cohort) - each one only counts once it was registered *and* resolved.
    """
    hist = parsed[["nct_id", "sponsor_name", "first_submit_date", "overall_status"]].merge(
        timings, on="nct_id", how="inner", validate="one_to_one"
    )
    hist["label"] = make_target(hist["overall_status"], target)
    return hist[hist["label"].notna()].drop(columns="overall_status").reset_index(drop=True)


def build_feature_table(
    cohort: pd.DataFrame,
    history: pd.DataFrame,
    target: TargetConfig,
    sponsor_smoothing: float = 10.0,
) -> pd.DataFrame:
    """Return ``META_COLUMNS + [target] + ALL_FEATURES`` for every cohort trial."""
    features = pd.concat(
        [
            build_structured_features(cohort),
            build_text_stats(cohort[TEXT_COLUMN]),
            sponsor_history_features(
                cohort[["nct_id", "sponsor_name", "first_submit_date"]],
                history,
                smoothing=sponsor_smoothing,
            ),
        ],
        axis=1,
    )
    features[TEXT_COLUMN] = cohort[TEXT_COLUMN].fillna("").astype(str)
    features = features[ALL_FEATURES]
    check_feature_columns(features.columns)
    table = pd.concat([cohort[META_COLUMNS], cohort[[target.name]], features], axis=1)
    return table.reset_index(drop=True)
