"""Single source of truth for which columns may be used as model features.

``check_feature_columns`` is called whenever a feature table is built: an unregistered or a
forbidden column raises :class:`LeakageError` instead of silently reaching the model.
"""

from __future__ import annotations

from collections.abc import Iterable

from ctrp.data.parse import FORBIDDEN_API_FIELDS, LABEL_TIMING_COLUMNS
from ctrp.features.historical import HISTORY_FEATURES
from ctrp.features.structured import CATEGORICAL_FEATURES, STRUCTURED_NUMERIC_FEATURES
from ctrp.features.text import TEXT_COLUMN, TEXT_STAT_FEATURES

NUMERIC_FEATURES: list[str] = STRUCTURED_NUMERIC_FEATURES + TEXT_STAT_FEATURES + HISTORY_FEATURES
TEXT_FEATURES: list[str] = [TEXT_COLUMN]
FEATURE_GROUPS: dict[str, list[str]] = {
    "categorical": list(CATEGORICAL_FEATURES),
    "numeric": NUMERIC_FEATURES,
    "text": TEXT_FEATURES,
}
ALL_FEATURES: list[str] = [c for cols in FEATURE_GROUPS.values() for c in cols]

FORBIDDEN_FEATURES: frozenset[str] = frozenset(
    {
        # identifiers, label and its source
        "nct_id",
        "overall_status",
        "y_terminated",
        "label",
        # dates: split key / cohort selection only (start_date encodes WITHDRAWN, see README)
        "first_submit_date",
        "start_date",
        "start_date_precision",
        # raw sponsor name: used only through point-in-time history features
        "sponsor_name",
        # fields added to records after 2017: presence reveals post-registration updates
        "is_fda_regulated_drug",
        "is_fda_regulated_device",
        # outcome-measure counts: the current outcome list is often extended at results
        # posting, which mostly completed trials do (leakage audit, README "Outcome counts")
        "n_primary_outcomes",
        "n_secondary_outcomes",
        # outcome timing of other trials (history computation only)
        *LABEL_TIMING_COLUMNS,
        "available",
    }
    | set(FORBIDDEN_API_FIELDS)
)
# Word-level guard for columns that might be added in the future.
BANNED_WORDS = frozenset(
    {"enrollment", "location", "locations", "completion", "stopped", "results", "update"}
)


class LeakageError(ValueError):
    """A forbidden or unregistered column was about to be used as a feature."""


def check_feature_columns(columns: Iterable[str]) -> None:
    columns = list(columns)
    forbidden = [c for c in columns if c in FORBIDDEN_FEATURES]
    banned = [c for c in columns if set(c.lower().split("_")) & BANNED_WORDS]
    unknown = [c for c in columns if c not in ALL_FEATURES]
    if forbidden or banned or unknown:
        raise LeakageError(f"forbidden={forbidden} banned_words={banned} unregistered={unknown}")
