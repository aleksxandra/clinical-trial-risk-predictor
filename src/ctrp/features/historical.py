"""Point-in-time sponsor track record.

For a focal trial registered at ``t0`` (its ``first_submit_date``), only *other* trials of the
same sponsor that satisfy **both**

* registered before ``t0`` (``first_submit_date < t0``), and
* had a known final outcome before ``t0`` (``outcome_known_date < t0``)

contribute. The global prior used for smoothing follows the same rule, so no label from the
future can influence a feature.

Limitations (documented in README):

* The history universe is the downloaded cohort (Phase II/III, start 2005-2018, final status), so
  early-period sponsor history is left-truncated.
* A "number of trials registered before t0" feature is deliberately **not** provided: the universe
  only contains trials that *later* reached a final status, so such a count would depend on the
  future outcome of other trials.
* ``outcome_known_date`` is the completion date (or last update) of the current record; it is a
  conservative proxy because the version history is not available.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

HISTORY_FEATURES = [
    "sponsor_n_prior_resolved",
    "sponsor_n_prior_terminated",
    "sponsor_term_rate_smoothed",
]

_LEGAL_SUFFIXES = {
    "inc",
    "incorporated",
    "ltd",
    "limited",
    "llc",
    "gmbh",
    "ag",
    "co",
    "corp",
    "corporation",
    "company",
    "plc",
    "sa",
    "nv",
    "bv",
    "kk",
    "spa",
    "srl",
    "ab",
    "as",
    "a",
    "s",
}


def normalize_sponsor(name) -> str | None:
    """Lower-case, drop punctuation and trailing legal suffixes ("Pfizer Inc." -> "pfizer")."""
    if not isinstance(name, str) or not name.strip():
        return None
    tokens = re.sub(r"[^\w\s]", " ", name.lower()).split()
    while len(tokens) > 1 and tokens[-1] in _LEGAL_SUFFIXES:
        tokens.pop()
    return " ".join(tokens) or None


def _counts_before(
    known: np.ndarray, labels: np.ndarray, query: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """For each query time: number of events with known < query and how many were positive."""
    order = np.argsort(known, kind="stable")
    known_sorted = known[order]
    cum_pos = np.concatenate([[0], np.cumsum(labels[order])])
    idx = np.searchsorted(known_sorted, query, side="left")  # strictly before
    return idx.astype(float), cum_pos[idx].astype(float)


def sponsor_history_features(
    focal: pd.DataFrame, history: pd.DataFrame, smoothing: float = 10.0
) -> pd.DataFrame:
    """Compute :data:`HISTORY_FEATURES` for ``focal`` trials.

    ``focal``: columns ``nct_id``, ``sponsor_name``, ``first_submit_date``.
    ``history``: columns ``nct_id``, ``sponsor_name``, ``first_submit_date``,
    ``outcome_known_date`` and ``label`` (0/1). Rows with a missing date/label are ignored.
    """
    hist = history.dropna(subset=["first_submit_date", "outcome_known_date", "label"]).copy()
    hist["sponsor_key"] = hist["sponsor_name"].map(normalize_sponsor)
    # An event is usable at t0 only if registered before t0 AND resolved before t0. Taking the
    # later of the two dates turns the double condition into a single "available from" date.
    hist["available"] = np.maximum(
        hist["first_submit_date"].to_numpy("datetime64[ns]"),
        hist["outcome_known_date"].to_numpy("datetime64[ns]"),
    )
    hist["label"] = hist["label"].astype(float)

    t0 = focal["first_submit_date"].to_numpy("datetime64[ns]")
    keys = focal["sponsor_name"].map(normalize_sponsor)

    # Global point-in-time prior (Laplace-smoothed).
    n_glob, pos_glob = _counts_before(
        hist["available"].to_numpy("datetime64[ns]"), hist["label"].to_numpy(), t0
    )
    n_res = np.zeros(len(focal))
    n_pos = np.zeros(len(focal))
    for key, idx in pd.Series(np.arange(len(focal))).groupby(keys.to_numpy()).groups.items():
        group = hist[hist["sponsor_key"] == key]
        if group.empty:
            continue
        positions = np.asarray(idx)
        n_res[positions], n_pos[positions] = _counts_before(
            group["available"].to_numpy("datetime64[ns]"),
            group["label"].to_numpy(),
            t0[positions],
        )

    # A trial never counts towards its own history: its "available" date is at least its own
    # first_submit_date, i.e. t0, and only events available strictly before t0 are counted.
    prior = (pos_glob + 1.0) / (n_glob + 2.0)
    rate = (n_pos + smoothing * prior) / (n_res + smoothing)
    return pd.DataFrame(
        {
            "sponsor_n_prior_resolved": n_res,
            "sponsor_n_prior_terminated": n_pos,
            "sponsor_term_rate_smoothed": rate,
        },
        index=focal.index,
    )
