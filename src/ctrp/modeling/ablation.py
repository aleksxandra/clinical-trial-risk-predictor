"""Feature-group ablation of the logistic regression on the expanding-window CV folds.

Each variant drops a set of registered features and is refitted from scratch on every fold
(training period only; the validation and test periods are not used). Differences to the full
model are tested with a paired bootstrap over the pooled out-of-fold predictions.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score

from ctrp.config import Config
from ctrp.features.historical import HISTORY_FEATURES
from ctrp.features.registry import ALL_FEATURES
from ctrp.features.text import TEXT_COLUMN, TEXT_STAT_FEATURES
from ctrp.modeling.evaluate import compute_metrics
from ctrp.modeling.pipeline import make_logistic_model
from ctrp.modeling.split import expanding_window_folds
from ctrp.modeling.train import xy

TEXT_ALL = frozenset({TEXT_COLUMN, *TEXT_STAT_FEATURES})
VARIANTS: dict[str, frozenset[str]] = {
    "full": frozenset(),
    "no_text": TEXT_ALL,
    "no_text_lsa": frozenset({TEXT_COLUMN}),
    "no_text_stats": frozenset(TEXT_STAT_FEATURES),
    "no_sponsor_history": frozenset(HISTORY_FEATURES),
    # Outcome lists in the current record may have been extended when results were posted
    # (mostly by completed trials) - a suspected leak, see README.
    "no_outcome_counts": frozenset({"n_primary_outcomes", "n_secondary_outcomes"}),
    "text_only": frozenset(ALL_FEATURES) - TEXT_ALL,
}


def oof_predictions(model, train: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Out-of-fold predictions on the expanding-window folds (fresh clone per fold)."""
    x, y = xy(train, cfg.target.name)
    parts = []
    for fold in expanding_window_folds(train, cfg.split):
        fitted = clone(model).fit(x.iloc[fold.train_idx], y[fold.train_idx])
        parts.append(
            pd.DataFrame(
                {
                    "row": fold.valid_idx,
                    "validation_year": fold.validation_year,
                    "y": y[fold.valid_idx],
                    "p": fitted.predict_proba(x.iloc[fold.valid_idx])[:, 1],
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def paired_bootstrap_delta(
    y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, n_samples: int, seed: int
) -> dict[str, tuple[float, float, float]]:
    """(delta, ci_low, ci_high) of metric(b) - metric(a) for ROC-AUC and PR-AUC."""
    rng = np.random.default_rng(seed)
    out = {}
    for name, fn in {"roc_auc": roc_auc_score, "pr_auc": average_precision_score}.items():
        point = fn(y, p_b) - fn(y, p_a)
        draws = []
        for _ in range(n_samples):
            idx = rng.integers(0, len(y), len(y))
            if y[idx].min() == y[idx].max():
                continue
            draws.append(fn(y[idx], p_b[idx]) - fn(y[idx], p_a[idx]))
        out[name] = (
            float(point),
            float(np.percentile(draws, 2.5)),
            float(np.percentile(draws, 97.5)),
        )
    return out


def run_ablation(
    train: pd.DataFrame,
    cfg: Config,
    c: float,
    variants: dict[str, frozenset[str]] = VARIANTS,
    log: Callable[[str], None] = lambda _: None,
) -> dict:
    oof = {}
    for name, exclude in variants.items():
        log(f"ablation: {name}")
        oof[name] = oof_predictions(make_logistic_model(cfg, c=c, exclude=exclude), train, cfg)

    reference = oof["full"]
    rows, per_fold = [], []
    for name, pred in oof.items():
        assert (pred["row"].to_numpy() == reference["row"].to_numpy()).all()
        folds = pred.groupby("validation_year")
        fold_metrics = folds.apply(lambda g: pd.Series(compute_metrics(g["y"], g["p"])))
        for year, m in fold_metrics.iterrows():
            per_fold.append({"variant": name, "validation_year": year, **m.to_dict()})
        row = {
            "variant": name,
            "n_features_dropped": len(variants[name]),
            "roc_auc_mean": fold_metrics["roc_auc"].mean(),
            "pr_auc_mean": fold_metrics["pr_auc"].mean(),
            "brier_mean": fold_metrics["brier"].mean(),
        }
        if name != "full":
            delta = paired_bootstrap_delta(
                reference["y"].to_numpy(),
                reference["p"].to_numpy(),
                pred["p"].to_numpy(),
                cfg.modeling.bootstrap_samples,
                cfg.modeling.random_state,
            )
            for metric, (d, lo, hi) in delta.items():
                row[f"delta_{metric}"], row[f"delta_{metric}_lo"], row[f"delta_{metric}_hi"] = (
                    d,
                    lo,
                    hi,
                )
        rows.append(row)
    return {"summary": pd.DataFrame(rows), "per_fold": pd.DataFrame(per_fold)}
