"""Additive feature attributions (SHAP values) for the fitted pipelines.

* Logistic regression: exact interventional SHAP values in log-odds space,
  ``phi_j = beta_j * (z_j - mean_background(z_j))`` on the transformed features ``z`` - the same
  quantity ``shap.LinearExplainer`` computes (feature independence assumed).
* LightGBM: exact TreeSHAP from LightGBM itself (``pred_contrib=True``), also in log-odds space.

Both satisfy local accuracy: ``base_value + sum(phi) = logit(predicted probability)``.
Attributions of transformed columns (one-hot levels, missing-value indicators, SVD components)
are summed back to the original feature; this is valid because SHAP values are additive.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from ctrp.features.registry import FEATURE_GROUPS

TEXT_LSA_GROUP = "eligibility_text_lsa"


def transformed_to_original(names) -> list[str]:
    """Map ColumnTransformer output names to the registered feature they come from."""
    categorical = sorted(FEATURE_GROUPS["categorical"], key=len, reverse=True)
    out = []
    for name in names:
        block, _, col = str(name).partition("__")
        if block == "text":
            out.append(TEXT_LSA_GROUP)
        elif block == "cat":
            out.append(next(c for c in categorical if col.startswith(c + "_")))
        elif col.startswith("missingindicator_"):
            out.append(col.removeprefix("missingindicator_"))
        else:
            out.append(col)
    return out


def _transform(pipeline: Pipeline, x: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    pre = pipeline.named_steps["pre"]
    return np.asarray(pre.transform(x), dtype=float), list(pre.get_feature_names_out())


def linear_contributions(
    pipeline: Pipeline, x: pd.DataFrame, background: pd.DataFrame
) -> tuple[pd.DataFrame, float]:
    """Per-row, per-transformed-column SHAP values and the base value (log-odds)."""
    z, names = _transform(pipeline, x)
    z_bg, _ = _transform(pipeline, background)
    model = pipeline.named_steps["model"]
    coef = model.coef_.ravel()
    mean_bg = z_bg.mean(axis=0)
    phi = (z - mean_bg) * coef
    base = float(model.intercept_[0] + mean_bg @ coef)
    return pd.DataFrame(phi, columns=names, index=x.index), base


def tree_contributions(pipeline: Pipeline, x: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """TreeSHAP values from LightGBM (last column of ``pred_contrib`` is the expected value)."""
    z, names = _transform(pipeline, x)
    contrib = pipeline.named_steps["model"].booster_.predict(z, pred_contrib=True)
    return pd.DataFrame(contrib[:, :-1], columns=names, index=x.index), float(contrib[0, -1])


def group_contributions(phi: pd.DataFrame) -> pd.DataFrame:
    """Sum transformed-column attributions per original feature."""
    groups = transformed_to_original(phi.columns)
    return phi.T.groupby(groups, sort=False).sum().T


def global_importance(grouped: pd.DataFrame) -> pd.Series:
    """Mean absolute attribution per feature, descending."""
    return grouped.abs().mean().sort_values(ascending=False)


def standardized_coefficients(pipeline: Pipeline) -> pd.Series:
    """Logistic regression coefficients on the standardised transformed features."""
    names = pipeline.named_steps["pre"].get_feature_names_out()
    coef = pipeline.named_steps["model"].coef_.ravel()
    return pd.Series(coef, index=[str(n).split("__", 1)[1] for n in names])
