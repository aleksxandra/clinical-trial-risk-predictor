"""Fitted part of the feature pipeline (encoders, TF-IDF + SVD).

Everything that *learns* from data lives here so it can be placed inside an sklearn Pipeline and
fitted on the training period only.
"""

from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from ctrp.features.registry import FEATURE_GROUPS
from ctrp.features.text import TEXT_COLUMN, EligibilityTfidfSVD


def build_preprocessor(
    text_svd_components: int = 50,
    tfidf_min_df: int = 5,
    min_category_frequency: int = 20,
    random_state: int = 0,
    linear: bool = False,
) -> ColumnTransformer:
    """One-hot categoricals (rare/unseen -> 'infrequent'), numerics, LSA on the text.

    ``linear=False`` (trees): numerics pass through with NaN. ``linear=True`` (logistic
    regression): median imputation + missing-value indicators, ``log1p`` (all numeric features
    are non-negative counts, ages, rates or 0/1 flags; this tames heavy tails such as sponsor
    trial counts) and standardisation; the SVD components are standardised as well.
    """
    text = EligibilityTfidfSVD(
        n_components=text_svd_components, min_df=tfidf_min_df, random_state=random_state
    )
    numeric = "passthrough"
    if linear:
        numeric = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                ("scale", StandardScaler()),
            ]
        )
        text = Pipeline([("lsa", text), ("scale", StandardScaler())])
    return ColumnTransformer(
        [
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=min_category_frequency,
                    sparse_output=False,
                ),
                FEATURE_GROUPS["categorical"],
            ),
            ("num", numeric, FEATURE_GROUPS["numeric"]),
            ("text", text, TEXT_COLUMN),
        ],
        verbose_feature_names_out=True,
    )
