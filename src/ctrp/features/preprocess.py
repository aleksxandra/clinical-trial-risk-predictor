"""Fitted part of the feature pipeline (encoders, TF-IDF + SVD).

Everything that *learns* from data lives here so it can be placed inside an sklearn Pipeline and
fitted on the training period only.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from ctrp.features.registry import FEATURE_GROUPS
from ctrp.features.text import TEXT_COLUMN, EligibilityTfidfSVD


def build_preprocessor(
    text_svd_components: int = 50,
    tfidf_min_df: int = 5,
    min_category_frequency: int = 20,
    random_state: int = 0,
) -> ColumnTransformer:
    """One-hot categoricals (rare/unseen -> 'infrequent'), pass numerics, LSA on the text."""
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
            ("num", "passthrough", FEATURE_GROUPS["numeric"]),
            (
                "text",
                EligibilityTfidfSVD(
                    n_components=text_svd_components,
                    min_df=tfidf_min_df,
                    random_state=random_state,
                ),
                TEXT_COLUMN,
            ),
        ],
        verbose_feature_names_out=True,
    )
