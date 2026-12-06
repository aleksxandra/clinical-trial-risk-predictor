"""Model pipelines. Every fitted step (encoders, imputers, TF-IDF/SVD, model) sits inside one
sklearn ``Pipeline``, so ``fit`` on the training rows is the only place anything is learned."""

from __future__ import annotations

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from ctrp.config import Config
from ctrp.features.preprocess import build_preprocessor


def make_prior_model() -> Pipeline:
    """Predicts the training base rate for every trial (reference for all metrics)."""
    return Pipeline([("model", DummyClassifier(strategy="prior"))])


def make_logistic_model(cfg: Config, c: float = 1.0) -> Pipeline:
    pre = build_preprocessor(
        text_svd_components=cfg.features.text_svd_components,
        tfidf_min_df=cfg.features.tfidf_min_df,
        random_state=cfg.modeling.random_state,
        linear=True,
    )
    model = LogisticRegression(C=c, max_iter=5000, random_state=cfg.modeling.random_state)
    return Pipeline([("pre", pre), ("model", model)])
