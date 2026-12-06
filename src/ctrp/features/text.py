"""Features from the free-text Eligibility Criteria.

Two kinds:

* ``build_text_stats`` - deterministic per-row statistics and keyword flags (no fitting).
* ``EligibilityTfidfSVD`` - a fitted TF-IDF + truncated SVD transformer. It learns a vocabulary,
  so it must be fitted on the training period only (enforced by tests/test_leakage.py).
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

_INCLUSION = re.compile(r"inclusion\s+criteria", re.I)
_EXCLUSION = re.compile(r"exclusion\s+criteria", re.I)
_BULLET = re.compile(r"^\s*(?:[*\-•·]|\d{1,2}[.)]|[a-z][.)])\s+", re.M | re.I)
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")

KEYWORD_FLAGS: dict[str, re.Pattern[str]] = {
    "performance_status": re.compile(r"\b(ecog|karnofsky|performance status)\b", re.I),
    "biomarker": re.compile(
        r"\b(biomarker\w*|mutation\w*|mutated|her2|pd-?l1|alk|kras|braf|brca[12]?|genotyp\w*)\b",
        re.I,
    ),
    "prior_therapy": re.compile(
        r"\b(prior|previous(?:ly)?)\s+(?:\w+\s+){0,2}"
        r"(therapy|therapies|treatment|treatments|chemotherapy|regimens?)\b"
        r"|\b(refractory|relapsed)\b",
        re.I,
    ),
    "lab_thresholds": re.compile(
        r"\b(creatinine|bilirubin|alt|ast|platelets?|neutrophils?|anc|ha?emoglobin|hba1c|egfr)\b",
        re.I,
    ),
    "pregnancy": re.compile(
        r"\b(pregnan\w*|contracept\w*|breast-?feeding|lactating|childbearing)\b", re.I
    ),
    "washout": re.compile(r"\bwash-?out\b", re.I),
    "life_expectancy": re.compile(r"\blife expectancy\b", re.I),
    "measurable_disease": re.compile(r"\b(recist|measurable disease)\b", re.I),
    "hiv_hepatitis": re.compile(r"\b(hiv|hepatitis)\b", re.I),
}

TEXT_STAT_FEATURES = [
    "elig_n_chars",
    "elig_n_words",
    "elig_n_inclusion",
    "elig_n_exclusion",
    "elig_excl_incl_ratio",
    "elig_has_sections",
    "elig_n_numbers",
] + [f"elig_flag_{name}" for name in KEYWORD_FLAGS]

TEXT_COLUMN = "eligibility_criteria"


def split_sections(text: str) -> tuple[str, str]:
    """Split criteria into (inclusion, exclusion) parts; without headers everything is inclusion."""
    excl = _EXCLUSION.search(text)
    inclusion, exclusion = (text[: excl.start()], text[excl.end() :]) if excl else (text, "")
    incl = _INCLUSION.search(inclusion)
    if incl:
        inclusion = inclusion[incl.end() :]
    return inclusion, exclusion


def count_items(section: str) -> int:
    """Number of bullet items; falls back to non-empty lines when no bullets are used."""
    bullets = len(_BULLET.findall(section))
    if bullets:
        return bullets
    return sum(1 for line in section.splitlines() if line.strip(" :\t"))


def eligibility_stats(text: str | None) -> dict[str, float]:
    text = text if isinstance(text, str) else ""
    inclusion, exclusion = split_sections(text)
    n_incl, n_excl = count_items(inclusion), count_items(exclusion)
    stats = {
        "elig_n_chars": float(len(text)),
        "elig_n_words": float(len(text.split())),
        "elig_n_inclusion": float(n_incl),
        "elig_n_exclusion": float(n_excl),
        "elig_excl_incl_ratio": n_excl / (n_incl + 1.0),
        "elig_has_sections": float(bool(_INCLUSION.search(text) and _EXCLUSION.search(text))),
        "elig_n_numbers": float(len(_NUMBER.findall(text))),
    }
    for name, pattern in KEYWORD_FLAGS.items():
        stats[f"elig_flag_{name}"] = float(bool(pattern.search(text)))
    return stats


def build_text_stats(texts: pd.Series) -> pd.DataFrame:
    rows = [eligibility_stats(t) for t in texts]
    return pd.DataFrame(rows, index=texts.index, columns=TEXT_STAT_FEATURES)


def _as_texts(x) -> list[str]:
    if isinstance(x, pd.DataFrame):
        x = x.iloc[:, 0]
    series = pd.Series(x) if not isinstance(x, pd.Series) else x
    return series.where(series.notna(), "").astype(str).tolist()


class EligibilityTfidfSVD(TransformerMixin, BaseEstimator):
    """TF-IDF (1-2 grams) of eligibility text compressed with truncated SVD (LSA)."""

    def __init__(
        self,
        n_components: int = 50,
        min_df: int = 5,
        max_features: int = 20_000,
        random_state: int = 0,
    ) -> None:
        self.n_components = n_components
        self.min_df = min_df
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, x, y=None):
        texts = _as_texts(x)
        self.vectorizer_ = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=self.min_df,
            max_features=self.max_features,
            stop_words="english",
            sublinear_tf=True,
        )
        matrix = self.vectorizer_.fit_transform(texts)
        k = max(1, min(self.n_components, matrix.shape[1] - 1))
        self.svd_ = TruncatedSVD(n_components=k, random_state=self.random_state).fit(matrix)
        self.n_components_ = self.svd_.components_.shape[0]
        return self

    def transform(self, x) -> np.ndarray:
        return self.svd_.transform(self.vectorizer_.transform(_as_texts(x)))

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.array([f"elig_svd_{i}" for i in range(self.n_components_)], dtype=object)
