import numpy as np
import pandas as pd
import pytest

from ctrp.features.text import (
    TEXT_STAT_FEATURES,
    EligibilityTfidfSVD,
    build_text_stats,
    count_items,
    eligibility_stats,
    split_sections,
)

TEXT = """Inclusion Criteria:

* Age 18 years or older
* ECOG performance status 0-1
* Creatinine <= 1.5 x ULN

Exclusion Criteria:

* Pregnancy or breast-feeding
* Prior chemotherapy within 4 weeks
"""


def test_split_sections():
    inclusion, exclusion = split_sections(TEXT)
    assert "ECOG" in inclusion and "Pregnancy" not in inclusion
    assert "Pregnancy" in exclusion and "Inclusion Criteria" not in inclusion


def test_text_without_headers_is_all_inclusion():
    assert split_sections("* a\n* b") == ("* a\n* b", "")


@pytest.mark.parametrize(
    ("section", "expected"),
    [
        ("* a\n* b\n* c", 3),
        ("1. a\n2. b", 2),
        ("- a\n- b", 2),
        ("plain line one\nplain line two\n\n", 2),
        ("", 0),
    ],
)
def test_count_items(section, expected):
    assert count_items(section) == expected


def test_eligibility_stats_on_example():
    s = eligibility_stats(TEXT)
    assert s["elig_n_inclusion"] == 3 and s["elig_n_exclusion"] == 2
    assert s["elig_has_sections"] == 1.0
    assert s["elig_excl_incl_ratio"] == pytest.approx(2 / 4)
    assert s["elig_flag_performance_status"] == 1.0
    assert s["elig_flag_lab_thresholds"] == 1.0
    assert s["elig_flag_pregnancy"] == 1.0
    assert s["elig_flag_prior_therapy"] == 1.0
    assert s["elig_flag_biomarker"] == 0.0


@pytest.mark.parametrize("value", [None, "", float("nan")])
def test_empty_text_gives_zero_stats(value):
    s = eligibility_stats(value)
    assert s["elig_n_chars"] == 0 and s["elig_n_inclusion"] == 0
    assert all(v == 0 for k, v in s.items() if k.startswith("elig_flag_"))


def test_build_text_stats_shape_and_index():
    texts = pd.Series([TEXT, None, "free text"], index=[5, 6, 7])
    out = build_text_stats(texts)
    assert list(out.columns) == TEXT_STAT_FEATURES and list(out.index) == [5, 6, 7]


def test_tfidf_svd_fit_transform_shapes_and_determinism(synthetic_cohort):
    texts = synthetic_cohort["eligibility_criteria"]
    a = EligibilityTfidfSVD(n_components=5, min_df=1).fit(texts)
    b = EligibilityTfidfSVD(n_components=5, min_df=1).fit(texts)
    assert a.transform(texts).shape == (len(texts), 5)
    np.testing.assert_allclose(a.transform(texts[:20]), b.transform(texts[:20]))
    assert list(a.get_feature_names_out()) == [f"elig_svd_{i}" for i in range(5)]


def test_tfidf_svd_clamps_components_to_vocabulary():
    model = EligibilityTfidfSVD(n_components=50, min_df=1).fit(pd.Series(["alpha beta", "gamma"]))
    assert model.n_components_ < 50
    assert model.transform(pd.Series([None])).shape == (1, model.n_components_)
