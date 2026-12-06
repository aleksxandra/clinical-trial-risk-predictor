"""Row-wise structured features (no fitting, so no information can flow between trials).

Every feature here is derived from fields that are fixed at registration (see README). Fields
derived from the current ``start_date``, enrollment, locations or completion dates are never used.
Outcome-measure counts are excluded too: outcome lists are often extended when results are
posted (mostly by completed trials), see README "Outcome counts".
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MISSING = "MISSING"

CATEGORICAL_FEATURES = [
    "phase",
    "allocation",
    "intervention_model",
    "primary_purpose",
    "masking",
    "sponsor_class",
    "sex",
]

COUNT_FEATURES = [
    "n_masked_roles",
    "n_arms",
    "n_interventions",
    "n_collaborators",
    "n_conditions",
    "n_keywords",
]

AGE_FEATURES = ["min_age_years", "max_age_years", "age_span_years", "has_upper_age_limit"]

# Tri-state booleans (True / False / missing) are encoded as 1.0 / 0.0 / NaN.
BOOLEAN_FEATURES = ["has_placebo_arm", "has_active_comparator_arm", "has_dmc", "healthy_volunteers"]

INTERVENTION_TYPES = (
    "DRUG",
    "BIOLOGICAL",
    "DEVICE",
    "PROCEDURE",
    "BEHAVIORAL",
    "DIETARY_SUPPLEMENT",
    "RADIATION",
    "GENETIC",
    "COMBINATION_PRODUCT",
    "DIAGNOSTIC_TEST",
    "OTHER",
)
INTERVENTION_FEATURES = [f"itype_{t.lower()}" for t in INTERVENTION_TYPES]

# Therapeutic area = top-level MeSH disease categories found among a trial's MeSH terms/ancestors.
THERAPEUTIC_AREAS: dict[str, tuple[str, ...]] = {
    "oncology": ("Neoplasms",),
    "cardiovascular": ("Cardiovascular Diseases",),
    "neurology": ("Nervous System Diseases",),
    "psychiatry": ("Mental Disorders",),
    "infectious": (
        "Infections",
        "Communicable Diseases",
        "Bacterial Infections and Mycoses",
        "Virus Diseases",
        "Parasitic Diseases",
    ),
    "respiratory": ("Respiratory Tract Diseases",),
    "digestive": ("Digestive System Diseases",),
    "metabolic_endocrine": ("Nutritional and Metabolic Diseases", "Endocrine System Diseases"),
    "immune": ("Immune System Diseases",),
    "musculoskeletal": ("Musculoskeletal Diseases",),
    "skin_connective": ("Skin and Connective Tissue Diseases",),
    "urogenital": (
        "Urogenital Diseases",
        "Female Urogenital Diseases and Pregnancy Complications",
        "Male Urogenital Diseases",
    ),
    "eye": ("Eye Diseases",),
    "hematology": ("Hemic and Lymphatic Diseases",),
    "pregnancy": ("Pregnancy Complications",),
}
AREA_FEATURES = [f"ta_{a}" for a in THERAPEUTIC_AREAS] + ["ta_none", "n_therapeutic_areas"]

STRUCTURED_NUMERIC_FEATURES = (
    COUNT_FEATURES + AGE_FEATURES + BOOLEAN_FEATURES + INTERVENTION_FEATURES + AREA_FEATURES
)


def _as_list(value) -> list:
    if isinstance(value, list | tuple | np.ndarray):
        return list(value)
    return []


def _tri_state(series: pd.Series) -> pd.Series:
    return series.map({True: 1.0, False: 0.0}).astype(float)


def therapeutic_areas(mesh_terms, mesh_ancestors) -> set[str]:
    terms = set(_as_list(mesh_terms)) | set(_as_list(mesh_ancestors))
    return {area for area, names in THERAPEUTIC_AREAS.items() if terms.intersection(names)}


def build_structured_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return categorical + numeric structured features, same index as ``df``."""
    out = pd.DataFrame(index=df.index)
    for col in CATEGORICAL_FEATURES:
        out[col] = df[col].astype("object").where(df[col].notna(), MISSING).astype(str)

    for col in COUNT_FEATURES:
        if col == "n_keywords":
            out[col] = df["keywords"].map(lambda v: len(_as_list(v))).astype(float)
        else:
            out[col] = df[col].astype(float)

    out["min_age_years"] = df["min_age_years"].astype(float)
    out["max_age_years"] = df["max_age_years"].astype(float)
    out["age_span_years"] = out["max_age_years"] - out["min_age_years"].fillna(0.0)
    out["has_upper_age_limit"] = df["max_age_years"].notna().astype(float)

    for col in BOOLEAN_FEATURES:
        out[col] = _tri_state(df[col])

    types = df["intervention_types"].map(lambda v: set(_as_list(v)))
    for t, col in zip(INTERVENTION_TYPES, INTERVENTION_FEATURES, strict=True):
        out[col] = types.map(lambda s, t=t: float(t in s))

    mesh = zip(df["mesh_terms"], df["mesh_ancestors"], strict=True)
    areas = [therapeutic_areas(m, a) for m, a in mesh]
    for area in THERAPEUTIC_AREAS:
        out[f"ta_{area}"] = [float(area in s) for s in areas]
    out["ta_none"] = [float(not s) for s in areas]
    out["n_therapeutic_areas"] = [float(len(s)) for s in areas]
    return out
