"""Synthetic parsed-schema data for pipeline and leakage tests."""

import numpy as np
import pandas as pd

WORDS = [
    "adults",
    "with",
    "confirmed",
    "diagnosis",
    "disease",
    "stage",
    "measurable",
    "ecog",
    "prior",
    "chemotherapy",
    "creatinine",
    "bilirubin",
    "platelets",
    "pregnancy",
    "contraception",
    "hepatitis",
    "hiv",
    "washout",
    "biopsy",
    "consent",
    "therapy",
    "history",
    "allergy",
    "cardiac",
    "renal",
    "hepatic",
    "insufficiency",
    "trial",
    "drug",
]


def make_synthetic_cohort(n: int = 300, seed: int = 0) -> pd.DataFrame:
    """Parsed-schema rows with random but valid values (for pipeline/leakage tests)."""
    rng = np.random.default_rng(seed)
    submit = pd.Timestamp("2005-01-01") + pd.to_timedelta(rng.integers(0, 14 * 365, n), unit="D")
    status = rng.choice(["COMPLETED", "TERMINATED", "WITHDRAWN"], n, p=[0.78, 0.17, 0.05])

    def text(i: int) -> str:
        incl = "\n".join(f"* {' '.join(rng.choice(WORDS, 6))}" for _ in range(rng.integers(2, 8)))
        excl = "\n".join(f"* {' '.join(rng.choice(WORDS, 6))}" for _ in range(rng.integers(1, 9)))
        return f"Inclusion Criteria:\n\n{incl}\n\nExclusion Criteria:\n\n{excl}"

    return pd.DataFrame(
        {
            "nct_id": [f"NCT{i:08d}" for i in range(n)],
            "first_submit_date": submit,
            "start_date": submit + pd.Timedelta(days=10),
            "start_date_precision": "month",
            "overall_status": status,
            "phase": rng.choice(["PHASE2", "PHASE3", "PHASE2_3"], n),
            "allocation": rng.choice(["RANDOMIZED", "NA", "NON_RANDOMIZED", None], n),
            "intervention_model": rng.choice(["PARALLEL", "SINGLE_GROUP", "CROSSOVER"], n),
            "primary_purpose": rng.choice(["TREATMENT", "PREVENTION"], n),
            "masking": rng.choice(["NONE", "DOUBLE", "QUADRUPLE"], n),
            "n_masked_roles": rng.integers(0, 5, n),
            "n_arms": rng.integers(1, 5, n),
            "n_interventions": rng.integers(1, 5, n),
            "intervention_types": [list(rng.choice(["DRUG", "BIOLOGICAL"], 1)) for _ in range(n)],
            "has_placebo_arm": rng.random(n) < 0.4,
            "has_active_comparator_arm": rng.random(n) < 0.2,
            "sponsor_name": rng.choice([f"Sponsor {k} Inc." for k in range(15)], n),
            "sponsor_class": rng.choice(["INDUSTRY", "OTHER", "NIH"], n),
            "n_collaborators": rng.integers(0, 3, n),
            "has_dmc": rng.choice([True, False, None], n),
            "is_fda_regulated_drug": None,
            "is_fda_regulated_device": None,
            "conditions": [["Condition"]] * n,
            "n_conditions": 1,
            "keywords": [[]] * n,
            "mesh_terms": [list(rng.choice(["Neoplasms", "Asthma"], 1)) for _ in range(n)],
            "mesh_ancestors": [["Respiratory Tract Diseases"]] * n,
            "n_primary_outcomes": rng.integers(1, 4, n),
            "n_secondary_outcomes": rng.integers(0, 10, n),
            "min_age_years": rng.choice([18.0, 12.0, np.nan], n),
            "max_age_years": rng.choice([65.0, 80.0, np.nan], n),
            "sex": rng.choice(["ALL", "FEMALE"], n),
            "healthy_volunteers": rng.choice([True, False], n),
            "eligibility_criteria": [text(i) for i in range(n)],
        }
    )


def make_timings(cohort: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 1)
    known = cohort["first_submit_date"] + pd.to_timedelta(rng.integers(200, 2500, len(cohort)), "D")
    return pd.DataFrame({"nct_id": cohort["nct_id"], "outcome_known_date": known})


def make_feature_table(n: int = 300, seed: int = 0, signal: bool = False) -> pd.DataFrame:
    """Synthetic cohort run through the real feature builder.

    With ``signal=True`` the label depends on ``masking`` (open-label trials are riskier), so a
    correctly wired model must reach a clearly better-than-chance ROC-AUC.
    """
    from ctrp.config import load_config
    from ctrp.features.build import build_feature_table, build_history_table

    cfg = load_config("configs/default.yaml")
    cohort = make_synthetic_cohort(n=n, seed=seed)
    if signal:
        rng = np.random.default_rng(seed + 11)
        risk = np.where(cohort["masking"] == "NONE", 0.55, 0.08)
        cohort["overall_status"] = np.where(rng.random(n) < risk, "TERMINATED", "COMPLETED")
    cohort["y_terminated"] = (
        cohort["overall_status"].isin(["TERMINATED", "WITHDRAWN"]).astype("Int8")
    )
    history = build_history_table(cohort, make_timings(cohort, seed), cfg.target)
    return build_feature_table(cohort, history, cfg.target)
