"""Flatten ClinicalTrials.gov API v2 study records into a tabular schema.

Leakage policy (see README, "Data Limitations & Leakage Prevention"): the API returns the
*current* record, so fields that change after registration are never extracted. That excludes
enrollment, locations, actual/estimated completion dates, ``whyStopped``, results and
``lastUpdate*`` fields. ``overall_status`` is extracted **only** as the source of the label and
must never be used as a feature (enforced by the feature registry in a later step).

Every extractor tolerates missing modules/fields and returns ``None`` (or an empty list /
zero count for collections) instead of raising.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Iterable
from typing import Any

import pandas as pd

# Fields of the current record that must never appear in the parsed output.
FORBIDDEN_API_FIELDS: frozenset[str] = frozenset(
    {
        "whyStopped",
        "hasResults",
        "resultsSection",
        "enrollmentInfo",
        "locations",
        "primaryCompletionDateStruct",
        "completionDateStruct",
        "lastUpdateSubmitDate",
        "lastUpdatePostDateStruct",
        "statusVerifiedDate",
    }
)

ID_COLUMNS = ["nct_id"]
DATE_COLUMNS = ["first_submit_date", "start_date", "start_date_precision"]
LABEL_SOURCE_COLUMNS = ["overall_status"]  # label only, never a feature
FEATURE_SOURCE_COLUMNS = [
    "phase",
    "allocation",
    "intervention_model",
    "primary_purpose",
    "masking",
    "n_masked_roles",
    "n_arms",
    "n_interventions",
    "intervention_types",
    "has_placebo_arm",
    "has_active_comparator_arm",
    "sponsor_name",
    "sponsor_class",
    "n_collaborators",
    "has_dmc",
    "is_fda_regulated_drug",
    "is_fda_regulated_device",
    "conditions",
    "n_conditions",
    "keywords",
    "mesh_terms",
    "mesh_ancestors",
    "n_primary_outcomes",
    "n_secondary_outcomes",
    "min_age_years",
    "max_age_years",
    "sex",
    "healthy_volunteers",
    "eligibility_criteria",
]
PARSED_COLUMNS = ID_COLUMNS + DATE_COLUMNS + LABEL_SOURCE_COLUMNS + FEATURE_SOURCE_COLUMNS

_DATE_RE = re.compile(r"^(\d{4})(?:-(\d{2}))?(?:-(\d{2}))?$")
_AGE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([A-Za-z]+)\s*$")
_YEARS_PER_UNIT = {
    "year": 1.0,
    "month": 1 / 12,
    "week": 7 / 365.25,
    "day": 1 / 365.25,
    "hour": 1 / (365.25 * 24),
    "minute": 1 / (365.25 * 24 * 60),
}


def parse_date(value: str | None) -> tuple[dt.date | None, str | None]:
    """Parse ``YYYY``, ``YYYY-MM`` or ``YYYY-MM-DD``.

    Partial dates are resolved deterministically to the *first* day of the period, and the
    original precision (``year``/``month``/``day``) is returned alongside. Invalid or empty
    input returns ``(None, None)``.
    """
    if not value or not isinstance(value, str):
        return None, None
    match = _DATE_RE.match(value.strip())
    if not match:
        return None, None
    year, month, day = match.groups()
    try:
        parsed = dt.date(int(year), int(month or 1), int(day or 1))
    except ValueError:
        return None, None
    precision = "day" if day else "month" if month else "year"
    return parsed, precision


def parse_age_years(value: str | None) -> float | None:
    """Convert strings such as ``"18 Years"`` or ``"6 Months"`` to years; ``N/A`` -> None."""
    if not value or not isinstance(value, str):
        return None
    match = _AGE_RE.match(value)
    if not match:
        return None
    unit = match.group(2).lower().rstrip("s")
    factor = _YEARS_PER_UNIT.get(unit)
    return None if factor is None else round(float(match.group(1)) * factor, 4)


def normalize_phase(phases: list[str] | None) -> str | None:
    """``["PHASE2"]`` -> ``PHASE2``; ``["PHASE2", "PHASE3"]`` -> ``PHASE2_3``."""
    if not phases:
        return None
    unique = sorted(set(phases))
    if unique == ["PHASE2", "PHASE3"]:
        return "PHASE2_3"
    return unique[0] if len(unique) == 1 else "|".join(unique)


def _module(study: dict[str, Any], name: str) -> dict[str, Any]:
    protocol = study.get("protocolSection")
    value = protocol.get(name) if isinstance(protocol, dict) else None
    return value if isinstance(value, dict) else {}


def parse_study(study: dict[str, Any]) -> dict[str, Any]:
    """Flatten one API record into a dict with exactly the keys in ``PARSED_COLUMNS``."""
    ident = _module(study, "identificationModule")
    nct_id = ident.get("nctId")
    if not nct_id:
        raise ValueError("Record has no identificationModule.nctId")

    status = _module(study, "statusModule")
    design = _module(study, "designModule")
    design_info = design.get("designInfo") or {}
    masking_info = design_info.get("maskingInfo") or {}
    arms_mod = _module(study, "armsInterventionsModule")
    arms = arms_mod.get("armGroups") or []
    interventions = arms_mod.get("interventions") or []
    sponsors = _module(study, "sponsorCollaboratorsModule")
    lead = sponsors.get("leadSponsor") or {}
    oversight = _module(study, "oversightModule")
    conditions_mod = _module(study, "conditionsModule")
    outcomes = _module(study, "outcomesModule")
    elig = _module(study, "eligibilityModule")
    browse = (study.get("derivedSection") or {}).get("conditionBrowseModule") or {}

    first_submit, _ = parse_date(status.get("studyFirstSubmitDate"))
    start, start_precision = parse_date((status.get("startDateStruct") or {}).get("date"))
    arm_types = {a.get("type") for a in arms}

    row: dict[str, Any] = {
        "nct_id": nct_id,
        "first_submit_date": first_submit,
        "start_date": start,
        "start_date_precision": start_precision,
        "overall_status": status.get("overallStatus"),
        "phase": normalize_phase(design.get("phases")),
        "allocation": design_info.get("allocation"),
        "intervention_model": design_info.get("interventionModel"),
        "primary_purpose": design_info.get("primaryPurpose"),
        "masking": masking_info.get("masking"),
        "n_masked_roles": len(masking_info.get("whoMasked") or []),
        "n_arms": len(arms),
        "n_interventions": len(interventions),
        "intervention_types": sorted({i["type"] for i in interventions if i.get("type")}),
        "has_placebo_arm": "PLACEBO_COMPARATOR" in arm_types,
        "has_active_comparator_arm": "ACTIVE_COMPARATOR" in arm_types,
        "sponsor_name": lead.get("name"),
        "sponsor_class": lead.get("class"),
        "n_collaborators": len(sponsors.get("collaborators") or []),
        "has_dmc": oversight.get("oversightHasDmc"),
        "is_fda_regulated_drug": oversight.get("isFdaRegulatedDrug"),
        "is_fda_regulated_device": oversight.get("isFdaRegulatedDevice"),
        "conditions": list(conditions_mod.get("conditions") or []),
        "n_conditions": len(conditions_mod.get("conditions") or []),
        "keywords": list(conditions_mod.get("keywords") or []),
        "mesh_terms": [m["term"] for m in browse.get("meshes") or [] if m.get("term")],
        "mesh_ancestors": [m["term"] for m in browse.get("ancestors") or [] if m.get("term")],
        "n_primary_outcomes": len(outcomes.get("primaryOutcomes") or []),
        "n_secondary_outcomes": len(outcomes.get("secondaryOutcomes") or []),
        "min_age_years": parse_age_years(elig.get("minimumAge")),
        "max_age_years": parse_age_years(elig.get("maximumAge")),
        "sex": elig.get("sex"),
        "healthy_volunteers": elig.get("healthyVolunteers"),
        "eligibility_criteria": elig.get("eligibilityCriteria"),
    }
    assert list(row) == PARSED_COLUMNS, "parse_study output drifted from PARSED_COLUMNS"
    return row


# ---- label timing (NOT features) ------------------------------------------------------------
# When did the outcome of a trial become knowable? Needed only to compute point-in-time history
# features for *other*, later trials. These columns never enter the feature table (see
# ctrp.features.registry.FORBIDDEN_FEATURES); they live in a separate table on purpose.
LABEL_TIMING_COLUMNS = ["nct_id", "outcome_known_date"]


def end_of_period(value: dt.date | None, precision: str | None) -> dt.date | None:
    """Last day of the period a partial date stands for (conservative for "known by" dates)."""
    if value is None:
        return None
    if precision == "year":
        return dt.date(value.year, 12, 31)
    if precision == "month":
        next_month = dt.date(value.year + value.month // 12, value.month % 12 + 1, 1)
        return next_month - dt.timedelta(days=1)
    return value


def parse_label_timing(study: dict[str, Any]) -> dict[str, Any]:
    """Conservative date by which the trial's final outcome was known.

    Completion date (end of its month/year if partial); if absent (typical for WITHDRAWN), the
    date of the last record update, which is never earlier than the status change.
    """
    ident = _module(study, "identificationModule")
    nct_id = ident.get("nctId")
    if not nct_id:
        raise ValueError("Record has no identificationModule.nctId")
    status = _module(study, "statusModule")
    completion = end_of_period(*parse_date((status.get("completionDateStruct") or {}).get("date")))
    last_update = end_of_period(
        *parse_date((status.get("lastUpdatePostDateStruct") or {}).get("date"))
    )
    return {"nct_id": nct_id, "outcome_known_date": completion or last_update}


def parse_label_timings(studies: Iterable[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame([parse_label_timing(s) for s in studies], columns=LABEL_TIMING_COLUMNS)
    df["outcome_known_date"] = pd.to_datetime(df["outcome_known_date"])
    return df


def parse_studies(studies: Iterable[dict[str, Any]]) -> pd.DataFrame:
    """Parse many records into a DataFrame (one row per study, schema fixed)."""
    rows = [parse_study(s) for s in studies]
    df = pd.DataFrame(rows, columns=PARSED_COLUMNS)
    for col in ("first_submit_date", "start_date"):
        df[col] = pd.to_datetime(df[col])
    return df
