"""Typed access to ``configs/default.yaml``."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path("configs/default.yaml")


@dataclass(frozen=True)
class CohortConfig:
    study_type: str
    phases: tuple[str, ...]
    start_date_min: dt.date
    start_date_max: dt.date
    final_statuses: tuple[str, ...]
    max_registration_lag_months: int


@dataclass(frozen=True)
class TargetConfig:
    name: str
    positive_statuses: tuple[str, ...]
    negative_statuses: tuple[str, ...]


@dataclass(frozen=True)
class ApiConfig:
    rate_per_minute: float
    page_size: int
    fields: tuple[str, ...]


@dataclass(frozen=True)
class PathsConfig:
    raw_dir: Path
    interim_dir: Path


@dataclass(frozen=True)
class Config:
    cohort: CohortConfig
    target: TargetConfig
    api: ApiConfig
    paths: PathsConfig


def _date(value: Any) -> dt.date:
    return value if isinstance(value, dt.date) else dt.date.fromisoformat(str(value))


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    c, t, a, p = raw["cohort"], raw["target"], raw["api"], raw["paths"]
    cfg = Config(
        cohort=CohortConfig(
            study_type=c["study_type"],
            phases=tuple(c["phases"]),
            start_date_min=_date(c["start_date_min"]),
            start_date_max=_date(c["start_date_max"]),
            final_statuses=tuple(c["final_statuses"]),
            max_registration_lag_months=int(c["max_registration_lag_months"]),
        ),
        target=TargetConfig(
            name=t["name"],
            positive_statuses=tuple(t["positive_statuses"]),
            negative_statuses=tuple(t["negative_statuses"]),
        ),
        api=ApiConfig(
            rate_per_minute=float(a["rate_per_minute"]),
            page_size=int(a["page_size"]),
            fields=tuple(a["fields"]),
        ),
        paths=PathsConfig(raw_dir=Path(p["raw_dir"]), interim_dir=Path(p["interim_dir"])),
    )
    if cfg.cohort.start_date_min > cfg.cohort.start_date_max:
        raise ValueError("cohort.start_date_min must not be after start_date_max")
    if cfg.cohort.max_registration_lag_months < 0:
        raise ValueError("cohort.max_registration_lag_months must be >= 0")
    overlap = set(cfg.target.positive_statuses) & set(cfg.target.negative_statuses)
    if overlap:
        raise ValueError(f"Statuses cannot be both positive and negative: {sorted(overlap)}")
    return cfg
