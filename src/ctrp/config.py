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
class SplitConfig:
    train: tuple[dt.date, dt.date]
    validation: tuple[dt.date, dt.date]
    test: tuple[dt.date, dt.date]

    def periods(self) -> dict[str, tuple[dt.date, dt.date]]:
        return {"train": self.train, "validation": self.validation, "test": self.test}


@dataclass(frozen=True)
class FeaturesConfig:
    sponsor_smoothing: float
    tfidf_min_df: int
    text_svd_components: int


@dataclass(frozen=True)
class ApiConfig:
    rate_per_minute: float
    page_size: int
    fields: tuple[str, ...]


@dataclass(frozen=True)
class PathsConfig:
    raw_dir: Path
    interim_dir: Path
    processed_dir: Path


@dataclass(frozen=True)
class Config:
    cohort: CohortConfig
    target: TargetConfig
    split: SplitConfig
    features: FeaturesConfig
    api: ApiConfig
    paths: PathsConfig


def _date(value: Any) -> dt.date:
    return value if isinstance(value, dt.date) else dt.date.fromisoformat(str(value))


def _range(value: Any) -> tuple[dt.date, dt.date]:
    start, end = (_date(v) for v in value)
    if start > end:
        raise ValueError(f"Invalid date range {value}: start after end")
    return start, end


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    c, t, a, p = raw["cohort"], raw["target"], raw["api"], raw["paths"]
    sp, f = raw["split"], raw["features"]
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
        split=SplitConfig(
            train=_range(sp["train"]),
            validation=_range(sp["validation"]),
            test=_range(sp["test"]),
        ),
        features=FeaturesConfig(
            sponsor_smoothing=float(f["sponsor_smoothing"]),
            tfidf_min_df=int(f["tfidf_min_df"]),
            text_svd_components=int(f["text_svd_components"]),
        ),
        api=ApiConfig(
            rate_per_minute=float(a["rate_per_minute"]),
            page_size=int(a["page_size"]),
            fields=tuple(a["fields"]),
        ),
        paths=PathsConfig(
            raw_dir=Path(p["raw_dir"]),
            interim_dir=Path(p["interim_dir"]),
            processed_dir=Path(p["processed_dir"]),
        ),
    )
    if cfg.cohort.start_date_min > cfg.cohort.start_date_max:
        raise ValueError("cohort.start_date_min must not be after start_date_max")
    if cfg.cohort.max_registration_lag_months < 0:
        raise ValueError("cohort.max_registration_lag_months must be >= 0")
    sp_cfg = cfg.split
    if not (sp_cfg.train[1] < sp_cfg.validation[0] and sp_cfg.validation[1] < sp_cfg.test[0]):
        raise ValueError("split periods must be ordered train < validation < test, no overlap")
    overlap = set(cfg.target.positive_statuses) & set(cfg.target.negative_statuses)
    if overlap:
        raise ValueError(f"Statuses cannot be both positive and negative: {sorted(overlap)}")
    return cfg
