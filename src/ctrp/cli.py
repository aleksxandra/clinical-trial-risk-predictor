"""Command line interface: ``estimate``, ``fetch``, ``build`` and ``baseline``."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Annotated

import joblib
import pandas as pd
import typer

from ctrp.config import DEFAULT_CONFIG_PATH, Config, load_config
from ctrp.data.cache import PageCache
from ctrp.data.client import ClinicalTrialsClient
from ctrp.data.estimate import counts_by_start_year
from ctrp.data.parse import parse_label_timings, parse_studies
from ctrp.features.build import build_feature_table, build_history_table
from ctrp.features.registry import FEATURE_GROUPS
from ctrp.labeling.cohort import cohort_query, select_cohort
from ctrp.modeling.train import run_baselines

app = typer.Typer(add_completion=False, help="clinical-trial-risk-predictor")

ConfigOpt = Annotated[Path, typer.Option("--config", help="Path to the YAML config.")]


def _client(cfg: Config, raw_dir: Path | None) -> ClinicalTrialsClient:
    return ClinicalTrialsClient(
        str(raw_dir or cfg.paths.raw_dir), rate_per_minute=cfg.api.rate_per_minute
    )


def fetch_params(cfg: Config, page_size: int) -> dict:
    """Query parameters used by ``fetch``; ``build`` reuses them to locate the cache."""
    return {**cohort_query(cfg), "fields": ",".join(cfg.api.fields), "pageSize": page_size}


@app.command()
def estimate(
    config: ConfigOpt = DEFAULT_CONFIG_PATH,
    raw_dir: Annotated[Path | None, typer.Option(help="Override the raw data directory.")] = None,
) -> None:
    """Count cohort records per start year (no bulk download) and show the label/censoring EDA."""
    cfg = load_config(config)
    df = counts_by_start_year(_client(cfg, raw_dir), cfg)
    out_dir = cfg.paths.interim_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"estimate_{dt.date.today().isoformat()}.csv"
    df.to_csv(out, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        typer.echo(df.to_string(index=False))
    typer.echo(f"\nTotal trials (all statuses): {int(df['all'].sum())}")
    typer.echo(f"Final-status trials to download: {int(df['n_final'].sum())}")
    typer.echo(f"Saved to {out}")


@app.command()
def fetch(
    config: ConfigOpt = DEFAULT_CONFIG_PATH,
    sample: Annotated[
        int | None,
        typer.Option(min=1, max=1000, help="Download only one page of N studies (quick test)."),
    ] = None,
    snapshot_date: Annotated[
        str | None, typer.Option(help="Cache snapshot date (YYYY-MM-DD); default: today (UTC).")
    ] = None,
    raw_dir: Annotated[Path | None, typer.Option(help="Override the raw data directory.")] = None,
) -> None:
    """Download the cohort into the local raw cache (resumable) and print a short summary."""
    cfg = load_config(config)
    client = _client(cfg, raw_dir)
    params = fetch_params(cfg, sample or cfg.api.page_size)
    studies: list[dict] = []
    for i, page in enumerate(
        client.iter_pages(params, snapshot_date=snapshot_date, max_pages=1 if sample else None), 1
    ):
        studies.extend(page["studies"])
        total = page.get("totalCount")
        typer.echo(f"page {i}: {len(studies)} records" + (f" (API total {total})" if total else ""))

    cohort = select_cohort(parse_studies(studies), cfg)
    typer.echo(f"\nDownloaded {len(studies)} records; {len(cohort)} pass the cohort rules.")
    if len(cohort):
        rate = cohort[cfg.target.name].astype(float).mean()
        typer.echo(f"{cfg.target.name} positive rate: {rate:.1%}")
        typer.echo(cohort["overall_status"].value_counts().to_string())


@app.command()
def build(
    snapshot_date: Annotated[str, typer.Option(help="Snapshot date of a completed fetch.")],
    config: ConfigOpt = DEFAULT_CONFIG_PATH,
    raw_dir: Annotated[Path | None, typer.Option(help="Override the raw data directory.")] = None,
    out_dir: Annotated[Path | None, typer.Option(help="Override the output directory.")] = None,
) -> None:
    """Parse a cached snapshot, select the cohort and write the feature table (parquet)."""
    cfg = load_config(config)
    query = {**fetch_params(cfg, cfg.api.page_size), "countTotal": "true"}
    studies = PageCache(raw_dir or cfg.paths.raw_dir, snapshot_date, query).read_all_studies()
    parsed = parse_studies(studies)
    history = build_history_table(parsed, parse_label_timings(studies), cfg.target)
    cohort = select_cohort(parsed, cfg)
    table = build_feature_table(cohort, history, cfg.target, cfg.features.sponsor_smoothing)

    target_dir = out_dir or cfg.paths.processed_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    out = target_dir / f"features_{snapshot_date}.parquet"
    table.to_parquet(out, index=False)
    sizes = {group: len(cols) for group, cols in FEATURE_GROUPS.items()}
    typer.echo(f"{len(studies)} records -> {len(cohort)} cohort trials; history: {len(history)}")
    typer.echo(f"Feature columns: {sizes} (text column is expanded by TF-IDF/SVD when fitted)")
    typer.echo(f"Saved to {out}")


SHOWN_METRICS = ["roc_auc", "pr_auc", "brier", "ece", "calibration_slope", "precision_at_10pct"]


@app.command()
def baseline(
    snapshot_date: Annotated[str, typer.Option(help="Snapshot date of the built feature table.")],
    config: ConfigOpt = DEFAULT_CONFIG_PATH,
    features_dir: Annotated[Path | None, typer.Option(help="Override the features dir.")] = None,
    out_dir: Annotated[Path | None, typer.Option(help="Override the models directory.")] = None,
) -> None:
    """Prior + logistic regression: expanding-window CV on train, metrics on validation.

    The test period is never loaded here (holdout).
    """
    cfg = load_config(config)
    table = pd.read_parquet(
        (features_dir or cfg.paths.processed_dir) / f"features_{snapshot_date}.parquet"
    )
    result = run_baselines(table, cfg, log=typer.echo)

    typer.echo(f"\nTrain n={result['n_train']}, validation n={result['n_validation']}")
    typer.echo("\n== Expanding-window CV on train (mean +- sd over folds) ==")
    for name, folds in result["cv"].items():
        summary = "  ".join(
            f"{m}={folds[m].mean():.3f}+-{folds[m].std(ddof=0):.3f}" for m in SHOWN_METRICS[:3]
        )
        typer.echo(f"{name:16s} {summary}")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        typer.echo("\nPer fold (selected model):")
        cols = ["validation_year", "n_train", "n", "base_rate", *SHOWN_METRICS]
        typer.echo(result["cv"][result["selected"]][cols].round(3).to_string(index=False))

    typer.echo("\n== Validation (2015), 95% bootstrap CI ==")
    for name, metrics in result["validation"].items():
        ci = metrics["ci95"]
        typer.echo(
            f"{name:16s} ROC-AUC {metrics['roc_auc']:.3f} [{ci['roc_auc'][0]:.3f}-"
            f"{ci['roc_auc'][1]:.3f}]  PR-AUC {metrics['pr_auc']:.3f} [{ci['pr_auc'][0]:.3f}-"
            f"{ci['pr_auc'][1]:.3f}]  Brier {metrics['brier']:.4f}  ECE {metrics['ece']:.3f}  "
            f"slope {metrics['calibration_slope']:.2f}  P@10% {metrics['precision_at_10pct']:.3f}"
        )

    target_dir = out_dir or cfg.paths.models_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "snapshot_date": snapshot_date,
        "selected": result["selected"],
        "n_train": result["n_train"],
        "n_validation": result["n_validation"],
        "cv": {name: df.to_dict(orient="records") for name, df in result["cv"].items()},
        "validation": result["validation"],
    }
    report_path = target_dir / f"baseline_{snapshot_date}.json"
    report_path.write_text(json.dumps(report, indent=2))
    joblib.dump(result["models"], target_dir / f"baseline_{snapshot_date}.joblib")
    typer.echo(f"\nSaved {report_path}")


if __name__ == "__main__":
    app()
