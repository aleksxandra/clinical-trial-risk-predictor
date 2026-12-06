"""Command line interface: ``ctrp estimate`` and ``ctrp fetch``."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from ctrp.config import DEFAULT_CONFIG_PATH, Config, load_config
from ctrp.data.client import ClinicalTrialsClient
from ctrp.data.estimate import counts_by_start_year
from ctrp.data.parse import parse_studies
from ctrp.labeling.cohort import cohort_query, select_cohort

app = typer.Typer(add_completion=False, help="clinical-trial-risk-predictor")

ConfigOpt = Annotated[Path, typer.Option("--config", help="Path to the YAML config.")]


def _client(cfg: Config, raw_dir: Path | None) -> ClinicalTrialsClient:
    return ClinicalTrialsClient(
        str(raw_dir or cfg.paths.raw_dir), rate_per_minute=cfg.api.rate_per_minute
    )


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
    params = {
        **cohort_query(cfg),
        "fields": ",".join(cfg.api.fields),
        "pageSize": sample or cfg.api.page_size,
    }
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


if __name__ == "__main__":
    app()
