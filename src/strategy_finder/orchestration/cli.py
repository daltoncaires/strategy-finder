"""Typer CLI entrypoint for Strategy Finder."""

from __future__ import annotations

import typer

app = typer.Typer(
    name="strategy-finder",
    help="Autonomous Economic Discovery Engine for Binance USD-M Futures.",
    no_args_is_help=True,
)


@app.command("init-db")
def init_db() -> None:
    """Run Alembic migrations to head."""
    typer.echo("Initializing PostgreSQL governance schema (alembic upgrade head)...")


@app.command("etl-binance")
def etl_binance(symbol: str = "BTCUSDT", year: int = 2025, month: int = 1) -> None:
    """Ingest Binance USD-M Futures PiT data into Parquet lakehouse."""
    typer.echo(f"Ingesting Binance USD-M {symbol} for {year}-{month:02d}...")


@app.command("etl-brl-macro")
def etl_brl_macro() -> None:
    """Ingest BCB SGS 11/432 and Tesouro Selic PiT benchmarks."""
    typer.echo("Ingesting Brazilian macro benchmarks...")


@app.command("calibrate")
def calibrate() -> None:
    """Run Spike-and-Recovery calibration suite."""
    typer.echo("Running Spike-and-Recovery calibration...")


@app.command("run-campaign")
def run_campaign(campaign_id: str) -> None:
    """Execute deterministic 10-stage pipeline for a campaign."""
    typer.echo(f"Running campaign {campaign_id}...")


@app.command("ratify-prod")
def ratify_prod(manifest_path: str) -> None:
    """Verify human SSH co-signature and promote SHADOW -> PRODUCTION."""
    typer.echo(f"Ratifying production manifest {manifest_path}...")


if __name__ == "__main__":
    app()
