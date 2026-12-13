"""Typer CLI entrypoint for Strategy Finder."""

from __future__ import annotations

import asyncio
import calendar
import inspect
import json
import os
from datetime import date
from pathlib import Path
from typing import Any, cast
from uuid import UUID, uuid4

import httpx
import numpy as np
import structlog
import typer
import yaml

from strategy_finder.orchestration.config import (
    CampaignConfig,
    load_campaign_config,
)
from strategy_finder.orchestration.logging import configure_logging

logger = structlog.get_logger(__name__)

app = typer.Typer(
    name="strategy-finder",
    help="Autonomous Economic Discovery Engine for Binance USD-M Futures.",
    no_args_is_help=True,
)


@app.callback()
def _configure(
    log_level: str = typer.Option("INFO", "--log-level", help="Logging level"),
    log_json: bool = typer.Option(False, "--log-json", help="Render structured JSON logs"),
) -> None:
    """Configure process-wide structured logging."""
    configure_logging(log_level, log_json)


def _db_url() -> str:
    url = os.environ.get("STRATEGY_FINDER_DB_URL")
    if url:
        return url
    if os.environ.get("STRATEGY_FINDER_ALLOW_DEFAULT_DB_URL") == "1":
        # Explicit local-dev opt-in only; silent credential defaults defeat
        # the fail-closed invariant (AGENTS §1.1) when the env file is absent.
        return "postgresql+asyncpg://postgres:postgres@localhost:5432/strategy_finder"
    raise RuntimeError(
        "STRATEGY_FINDER_DB_URL is not set; refusing to fall back to default "
        "credentials (set STRATEGY_FINDER_ALLOW_DEFAULT_DB_URL=1 for local dev)"
    )


def _make_repo(url: str) -> Any:
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from strategy_finder.adapters.postgres_repo import PostgresGovernanceRepository

    engine = create_async_engine(url, pool_pre_ping=True)
    return PostgresGovernanceRepository(async_sessionmaker(engine, expire_on_commit=False)), engine


@app.command("init-db")
def init_db() -> None:
    """Run Alembic migrations to head."""
    from alembic import command
    from alembic.config import Config

    # Resolve alembic.ini relative to the repository root (this file lives in
    # src/strategy_finder/orchestration/), not the process CWD, so init-db
    # works from any directory (deploy units no longer mask this).
    repo_root = Path(__file__).resolve().parents[3]
    cfg = Config(str(repo_root / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", _db_url())
    command.upgrade(cfg, "head")
    typer.echo("Governance schema migrated to head.")


@app.command("etl-binance")
def etl_binance(
    symbol: str = typer.Option(..., help="Binance USD-M symbol, e.g. BTCUSDT"),
    year: int = typer.Option(..., help="Year of the monthly archive"),
    month: int = typer.Option(..., min=1, max=12, help="Month of the monthly archive"),
    lakehouse: Path = typer.Option(Path("lakehouse"), help="Lakehouse root directory"),
    l2_depth_root: Path | None = typer.Option(
        None, help="Root of external L2 depth partitions (symbol=/year=/month=)"
    ),
    liquidations_root: Path | None = typer.Option(
        None, help="Root of external liquidation partitions (symbol=/year=/month=)"
    ),
) -> None:
    """Ingest Binance USD-M PiT data (klines, mark, index, funding, book, metrics).

    Use --l2-depth-root to replace the L1 depth proxy with L2 snapshots stored as
    symbol=/year=/month= Parquet partitions (timestamp_us, symbol, side, price,
    qty). Use --liquidations-root for an external historical liquidation archive;
    Binance Vision has no historical liquidation dataset.
    """
    from strategy_finder.etl.binance_usdm_etl import BinanceUsdmVisionETL
    from strategy_finder.etl.book_depth import ParquetL2DepthSource
    from strategy_finder.etl.liquidations import ParquetLiquidationSource

    source = ParquetL2DepthSource(l2_depth_root) if l2_depth_root else None
    liquidations = ParquetLiquidationSource(liquidations_root) if liquidations_root else None
    records = asyncio.run(
        BinanceUsdmVisionETL(
            lakehouse,
            l2_depth_source=source,
            liquidation_source=liquidations,
        ).ingest_month(symbol, year, month)
    )
    for r in records:
        typer.echo(
            f"{r.dataset} {r.symbol} {r.year}-{r.month:02d} rows={r.row_count} sha={r.sha256[:12]}"
        )


@app.command("etl-binance-backfill")
def etl_binance_backfill(
    start: str = typer.Option(..., help="First month, YYYY-MM"),
    end: str = typer.Option(..., help="Last month (inclusive), YYYY-MM"),
    symbols: str | None = typer.Option(None, help="Comma-separated symbols"),
    symbols_file: Path | None = typer.Option(None, help="File with one symbol per line"),
    lakehouse: Path = typer.Option(Path("lakehouse"), help="Lakehouse root directory"),
    l2_depth_root: Path | None = typer.Option(None, help="External L2 depth root"),
    liquidations_root: Path | None = typer.Option(None, help="External liquidation root"),
    max_retries: int = typer.Option(3, min=0, help="Retries per symbol-month"),
    retry_backoff_sec: float = typer.Option(2.0, min=0.0, help="Exponential backoff base"),
    skip_existing: bool = typer.Option(True, help="Skip months already ingested"),
    min_coverage: float = typer.Option(
        0.95, min=0.0, max=1.0, help="Minimum row coverage vs. expected 1m bars"
    ),
) -> None:
    """Backfill several symbols/months with retries and idempotent skips."""
    from strategy_finder.etl.binance_usdm_etl import BinanceUsdmVisionETL
    from strategy_finder.etl.book_depth import ParquetL2DepthSource
    from strategy_finder.etl.liquidations import ParquetLiquidationSource

    symbol_list = _parse_symbols(symbols, symbols_file)
    months = _month_range(start, end)
    l2 = ParquetL2DepthSource(l2_depth_root) if l2_depth_root else None
    liq = ParquetLiquidationSource(liquidations_root) if liquidations_root else None
    etl = BinanceUsdmVisionETL(lakehouse, l2_depth_source=l2, liquidation_source=liq)

    async def _run() -> dict[str, Any]:
        ingested: list[dict[str, object]] = []
        skipped: list[str] = []
        failures: list[dict[str, str]] = []
        for symbol in symbol_list:
            for year, month in months:
                if skip_existing and _partition_exists(lakehouse, "klines_1m", symbol, year, month):
                    skipped.append(f"{symbol}:{year:04d}-{month:02d}")
                    continue
                for attempt in range(max_retries + 1):
                    try:
                        records = await etl.ingest_month(symbol, year, month)
                        ingested.append(
                            {
                                "symbol": symbol,
                                "period": f"{year:04d}-{month:02d}",
                                "datasets": len(records),
                            }
                        )
                        break
                    except httpx.HTTPError as exc:
                        if attempt >= max_retries:
                            failures.append(
                                {
                                    "symbol": symbol,
                                    "period": f"{year:04d}-{month:02d}",
                                    "error": str(exc),
                                }
                            )
                        else:
                            await asyncio.sleep(retry_backoff_sec * (2**attempt))
        missing = [
            f"{symbol}:{year:04d}-{month:02d}"
            for symbol in symbol_list
            for year, month in months
            if not _partition_exists(lakehouse, "klines_1m", symbol, year, month)
        ]
        incomplete: list[dict[str, object]] = []
        for symbol in symbol_list:
            for year, month in months:
                rows = _partition_row_count(lakehouse, "klines_1m", symbol, year, month)
                if rows is None:
                    continue
                expected = calendar.monthrange(year, month)[1] * 1440
                if rows < expected * min_coverage:
                    incomplete.append(
                        {
                            "pair": f"{symbol}:{year:04d}-{month:02d}",
                            "rows": rows,
                            "expected_rows": expected,
                            "coverage": round(rows / expected, 6),
                        }
                    )
        return {
            "symbols": len(symbol_list),
            "months": len(months),
            "ingested": ingested,
            "skipped": skipped,
            "failures": failures,
            "missing": missing,
            "incomplete": incomplete,
        }

    typer.echo(json.dumps(asyncio.run(_run()), indent=2))


@app.command("ingest-exchange-info")
def ingest_exchange_info(
    lakehouse: Path = typer.Option(Path("lakehouse"), help="Lakehouse root directory"),
    as_of: str | None = typer.Option(None, help="Snapshot date YYYY-MM-DD"),
) -> None:
    """Snapshot symbol onboarding dates and contract status from exchangeInfo."""
    from strategy_finder.etl.binance_usdm_etl import BinanceUsdmVisionETL

    snapshot = date.fromisoformat(as_of) if as_of else None
    summary = asyncio.run(BinanceUsdmVisionETL(lakehouse).ingest_exchange_info(snapshot))
    typer.echo(json.dumps(summary, indent=2))


@app.command("depth-coverage")
def depth_coverage(
    lakehouse: Path = typer.Option(Path("lakehouse"), help="Lakehouse root directory"),
) -> None:
    """Report the share of bookTicker rows backed by real L2 depth."""
    from strategy_finder.etl.book_depth import depth_coverage as coverage

    typer.echo(json.dumps(coverage(lakehouse), indent=2))


@app.command("etl-brl-macro")
def etl_brl_macro(
    start: str = typer.Option(..., help="Start date YYYY-MM-DD"),
    end: str = typer.Option(..., help="End date YYYY-MM-DD"),
    lakehouse: Path = typer.Option(Path("lakehouse"), help="Lakehouse root directory"),
) -> None:
    """Ingest BCB SGS 11/432 and Tesouro Selic PiT benchmarks."""
    from strategy_finder.etl.brl_macro_etl import BrazilianMacroBenchmarkETL

    hashes = asyncio.run(
        BrazilianMacroBenchmarkETL(lakehouse).build_and_persist_benchmarks(
            date.fromisoformat(start), date.fromisoformat(end)
        )
    )
    typer.echo(json.dumps(hashes, indent=2))


@app.command("etl-fx")
def etl_fx(
    start: str = typer.Option(..., help="Start date YYYY-MM-DD"),
    end: str = typer.Option(..., help="End date YYYY-MM-DD"),
    lakehouse: Path = typer.Option(Path("lakehouse"), help="Lakehouse root directory"),
) -> None:
    """Ingest BCB PTAX (USD/BRL) and FRED SOFR PiT benchmarks."""
    from strategy_finder.etl.fx_rates_etl import BrazilianFxRatesETL

    hashes = asyncio.run(
        BrazilianFxRatesETL(lakehouse).build_and_persist(
            date.fromisoformat(start), date.fromisoformat(end)
        )
    )
    typer.echo(json.dumps(hashes, indent=2))


@app.command("calibrate")
def calibrate(
    panel: Path = typer.Option(..., help="Real PiT base panel Parquet"),
    manifest: list[Path] = typer.Option(
        ..., help="StrategyManifest v1 YAML per variant (repeatable; CPCV needs >= 2)"
    ),
    work_dir: Path = typer.Option(Path("calibration_out")),
    trials: int = typer.Option(50, min=1, help="Trials per regime (docs/04 requires 50)"),
    usd_brl: float = typer.Option(5.5, min=0.0, help="USD/BRL rate for the ledger"),
    register: bool = typer.Option(
        False, "--register/--no-register", help="Persist hash in PostgreSQL (opt-in)"
    ),
) -> None:
    """Run the Spike-and-Recovery calibration suite and print the certification hash."""
    import polars as pl

    from strategy_finder.calibration.spike_and_recovery import (
        SpikeAndRecoveryCalibrationSuite,
        Stage08ValidatorAdapter,
    )
    from strategy_finder.stages.s06_declarative_compiler import (
        CompiledManifestSpec,
        Stage06DeclarativeCompiler,
    )
    from strategy_finder.stages.s07_research_engine import (
        MicrostructureConfig,
        NotionalMarginBracket,
    )
    from strategy_finder.stages.s08_scientific_validation import (
        Stage08ScientificValidation,
        stage08_config_for,
    )

    specs = [
        CompiledManifestSpec.from_manifest(yaml.safe_load(m.read_text("utf-8"))) for m in manifest
    ]
    spec = specs[0]
    if any(s.base_cadence != spec.base_cadence for s in specs[1:]):
        raise typer.BadParameter(
            "All calibrate variant manifests must share the same base_cadence."
        )
    real_panel = pl.read_parquet(panel)
    symbols = real_panel["symbol"].unique().to_list()
    bracket = NotionalMarginBracket(float("inf"), 0.005, 0.0, 100.0)
    suite = SpikeAndRecoveryCalibrationSuite(
        compiler=Stage06DeclarativeCompiler(),
        stage08_validator=Stage08ValidatorAdapter(
            Stage08ScientificValidation(stage08_config_for(spec.base_cadence))
        ),
        brackets_by_symbol={s: [bracket] for s in symbols},
        work_dir=work_dir,
        micro_cfg=MicrostructureConfig(usd_brl_initial_rate=usd_brl),
    )
    report = suite.run_full_calibration(real_panel, specs, trials_per_regime=trials)
    if register:
        repo, engine = _make_repo(_db_url())

        async def _persist() -> None:
            try:
                await repo.register_calibration(
                    report.calibration_hash,
                    bool(report.overall_passed),
                    {"regimes": [r.__dict__ for r in report.regimes]},
                )
            finally:
                await engine.dispose()

        asyncio.run(_persist())
    typer.echo(
        json.dumps(
            {
                "calibration_hash": report.calibration_hash,
                "overall_passed": report.overall_passed,
                "regimes": [r.__dict__ for r in report.regimes],
            },
            indent=2,
        )
    )


def _parse_symbols(symbols: str | None, symbols_file: Path | None) -> list[str]:
    values: list[str] = []
    if symbols:
        values.extend(part.strip() for part in symbols.split(",") if part.strip())
    if symbols_file is not None:
        for line in symbols_file.read_text(encoding="utf-8").splitlines():
            token = line.strip().split("#", 1)[0].strip()
            if token:
                values.append(token)
    if not values:
        raise typer.BadParameter("Provide --symbols or --symbols-file.")
    return sorted(set(values))


def _month_range(start: str, end: str) -> list[tuple[int, int]]:
    try:
        start_year, start_month = (int(part) for part in start.split("-"))
        end_year, end_month = (int(part) for part in end.split("-"))
    except ValueError as exc:
        raise typer.BadParameter(f"Months must look like YYYY-MM, got {start!r}..{end!r}.") from exc
    if (start_year, start_month) > (end_year, end_month):
        raise typer.BadParameter(f"Start month {start!r} is after end month {end!r}.")
    if not 1 <= start_month <= 12 or not 1 <= end_month <= 12:
        raise typer.BadParameter("Months must be between 01 and 12.")
    months: list[tuple[int, int]] = []
    year, month = start_year, start_month
    while (year, month) <= (end_year, end_month):
        months.append((year, month))
        month += 1
        if month > 12:
            year, month = year + 1, 1
    return months


def _partition_path(lakehouse: Path, dataset: str, symbol: str, year: int, month: int) -> Path:
    return (
        Path(lakehouse)
        / "curated_pit"
        / "exchange=binance_usdm"
        / f"dataset={dataset}"
        / f"symbol={symbol}"
        / f"year={year:04d}"
        / f"month={month:02d}"
        / "part-000.parquet"
    )


def _partition_exists(lakehouse: Path, dataset: str, symbol: str, year: int, month: int) -> bool:
    return _partition_path(lakehouse, dataset, symbol, year, month).exists()


def _partition_row_count(
    lakehouse: Path, dataset: str, symbol: str, year: int, month: int
) -> int | None:
    import polars as pl

    path = _partition_path(lakehouse, dataset, symbol, year, month)
    if not path.exists():
        return None
    return int(pl.scan_parquet(path).select(pl.len()).collect().item())


def _returns_provider(cfg: CampaignConfig) -> Any:
    import polars as pl

    from strategy_finder.orchestration.pipeline import ReturnsBundle

    def _provider(ctx: Any) -> ReturnsBundle:
        if cfg.returns_parquet:
            frame = pl.read_parquet(cfg.returns_parquet)
            matrix = frame["net_return"].to_numpy().reshape(-1, 1).astype(np.float64)
            best = 0 if matrix.shape[1] == 1 else cfg.stage08_best_variant_idx
            best = min(max(best, 0), matrix.shape[1] - 1)
            return ReturnsBundle(
                matrix=matrix,
                best_variant_idx=best,
                campaign_id=(str(ctx.campaign_id) if ctx is not None else None),
            )

        series: list[np.ndarray] = []
        liquidated: list[bool] = []
        for variant_index in cfg.variant_indices:
            path = Path(cfg.returns_dir) / f"{ctx.campaign_id}_v{variant_index:03d}_returns.parquet"
            if not path.exists():
                raise RuntimeError(f"Stage 07 returns not found: {path}")
            frame = pl.read_parquet(path)
            series.append(frame["net_return"].to_numpy().astype(np.float64))
            if "liquidated" in frame.columns:
                liquidated.append(bool(frame["liquidated"].any()))
            else:
                liquidated.append(False)
        if len({len(column) for column in series}) != 1:
            raise RuntimeError("Variant returns have different lengths; re-run Stage 07.")
        matrix = np.column_stack(series)

        winner_path = Path(cfg.returns_dir) / f"{ctx.campaign_id}_winner.json"
        if winner_path.exists():
            payload = json.loads(winner_path.read_text(encoding="utf-8"))
            position = int(payload.get("best_variant_position", -1))
            if 0 <= position < matrix.shape[1]:
                return ReturnsBundle(
                    matrix=matrix,
                    best_variant_idx=position,
                    campaign_id=(str(ctx.campaign_id) if ctx is not None else None),
                )

        def _sharpe(column: np.ndarray) -> float:
            tail = column[1:]
            std = float(np.std(tail, ddof=1)) if tail.size > 1 else 0.0
            return float(np.mean(tail) / std) if std > 1e-12 else 0.0

        survivors = [i for i, flag in enumerate(liquidated) if not flag] or list(range(len(series)))
        best = max(survivors, key=lambda i: _sharpe(series[i]))
        return ReturnsBundle(
            matrix=matrix,
            best_variant_idx=best,
            campaign_id=(str(ctx.campaign_id) if ctx is not None else None),
        )

    return _provider


def _emit_run_alerts(metrics: Any, cfg: Any) -> list[dict[str, Any]]:
    from strategy_finder.orchestration.metrics import AlertThresholds

    thresholds = cfg.alert_thresholds() if hasattr(cfg, "alert_thresholds") else AlertThresholds()
    alerts = metrics.alerts(thresholds)
    for alert in alerts:
        logger.warning("run_alert", **alert)
    return [dict(a) for a in alerts]


def _embargo_from_manifest(manifest_doc: dict[str, Any]) -> int | None:
    """CPCV embargo = 2 * max holding bars declared in the manifest exits."""
    import re as _re

    from strategy_finder.stages.s08_scientific_validation import derive_embargo_bars

    text = str(manifest_doc)
    matches = [int(m) for m in _re.findall(r"holding_bars\s*>=\s*(\d+)", text)]
    if not matches:
        return None
    return derive_embargo_bars(max(matches))


def _build_deps(config: CampaignConfig | dict[str, Any], repo: Any = None) -> Any:
    from strategy_finder.adapters.duckdb_parquet_store import DuckDBParquetLakehouse
    from strategy_finder.adapters.ssh_signer import SshManifestSigner
    from strategy_finder.etl.fx_rates_etl import load_macro_snapshot
    from strategy_finder.orchestration.file_store import (
        CachePanelLoader,
        FileManifestStore,
        StaticManifestBuilder,
        utc_from_iso,
    )
    from strategy_finder.orchestration.pipeline import PipelineDependencies
    from strategy_finder.stages.s01_economic_intelligence import (
        HttpJsonLiteratureCatalog,
        JsonLiteratureCatalog,
    )
    from strategy_finder.stages.s03_feasibility import FeasibilityInput
    from strategy_finder.stages.s06_declarative_compiler import Stage06DeclarativeCompiler
    from strategy_finder.stages.s07_research_engine import (
        MicrostructureConfig,
        NotionalMarginBracket,
        Stage07UniversalResearchEngine,
    )
    from strategy_finder.stages.s08_scientific_validation import (
        Stage08ScientificValidation,
        stage08_config_for,
    )
    from strategy_finder.stages.s09_economic_qualification import BRLAccountingInputs
    from strategy_finder.stages.s10_decision_knowledge import Stage10DecisionKnowledge

    cfg = config if isinstance(config, CampaignConfig) else CampaignConfig.model_validate(config)
    root = Path(cfg.lakehouse_root)
    # The panel cadence fixes how a per-bar Sharpe is annualised; the manifest is
    # the only place that declares it.
    manifest_doc = yaml.safe_load(Path(cfg.manifest_path).read_text("utf-8")) or {}
    cadence = (manifest_doc.get("universe_and_clock") or {}).get("base_cadence", "5m")
    store = FileManifestStore(
        manifest_path=Path(cfg.manifest_path),
        cache_dir=Path(cfg.cache_dir),
        start_utc=utc_from_iso(cfg.manifest_start_utc),
        end_utc=utc_from_iso(cfg.manifest_end_utc),
    )
    compiler = Stage06DeclarativeCompiler(
        lakehouse=DuckDBParquetLakehouse(
            root,
            memory_limit=cfg.duckdb_memory_limit,
            threads=cfg.duckdb_threads,
            preserve_insertion_order=cfg.duckdb_preserve_insertion_order,
        ),
        manifest_store=store,
    )
    if not cfg.brackets:
        # Fail closed: a permissive synthetic 100x bracket would understate
        # maintenance margin for every symbol (docs/07 tier ladders are real).
        raise ValueError(
            "Campaign config must define per-symbol margin brackets (brackets:); "
            "refusing to simulate with a synthetic default bracket."
        )
    brackets = cfg.brackets
    brackets_by_symbol: dict[str, list[NotionalMarginBracket]] = {}
    for symbol, tiers in brackets.items():
        brackets_by_symbol[symbol] = [
            NotionalMarginBracket(
                float("inf") if tier.notional_cap_usdt is None else float(tier.notional_cap_usdt),
                float(tier.mmr),
                float(tier.ma),
                float(tier.max_leverage),
            )
            for tier in tiers
        ]
    macro_overrides = None
    if cfg.derive_econ_from_sim:
        macro_overrides = load_macro_snapshot(
            cfg.macro_lakehouse_root or cfg.lakehouse_root,
            utc_from_iso(cfg.manifest_start_utc).date(),
            utc_from_iso(cfg.manifest_end_utc).date(),
        )

    sim_usd_brl = float(cfg.usd_brl_rate)
    if macro_overrides and macro_overrides.get("usd_brl_entry_ask"):
        sim_usd_brl = float(macro_overrides["usd_brl_entry_ask"])
    _exec_policy = manifest_doc.get("execution_policy") or {}
    _sizing = (manifest_doc.get("signal_and_sizing") or {}).get("sizing") or {}
    engine = Stage07UniversalResearchEngine(
        data_loader=CachePanelLoader(Path(cfg.cache_dir)),
        brackets_by_symbol=brackets_by_symbol,
        output_dir=Path(cfg.returns_dir),
        micro_cfg=MicrostructureConfig(
            usd_brl_initial_rate=sim_usd_brl,
            max_slippage_bps=_exec_policy.get("max_slippage_bps"),
            max_book_participation=_exec_policy.get("max_book_participation"),
            fallback_action=_exec_policy.get("fallback_action"),
            reduce_only_on_exit=bool(_exec_policy.get("reduce_only_on_exit", False)),
            min_notional_buffer_mult=float(_sizing.get("min_notional_buffer_mult", 1.0)),
        ),
        variant_indices=cfg.variant_indices,
    )
    signer = SshManifestSigner(
        private_key_path=Path(cfg.signer_private_key).expanduser(),
        allowed_signers_file=Path(cfg.allowed_signers).expanduser(),
    )
    from strategy_finder.stages.s01_economic_intelligence import LiteratureSource

    literature_source: LiteratureSource | None = None
    if cfg.literature_catalog:
        literature_source = JsonLiteratureCatalog(Path(cfg.literature_catalog))
    elif cfg.literature_url:
        literature_source = HttpJsonLiteratureCatalog(cfg.literature_url)

    feasibility_contracts = None
    if cfg.feasibility_from_lakehouse:
        from strategy_finder.adapters.contract_specs import load_exchange_contract_specs

        feasibility_contracts = load_exchange_contract_specs(
            cfg.lakehouse_root,
            cadence,
            memory_limit=cfg.duckdb_memory_limit,
            threads=cfg.duckdb_threads,
        )

    deps = PipelineDependencies(
        feasibility_contracts=feasibility_contracts,
        intelligence_brief=cfg.intelligence.to_brief() if cfg.intelligence else None,
        literature_source=literature_source,
        hypothesis_catalog=repo,
        discovery_limit=cfg.discovery_limit,
        calibration_lookup=repo.is_calibration_passed if repo is not None else None,
        feasibility_input=FeasibilityInput(**cfg.feasibility.model_dump()),
        planned_bars=cfg.planned_bars,
        min_required_bars=cfg.min_required_bars,
        dataset_merkle_root=cfg.dataset_merkle_root,
        dataset_paths=[Path(p) for p in cfg.dataset_paths] or None,
        calibration_hash=cfg.calibration_hash,
        calibration_passed=cfg.calibration_passed,
        compiler=compiler,
        engine=engine,
        stage08_validator=Stage08ScientificValidation(stage08_config_for(cadence)),
        stage08_embargo_bars=_embargo_from_manifest(manifest_doc),
        target_cadence=cadence,
        econ_inputs=BRLAccountingInputs(**cfg.econ.model_dump()),
        stage10=Stage10DecisionKnowledge(
            manifest_builder=StaticManifestBuilder(Path(cfg.production_manifest)),
            signer=signer,
        ),
        stage08_returns_provider=_returns_provider(cfg),
        stage08_best_variant_idx=cfg.stage08_best_variant_idx,
        stage08_historical_trials=cfg.stage08_historical_trials,
        stage08_historical_trials_provider=(
            (lambda ctx: repo.sum_historical_trials(ctx.campaign_id)) if repo is not None else None
        ),
        stage08_perturbed_oos_sharpe=cfg.stage08_perturbed_oos_sharpe,
        derive_econ_from_sim=cfg.derive_econ_from_sim,
        macro_overrides=macro_overrides,
    )
    return deps


@app.command("discover-hypotheses")
def discover_hypotheses(
    config: Path = typer.Option(..., help="Campaign dependency YAML"),
) -> None:
    """Run Stage 01 -> Stage 02 and persist the EVOI-ranked hypotheses."""
    from strategy_finder.domain.state_machine import CampaignContext, CampaignState
    from strategy_finder.orchestration.pipeline import build_stage_registry

    cfg = load_campaign_config(config)
    repo, engine = _make_repo(_db_url())

    async def _run() -> Any:
        try:
            deps = _build_deps(cfg, repo)
            registry = build_stage_registry(deps)
            ctx = CampaignContext(
                campaign_id=uuid4(),
                hypothesis_id=uuid4(),
                current_state=CampaignState.INTELLIGENCE_DRAFT,
                last_evidence_hash="0" * 64,
                initial_capital_brl=0.0,
                allocated_compute_budget_sec=0.0,
                consumed_compute_sec=0.0,
            )
            from typing import cast as _cast

            outcome = _cast(Any, registry[CampaignState.INTELLIGENCE_DRAFT]).execute(ctx)
            if inspect.isawaitable(outcome):
                outcome = await outcome
            return outcome
        finally:
            await engine.dispose()

    outcome = asyncio.run(_run())
    typer.echo(json.dumps(outcome.evidence_payload, indent=2))


@app.command("create-campaign")
def create_campaign(
    hypothesis_code: str = typer.Option(..., help="Existing hypothesis code"),
    initial_capital_brl: float = typer.Option(5000.0, help="Initial capital in BRL"),
    compute_budget_sec: float = typer.Option(3600.0, help="Compute budget in seconds"),
) -> None:
    """Create a campaign pinned to an already-registered hypothesis."""
    repo, engine = _make_repo(_db_url())

    async def _run() -> UUID:
        try:
            created = await repo.create_campaign(
                hypothesis_code,
                initial_capital_brl=initial_capital_brl,
                allocated_compute_budget_sec=compute_budget_sec,
            )
            return UUID(str(created))
        finally:
            await engine.dispose()

    campaign_id = asyncio.run(_run())
    typer.echo(
        json.dumps(
            {
                "campaign_id": str(campaign_id),
                "hypothesis_code": hypothesis_code,
                "initial_capital_brl": initial_capital_brl,
                "allocated_compute_budget_sec": compute_budget_sec,
            },
            indent=2,
        )
    )


@app.command("run-campaign")
def run_campaign(
    campaign_id: str = typer.Option(..., help="Campaign UUID"),
    config: Path = typer.Option(..., help="Campaign dependency YAML"),
) -> None:
    """Execute the deterministic 10-stage pipeline until a terminal state or SHADOW."""
    from strategy_finder.orchestration.metrics import RunMetrics
    from strategy_finder.orchestration.pipeline import build_stage_registry
    from strategy_finder.orchestration.runner import ScientificPipelineRunner

    cfg = load_campaign_config(config)
    metrics = RunMetrics()

    async def _run() -> Any:
        repo, engine = _make_repo(_db_url())
        try:
            deps = _build_deps(cfg, repo)
            runner = ScientificPipelineRunner(
                repo, cast(Any, build_stage_registry(deps)), metrics=metrics
            )
            return await runner.run_campaign_until_stop(UUID(campaign_id))
        finally:
            await engine.dispose()

    ctx = asyncio.run(_run())
    alerts = _emit_run_alerts(metrics, cfg)
    typer.echo(
        json.dumps(
            {
                "campaign_id": str(ctx.campaign_id),
                "state": ctx.current_state.value,
                "evidence_hash": ctx.last_evidence_hash,
                "consumed_compute_sec": ctx.consumed_compute_sec,
                "metrics": metrics.snapshot(),
                "alerts": alerts,
            },
            indent=2,
        )
    )


@app.command("run-queue")
def run_queue(
    config: Path = typer.Option(..., help="Campaign dependency YAML"),
    limit: int = typer.Option(10, min=1, help="Campaigns per iteration"),
    iterations: int = typer.Option(1, min=1, help="Polling iterations"),
    sleep_seconds: float = typer.Option(60.0, min=0.0, help="Delay between iterations"),
    until_empty: bool = typer.Option(
        False, "--until-empty", help="Keep polling until no runnable campaign remains"
    ),
) -> None:
    """Run every campaign still inside the autonomous pipeline.

    Use ``--until-empty`` as a worker loop: it polls the queue, drains every
    runnable campaign and exits only when the queue is empty.
    """
    from strategy_finder.orchestration.metrics import RunMetrics
    from strategy_finder.orchestration.pipeline import build_stage_registry
    from strategy_finder.orchestration.runner import ScientificPipelineRunner

    cfg = load_campaign_config(config)
    metrics = RunMetrics()

    async def _run() -> list[dict[str, Any]]:
        repo, engine = _make_repo(_db_url())
        results: list[dict[str, Any]] = []
        try:
            iteration = 0
            while True:
                campaign_ids = await repo.list_runnable_campaigns(limit)
                if not campaign_ids:
                    break
                if not until_empty and iteration >= iterations:
                    break
                for campaign_id in campaign_ids:
                    deps = _build_deps(cfg, repo)
                    runner = ScientificPipelineRunner(
                        repo, cast(Any, build_stage_registry(deps)), metrics=metrics
                    )
                    ctx = await runner.run_campaign_until_stop(campaign_id)
                    results.append(
                        {
                            "campaign_id": str(ctx.campaign_id),
                            "state": ctx.current_state.value,
                            "evidence_hash": ctx.last_evidence_hash,
                        }
                    )
                iteration += 1
                if until_empty and len(campaign_ids) < limit:
                    # Short batch => queue drained; do not sleep a full
                    # interval before the empty poll that ends the drain.
                    break
                if until_empty or iteration < iterations:
                    await asyncio.sleep(sleep_seconds)
        finally:
            await engine.dispose()
        return results

    results = asyncio.run(_run())
    alerts = _emit_run_alerts(metrics, cfg)
    typer.echo(
        json.dumps(
            {"campaigns": results, "metrics": metrics.snapshot(), "alerts": alerts},
            indent=2,
        )
    )


async def _doctor_db_probe(url: str) -> dict[str, Any]:
    """Read-only DB probe for `doctor`: schema version + catalog counters."""
    from sqlalchemy import text as _text
    from sqlalchemy.ext.asyncio import create_async_engine

    engine = create_async_engine(url, pool_pre_ping=True)
    try:
        async with engine.connect() as conn:
            version = (
                await conn.execute(_text("SELECT version_num FROM alembic_version LIMIT 1"))
            ).scalar_one_or_none()
            campaigns = (
                await conn.execute(_text("SELECT COUNT(*) FROM research_campaigns"))
            ).scalar_one()
            calibrations = (
                await conn.execute(
                    _text("SELECT COUNT(*) FROM calibration_registry WHERE overall_passed")
                )
            ).scalar_one()
        return {
            "reachable": True,
            "schema_version": version,
            "campaigns": int(campaigns),
            "calibrations_passed": int(calibrations),
        }
    finally:
        await engine.dispose()


@app.command("doctor")
def doctor(
    config: Path | None = typer.Option(None, help="Campaign YAML to validate"),
    lakehouse: Path = typer.Option(Path("lakehouse"), help="Lakehouse root to probe"),
) -> None:
    """Operator readiness probe: config, DB, lakehouse partitions, signer keys.

    Prints a JSON report; exits 1 when any critical check fails.  Never
    prints credentials and never writes to the database.
    """
    checks: dict[str, Any] = {}
    cfg = None
    if config is not None:
        try:
            cfg = load_campaign_config(config)
            checks["config"] = {"ok": True, "path": str(config)}
        except Exception as exc:  # noqa: BLE001 - doctor reports, does not raise
            checks["config"] = {"ok": False, "detail": f"{type(exc).__name__}: {exc}"}
    else:
        checks["config"] = {"ok": True, "detail": "not provided"}

    try:
        db_url: str | None = _db_url()
        checks["database_url"] = {"ok": True, "detail": "configured"}
    except RuntimeError as exc:
        db_url = None
        checks["database_url"] = {"ok": False, "detail": str(exc)}

    if db_url is not None:
        try:
            checks["database"] = {"ok": True, **asyncio.run(_doctor_db_probe(db_url))}
        except Exception as exc:  # noqa: BLE001 - reported below, exit code signals failure
            checks["database"] = {"ok": False, "detail": f"{type(exc).__name__}: {exc}"}
    else:
        checks["database"] = {"ok": False, "detail": "not attempted (no URL)"}

    base = Path(lakehouse) / "curated_pit" / "exchange=binance_usdm"
    partition_counts = {
        ds: len(list(base.glob(f"dataset={ds}/**/*.parquet")))
        for ds in ("klines_1m", "mark_index_1m", "book_ticker", "funding", "exchange_info")
    }
    core_ok = all(partition_counts[ds] > 0 for ds in ("klines_1m", "mark_index_1m", "funding"))
    checks["lakehouse"] = {"ok": core_ok, "partitions": partition_counts}

    if cfg is not None:
        signer_key = Path(cfg.signer_private_key).expanduser()
        allowed = Path(cfg.allowed_signers).expanduser()
        checks["signer"] = {
            "ok": signer_key.exists() and allowed.exists(),
            "private_key_exists": signer_key.exists(),
            "allowed_signers_exists": allowed.exists(),
        }
    else:
        checks["signer"] = {"ok": True, "detail": "not checked (no config)"}

    all_ok = all(bool(c.get("ok")) for c in checks.values())
    typer.echo(json.dumps({"ok": all_ok, "checks": checks}, indent=2, default=str))
    if not all_ok:
        raise typer.Exit(code=1)


@app.command("report")
def report(
    campaign_id: str = typer.Option(..., help="Campaign UUID"),
    include_manifest: bool = typer.Option(
        False, "--include-manifest", help="Include the signed manifest YAML"
    ),
) -> None:
    """Print the full audit report (transitions + gate evidence) for a campaign."""
    repo, engine = _make_repo(_db_url())

    async def _run() -> dict[str, Any]:
        try:
            report_data: dict[str, Any] = await repo.campaign_report(
                UUID(campaign_id), include_manifest=include_manifest
            )
            return report_data
        finally:
            await engine.dispose()

    result = asyncio.run(_run())
    typer.echo(json.dumps(result, indent=2, default=str))


@app.command("ratify-prod")
def ratify_prod(
    campaign_id: str = typer.Option(..., help="Campaign UUID"),
    manifest: Path = typer.Option(..., help="Signed manifest YAML"),
    signature: Path = typer.Option(..., help="Human SSH signature blob"),
    identity: str = typer.Option(..., help="Signer identity in allowed_signers"),
    capital_brl: float = typer.Option(..., min=5000.0, help="Ratified capital ceiling in BRL"),
    allowed_signers: Path = typer.Option(
        Path("~/.ssh/allowed_signers").expanduser(), help="allowed_signers file"
    ),
) -> None:
    """Verify BOTH signatures over the same digest and promote SHADOW -> PRODUCTION.

    docs/12/14: PRODUCTION requires the compiler signature issued at
    Stage 10 (stored in the governance catalog) *and* the human
    ratification over the identical manifest bytes.  The capital ceiling
    is bound cryptographically because ratification refuses any manifest
    whose ``metadata.allocated_capital_brl`` differs from ``--capital-brl``.
    """
    from strategy_finder.adapters.ssh_signer import (
        SignedManifestEnvelope,
        SshManifestSigner,
    )
    from strategy_finder.domain.state_machine import CampaignState, StageOutcome
    from strategy_finder.domain.taxonomy import FailureTaxonomy

    signer = SshManifestSigner(allowed_signers_file=allowed_signers)
    manifest_yaml = manifest.read_text("utf-8")
    env = SignedManifestEnvelope(
        payload_sha256=signer.compute_canonical_sha256(manifest_yaml.encode("utf-8")),
        signer_identity=identity,
        namespace=SshManifestSigner.PRODUCTION_NAMESPACE,
        signature_blob=signature.read_text("utf-8").strip(),
    )
    if not signer.verify_manifest_signature(manifest_yaml, env):
        raise typer.BadParameter("Invalid human SSH ratification signature.")

    document = yaml.safe_load(manifest_yaml) or {}
    metadata = document.get("metadata") or {}
    artifact_id = str(metadata.get("artifact_id") or "")
    if not artifact_id:
        raise typer.BadParameter("Manifest metadata.artifact_id is required.")
    manifest_capital = metadata.get("allocated_capital_brl")
    if manifest_capital is None or float(manifest_capital) != float(capital_brl):
        raise typer.BadParameter(
            "Manifest metadata.allocated_capital_brl must be present and equal "
            f"--capital-brl ({capital_brl:g}); refusing to ratify an unbound ceiling."
        )

    repo, engine = _make_repo(_db_url())

    async def _promote() -> Any:
        try:
            ctx = await repo.load_campaign(UUID(campaign_id))
            if ctx.current_state != CampaignState.ADMITTED_SHADOW:
                raise typer.BadParameter(
                    f"Campaign must be in 10_ADMITTED_SHADOW, found {ctx.current_state.value}"
                )
            row = await repo.fetch_admitted_strategy(artifact_id)
            if row is None:
                raise typer.BadParameter(
                    f"No admitted strategy found for artifact '{artifact_id}'."
                )
            if str(row["campaign_id"]) != str(ctx.campaign_id):
                raise typer.BadParameter("Admitted artifact is bound to a different campaign.")
            if str(row["manifest_sha256"]) != env.payload_sha256:
                raise typer.BadParameter(
                    "Manifest digest does not match the admitted (compiler-signed) "
                    "manifest in the catalog; refusing promotion."
                )
            compiler_blob = row.get("compiler_signature_blob") or row.get("ssh_signature_blob")
            compiler_identity = (
                row.get("compiler_signer_identity") or "strategy-finder-compiler@local"
            )
            if not compiler_blob:
                raise typer.BadParameter("Admitted artifact has no compiler signature.")
            compiler_env = SignedManifestEnvelope(
                payload_sha256=str(row["manifest_sha256"]),
                signer_identity=str(compiler_identity),
                namespace=SshManifestSigner.COMPILER_NAMESPACE,
                signature_blob=str(compiler_blob),
            )
            if not signer.verify_manifest_signature(str(row["manifest_yaml"]), compiler_env):
                raise typer.BadParameter(
                    "Stored compiler signature does not verify over the admitted manifest."
                )
            await repo.ratify_admitted_strategy(
                artifact_id=artifact_id,
                human_signature_blob=env.signature_blob,
                human_signer_identity=identity,
                allocated_capital_brl=capital_brl,
            )
            return await repo.commit_stage(
                ctx.campaign_id,
                ctx.current_state,
                StageOutcome(
                    next_state=CampaignState.ADMITTED_PRODUCTION,
                    failure_taxonomy=FailureTaxonomy.NONE,
                    evidence_payload={
                        "manifest_sha256": env.payload_sha256,
                        "allocated_capital_brl": capital_brl,
                        "human_signer_identity": identity,
                        "compiler_signer_identity": str(compiler_identity),
                    },
                ),
                actor=identity,
            )
        finally:
            await engine.dispose()

    ctx = asyncio.run(_promote())
    typer.echo(f"Promoted campaign {ctx.campaign_id} to {ctx.current_state.value}.")


if __name__ == "__main__":
    app()
