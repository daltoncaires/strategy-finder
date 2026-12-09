"""Typer CLI entrypoint for Strategy Finder."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

import typer
import yaml

app = typer.Typer(
    name="strategy-finder",
    help="Autonomous Economic Discovery Engine for Binance USD-M Futures.",
    no_args_is_help=True,
)


def _db_url() -> str:
    return os.environ.get(
        "STRATEGY_FINDER_DB_URL",
        "postgresql+asyncpg://postgres:postgres@localhost:5432/strategy_finder",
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

    cfg = Config("alembic.ini")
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
) -> None:
    """Ingest Binance USD-M PiT data (klines, mark, funding, book, metrics).

    Use --l2-depth-root to replace the L1 depth proxy with L2 snapshots stored as
    symbol=/year=/month= Parquet partitions (timestamp_us, symbol, side, price,
    qty). Rows without an L2 snapshot keep depth_source='L1_PROXY'.
    """
    from strategy_finder.etl.binance_usdm_etl import BinanceUsdmVisionETL
    from strategy_finder.etl.book_depth import ParquetL2DepthSource

    source = ParquetL2DepthSource(l2_depth_root) if l2_depth_root else None
    records = asyncio.run(
        BinanceUsdmVisionETL(lakehouse, l2_depth_source=source).ingest_month(
            symbol, year, month
        )
    )
    for r in records:
        typer.echo(
            f"{r.dataset} {r.symbol} {r.year}-{r.month:02d} "
            f"rows={r.row_count} sha={r.sha256[:12]}"
        )


@app.command("etl-brl-macro")
def etl_brl_macro(
    start: str = typer.Option(..., help="Start date YYYY-MM-DD"),
    end: str = typer.Option(..., help="End date YYYY-MM-DD"),
    lakehouse: Path = typer.Option(Path("lakehouse"), help="Lakehouse root directory"),
) -> None:
    """Ingest BCB SGS 11/432 and Tesouro Selic PiT benchmarks."""
    from datetime import date

    from strategy_finder.etl.brl_macro_etl import BrazilianMacroBenchmarkETL

    hashes = asyncio.run(
        BrazilianMacroBenchmarkETL(lakehouse).build_and_persist_benchmarks(
            date.fromisoformat(start), date.fromisoformat(end)
        )
    )
    typer.echo(json.dumps(hashes, indent=2))


@app.command("calibrate")
def calibrate(
    panel: Path = typer.Option(..., help="Real PiT base panel Parquet"),
    manifest: Path = typer.Option(..., help="StrategyManifest v1 YAML (variant spec)"),
    work_dir: Path = typer.Option(Path("calibration_out")),
    trials: int = typer.Option(10, min=1, help="Trials per regime"),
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

    spec = CompiledManifestSpec.model_validate(yaml.safe_load(manifest.read_text("utf-8")))
    real_panel = pl.read_parquet(panel)
    symbols = real_panel["symbol"].unique().to_list()
    bracket = NotionalMarginBracket(float("inf"), 0.005, 0.0, 100.0)
    suite = SpikeAndRecoveryCalibrationSuite(
        compiler=Stage06DeclarativeCompiler(),
        stage08_validator=Stage08ValidatorAdapter(),
        brackets_by_symbol={s: [bracket] for s in symbols},
        work_dir=work_dir,
        micro_cfg=MicrostructureConfig(usd_brl_initial_rate=5.5),
    )
    report = suite.run_full_calibration(real_panel, [spec], trials_per_regime=trials)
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


def _build_deps(config: dict[str, Any]) -> Any:
    import numpy as np

    from strategy_finder.adapters.duckdb_parquet_store import DuckDBParquetLakehouse
    from strategy_finder.adapters.ssh_signer import SshManifestSigner
    from strategy_finder.orchestration.file_store import (
        CachePanelLoader,
        FileManifestStore,
        StaticManifestBuilder,
        utc_from_iso,
    )
    from strategy_finder.orchestration.pipeline import PipelineDependencies
    from strategy_finder.stages.s01_economic_intelligence import (
        HttpJsonLiteratureCatalog,
        IntelligenceBrief,
        JsonLiteratureCatalog,
    )
    from strategy_finder.stages.s03_feasibility import FeasibilityInput
    from strategy_finder.stages.s06_declarative_compiler import Stage06DeclarativeCompiler
    from strategy_finder.stages.s07_research_engine import (
        MicrostructureConfig,
        NotionalMarginBracket,
        Stage07UniversalResearchEngine,
    )
    from strategy_finder.stages.s08_scientific_validation import Stage08ScientificValidation
    from strategy_finder.stages.s09_economic_qualification import BRLAccountingInputs
    from strategy_finder.stages.s10_decision_knowledge import Stage10DecisionKnowledge

    root = Path(config.get("lakehouse_root", "lakehouse"))
    store = FileManifestStore(
        manifest_path=Path(config["manifest_path"]),
        cache_dir=Path(config.get("cache_dir", "cache")),
        start_utc=utc_from_iso(config["manifest_start_utc"]),
        end_utc=utc_from_iso(config["manifest_end_utc"]),
    )
    compiler = Stage06DeclarativeCompiler(
        lakehouse=DuckDBParquetLakehouse(root), manifest_store=store
    )
    brackets = config.get("brackets") or {
        "default": [{"notional_cap_usdt": None, "mmr": 0.005, "ma": 0.0, "max_leverage": 100.0}]
    }
    brackets_by_symbol: dict[str, list[NotionalMarginBracket]] = {}
    for sym, tiers in brackets.items():
        brackets_by_symbol[sym] = [
            NotionalMarginBracket(
                float("inf")
                if t.get("notional_cap_usdt") is None
                else float(t["notional_cap_usdt"]),
                float(t["mmr"]),
                float(t["ma"]),
                float(t["max_leverage"]),
            )
            for t in tiers
        ]
    cache_dir = Path(config.get("cache_dir", "cache"))
    engine = Stage07UniversalResearchEngine(
        data_loader=CachePanelLoader(cache_dir),
        brackets_by_symbol=brackets_by_symbol,
        output_dir=Path(config.get("returns_dir", "returns")),
        micro_cfg=MicrostructureConfig(usd_brl_initial_rate=float(config["usd_brl_rate"])),
        variant_indices=config.get("variant_indices", [0]),
    )
    signer = SshManifestSigner(
        private_key_path=Path(config["signer_private_key"]).expanduser(),
        allowed_signers_file=Path(config["allowed_signers"]).expanduser(),
    )
    returns_path = config.get("returns_parquet")

    def _returns_provider(_ctx: Any) -> Any:
        import polars as pl

        if not returns_path:
            raise RuntimeError("Config must provide 'returns_parquet' for Stage 08.")
        df = pl.read_parquet(returns_path)
        return df["net_return"].to_numpy().reshape(-1, 1).astype(np.float64)

    literature_source = None
    if config.get("literature_catalog"):
        literature_source = JsonLiteratureCatalog(Path(config["literature_catalog"]))
    elif config.get("literature_url"):
        literature_source = HttpJsonLiteratureCatalog(str(config["literature_url"]))

    return PipelineDependencies(
        intelligence_brief=(
            IntelligenceBrief(**config["intelligence"]) if config.get("intelligence") else None
        ),
        literature_source=literature_source,
        feasibility_input=FeasibilityInput(**config["feasibility"]),
        planned_bars=int(config["planned_bars"]),
        dataset_merkle_root=config.get("dataset_merkle_root"),
        dataset_paths=[Path(p) for p in config.get("dataset_paths", [])] or None,
        calibration_hash=config["calibration_hash"],
        calibration_passed=bool(config["calibration_passed"]),
        compiler=compiler,
        engine=engine,
        stage08_validator=Stage08ScientificValidation(),
        econ_inputs=BRLAccountingInputs(**config["econ"]),
        stage10=Stage10DecisionKnowledge(
            manifest_builder=StaticManifestBuilder(Path(config["production_manifest"])),
            signer=signer,
        ),
        stage08_returns_provider=_returns_provider,
        stage08_best_variant_idx=int(config.get("stage08_best_variant_idx", 0)),
        stage08_historical_trials=int(config.get("stage08_historical_trials", 0)),
    )


@app.command("run-campaign")
def run_campaign(
    campaign_id: str = typer.Option(..., help="Campaign UUID"),
    config: Path = typer.Option(..., help="Campaign dependency YAML"),
) -> None:
    """Execute the deterministic 10-stage pipeline until a terminal state or SHADOW."""
    from uuid import UUID

    from strategy_finder.orchestration.pipeline import build_stage_registry
    from strategy_finder.orchestration.runner import ScientificPipelineRunner

    deps = _build_deps(yaml.safe_load(config.read_text("utf-8")))
    repo, engine = _make_repo(_db_url())

    async def _run() -> Any:
        try:
            runner = ScientificPipelineRunner(repo, build_stage_registry(deps))
            return await runner.run_campaign_until_stop(UUID(campaign_id))
        finally:
            await engine.dispose()

    ctx = asyncio.run(_run())
    typer.echo(
        json.dumps(
            {
                "campaign_id": str(ctx.campaign_id),
                "state": ctx.current_state.value,
                "evidence_hash": ctx.last_evidence_hash,
                "consumed_compute_sec": ctx.consumed_compute_sec,
            },
            indent=2,
        )
    )


@app.command("ratify-prod")
def ratify_prod(
    campaign_id: str = typer.Option(..., help="Campaign UUID"),
    manifest: Path = typer.Option(..., help="Signed manifest YAML"),
    signature: Path = typer.Option(..., help="Human SSH signature blob"),
    identity: str = typer.Option(..., help="Signer identity in allowed_signers"),
    capital_brl: float = typer.Option(..., help="Ratified capital ceiling in BRL"),
    allowed_signers: Path = typer.Option(
        Path("~/.ssh/allowed_signers").expanduser(), help="allowed_signers file"
    ),
) -> None:
    """Verify the human SSH co-signature and promote SHADOW -> PRODUCTION."""
    from uuid import UUID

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

    artifact_id = str(yaml.safe_load(manifest_yaml)["metadata"]["artifact_id"])
    repo, engine = _make_repo(_db_url())

    async def _promote() -> Any:
        try:
            ctx = await repo.load_campaign(UUID(campaign_id))
            if ctx.current_state != CampaignState.ADMITTED_SHADOW:
                raise typer.BadParameter(
                    f"Campaign must be in 10_ADMITTED_SHADOW, found {ctx.current_state.value}"
                )
            await repo.register_admitted_strategy(
                artifact_id=artifact_id,
                campaign_id=ctx.campaign_id,
                manifest_yaml=manifest_yaml,
                manifest_sha256=env.payload_sha256,
                ssh_signature_blob=env.signature_blob,
                deployment_stage="PRODUCTION",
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
