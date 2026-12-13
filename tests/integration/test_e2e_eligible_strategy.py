"""End-to-end eligibility proof: synthetic PiT lakehouse with a causal edge
(funding-extreme mean reversion) driven through the real pipeline
(Stages 03-10, DuckDB panel, PostgreSQL governance, SSH signing) until
campaigns reach 10_ADMITTED_SHADOW with a signed StrategyManifest.

Opt-in via STRATEGY_FINDER_TEST_DB_URL (same gate as the repo live tests).
The calibration registry entry comes from a genuine in-test
Spike-and-Recovery suite run (injector + compiler + engine + Stage 08
validator, docs/04 canonical bands) whose hash is registered before the
campaign starts; every gate then executes for real.  Runtime is a few
minutes because the suite replays 4 regimes x 10 trials.
"""

from __future__ import annotations

import os
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import numpy as np
import polars as pl
import pytest
import yaml
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from strategy_finder.adapters.duckdb_parquet_store import DuckDBParquetLakehouse
from strategy_finder.adapters.postgres_repo import PostgresGovernanceRepository
from strategy_finder.adapters.ssh_signer import SignedManifestEnvelope, SshManifestSigner
from strategy_finder.domain.state_machine import CampaignState
from strategy_finder.orchestration import cli as cli_mod
from strategy_finder.orchestration.pipeline import build_stage_registry
from strategy_finder.orchestration.runner import ScientificPipelineRunner
from strategy_finder.stages.s02_hypothesis_factory import CandidateHypothesisBlueprint
from strategy_finder.stages.s06_declarative_compiler import (
    CompiledManifestSpec,
    Stage06DeclarativeCompiler,
)

DB_URL = os.environ.get("STRATEGY_FINDER_TEST_DB_URL")
pytestmark = pytest.mark.skipif(not DB_URL, reason="STRATEGY_FINDER_TEST_DB_URL is not configured")

REPO_ROOT = Path(__file__).resolve().parents[2]
START = datetime(2026, 1, 1, tzinfo=UTC)
END = datetime(2026, 1, 31, tzinfo=UTC)
GEN_START = datetime(2025, 12, 29, tzinfo=UTC)
SYMBOLS = {"BTCUSDT": 100.0, "ETHUSDT": 10.0}
FUNDING_PATTERN = [-0.002, 0.0004, 0.0004, 0.0004, 0.002, 0.0004, 0.0004, 0.0004]


def _funding_schedule() -> list[tuple[datetime, float]]:
    schedule = []
    ts = GEN_START - timedelta(hours=8)
    idx = 0
    while ts < END:
        schedule.append((ts, FUNDING_PATTERN[idx % len(FUNDING_PATTERN)]))
        ts += timedelta(hours=8)
        idx += 1
    return schedule


def _generate_lakehouse(root: Path) -> None:
    """Write ETL-layout partitions (klines/mark/book/funding) with edge."""
    base = root / "curated_pit" / "exchange=binance_usdm"
    funding = _funding_schedule()
    funding_ts_us = np.array([int(t.timestamp() * 1e6) for t, _ in funding])
    funding_rates = np.array([r for _, r in funding])

    for sym_idx, (symbol, base_price) in enumerate(SYMBOLS.items()):
        rng = np.random.default_rng(100 + sym_idx)
        n_minutes = int((END - GEN_START).total_seconds() // 60)
        open_us = np.arange(n_minutes, dtype=np.int64) * 60_000_000 + int(
            GEN_START.timestamp() * 1e6
        )
        # Drift: after extreme funding, price mean-reverts for 30 minutes.
        # Extremes are rare (every 32h): a circularly rolled null therefore
        # has only ~1.5% alignment probability per episode, which is what
        # makes the Spike-and-Recovery specificity check meaningful.
        drift = np.zeros(n_minutes)
        for f_idx, rate in enumerate(funding_rates):
            if abs(rate) < 0.002:
                continue
            f_start = int((funding_ts_us[f_idx] - int(GEN_START.timestamp() * 1e6)) // 60_000_000)
            for j in range(f_start, min(n_minutes, f_start + 30)):
                drift[j] += -np.sign(rate) * 0.0005
        rets = rng.normal(0.0, 0.0008, n_minutes) + drift
        close = base_price * np.exp(np.cumsum(rets))
        open_px = np.concatenate([[base_price], close[:-1]])
        high = np.maximum(open_px, close) * 1.0005
        low = np.minimum(open_px, close) * 0.9995
        close_us = open_us + 59_999_000
        avail_us = close_us + 50_000

        def _write(
            dataset: str,
            frame: pl.DataFrame,
            ts_col: str = "timestamp_us",
            _symbol: str = symbol,
        ) -> None:
            frame = frame.with_columns(
                pl.from_epoch(pl.col(ts_col).cast(pl.Int64), time_unit="us").alias("_dt")
            ).with_columns(
                pl.col("_dt").dt.year().alias("_year"),
                pl.col("_dt").dt.month().alias("_month"),
            )
            for (yr, mo), part in frame.group_by(["_year", "_month"], maintain_order=True):
                target = (
                    base
                    / f"dataset={dataset}"
                    / f"symbol={_symbol}"
                    / f"year={yr:04d}"
                    / f"month={mo:02d}"
                    / "part-000.parquet"
                )
                target.parent.mkdir(parents=True, exist_ok=True)
                part.drop(["_year", "_month", "_dt"]).write_parquet(target)

        _write(
            "klines_1m",
            pl.DataFrame(
                {
                    "timestamp_us": close_us,
                    "available_at_us": avail_us,
                    "symbol": [symbol] * n_minutes,
                    "open": open_px,
                    "high": high,
                    "low": low,
                    "close": close,
                    "volume": np.full(n_minutes, 10.0),
                    "quote_volume": close * 10.0,
                    "trade_count": np.full(n_minutes, 100, dtype=np.int32),
                }
            ),
        )
        _write(
            "mark_index_1m",
            pl.DataFrame(
                {
                    "timestamp_us": close_us,
                    "available_at_us": avail_us,
                    "symbol": [symbol] * n_minutes,
                    "mark_price": close,
                    "mark_high": high,
                    "mark_low": low,
                }
            ),
        )
        half = close * 0.00005
        _write(
            "book_ticker",
            pl.DataFrame(
                {
                    "timestamp_us": close_us,
                    "available_at_us": avail_us,
                    "symbol": [symbol] * n_minutes,
                    "best_bid": close - half,
                    "best_ask": close + half,
                    "bid_qty": np.full(n_minutes, 100.0),
                    "ask_qty": np.full(n_minutes, 100.0),
                    "depth_10bps_usdt": close * 200.0,
                }
            ),
        )
        _write(
            "funding",
            pl.DataFrame(
                {
                    "timestamp_us": funding_ts_us,
                    "funding_timestamp_us": funding_ts_us,
                    "available_at_us": funding_ts_us + 100_000,
                    "symbol": [symbol] * len(funding_ts_us),
                    "funding_interval_hours": np.full(len(funding_ts_us), 8, dtype=np.int8),
                    "last_funding_rate": funding_rates,
                }
            ),
        )


def _spec_dict() -> dict:
    return {
        "schema_version": "strategy_manifest.v1",
        "base_cadence": "5m",
        "decision_offset_ms": 150,
        "universe_rebalance_days": 30,
        "universe_filter": {
            "min_adv_30d_usdt": 1000.0,
            "max_spread_bps": 5.0,
            "min_depth_10bps_usdt": 1000.0,
            "min_listing_age_days": 0,
            "max_assets": 10,
        },
        "feature_dag": {
            "warmup_bars": 96,
            "nodes": [
                {"id": "ret_1b", "op": "LOG_RETURN", "inputs": ["close"], "params": {"lag": 1}},
                {
                    "id": "vol_24",
                    "op": "ROLLING_STD",
                    "inputs": ["ret_1b"],
                    "params": {"window": 96, "min_periods": 96, "annualize_factor": 105120},
                },
            ],
        },
        "signal_and_sizing": {
            "entry_long_expr": "last_funding_rate < -0.001",
            "entry_short_expr": "last_funding_rate > 0.001",
            "exit_long_expr": "last_funding_rate >= -0.0005 OR holding_bars >= 36",
            "exit_short_expr": "last_funding_rate <= 0.0005 OR holding_bars >= 36",
            "sizing": {
                "method": "INVERSE_VOLATILITY_TARGET",
                "target_annual_vol": 0.12,
                "vol_input_node": "vol_24",
                "max_weight_per_asset": 0.5,
                "max_gross_leverage": 2.0,
                "min_notional_buffer_mult": 1.25,
            },
        },
        "execution_policy": {
            "maker_offset_bps": 0.5,
            "max_slippage_bps": 4.0,
            "max_book_participation": 0.05,
            "fallback_action": "IOC_LIMIT",
            "reduce_only_on_exit": True,
        },
        "parity_verification": {"tolerance_atol": 1e-6, "test_cases": []},
    }


def _upgrade_schema(url: str) -> None:
    from alembic import command
    from alembic.config import Config

    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "migrations"))
    cfg.set_main_option("sqlalchemy.url", url)
    command.upgrade(cfg, "head")


async def _run_e2e(tmp_path: Path) -> dict:
    assert DB_URL is not None
    await _upgrade_schema_async(DB_URL)
    lakehouse_root = tmp_path / "lakehouse"
    _generate_lakehouse(lakehouse_root)

    # Parity case measured from the real compiled panel.
    lakehouse = DuckDBParquetLakehouse(lakehouse_root, threads=2)
    spec_dict = _spec_dict()
    spec = CompiledManifestSpec.model_validate(spec_dict)
    panel = lakehouse.load_point_in_time_panel(
        symbols=sorted(SYMBOLS), cadence="5m", start_utc=START, end_utc=END, decision_offset_ms=150
    )
    compiled = Stage06DeclarativeCompiler().compile_lazyframe(panel, spec).collect()
    btc = compiled.filter(pl.col("symbol") == "BTCUSDT").sort("timestamp_us")
    row = btc.row(1500, named=True)
    side = int(row["position_side"])
    signal = "LONG" if side > 0 else "SHORT" if side < 0 else "FLAT"
    spec_dict["parity_verification"]["test_cases"] = [
        {
            "timestamp_utc": datetime.fromtimestamp(
                int(row["timestamp_us"]) / 1e6, tz=UTC
            ).isoformat(),
            "symbol": "BTCUSDT",
            "expected_nodes": {
                "ret_1b": float(row["ret_1b"]),
                "vol_24": float(row["vol_24"]),
            },
            "expected_signal": signal,
            "expected_target_weight": float(row["target_weight"]),
        }
    ]
    manifest_path = tmp_path / "campaign_spec.yaml"
    manifest_path.write_text(yaml.safe_dump(spec_dict), encoding="utf-8")

    # SSH signer fixtures.
    priv = tmp_path / "id_ed25519"
    subprocess.run(
        ["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(priv)],
        check=True,
        capture_output=True,
    )
    pub = priv.with_suffix(".pub").read_text(encoding="utf-8").strip()
    allowed = tmp_path / "allowed_signers"
    allowed.write_text(
        f"strategy-finder-compiler@local {pub}\ndalton@operator {pub}\n", encoding="utf-8"
    )

    from strategy_finder.etl.merkle import compute_merkle_root

    partition_files = sorted(lakehouse_root.rglob("*.parquet"))
    dataset_merkle_root = compute_merkle_root(partition_files)
    # Genuine Spike-and-Recovery calibration on a 12-day slice of the same
    # lakehouse.  Thetas were empirically calibrated to this synthetic
    # panel's volatility/cost structure (probe-verified on this panel:
    # theta 0.15 below the DSR hurdle, 2.4 at threshold, 3.5 strong).
    # Bands are canonical (docs/04 §5B).
    from strategy_finder.calibration.spike_and_recovery import (
        CalibrationRegimeSpec,
        SpikeAndRecoveryCalibrationSuite,
        Stage08ValidatorAdapter,
    )
    from strategy_finder.stages.s07_research_engine import (
        MicrostructureConfig,
        NotionalMarginBracket,
    )
    from strategy_finder.stages.s08_scientific_validation import (
        Stage08ScientificValidation,
        stage08_config_for,
    )

    calib_end = datetime(2026, 1, 13, tzinfo=UTC)
    # No universe_filter here: calibration audits the market panel itself;
    # the campaign-universe mask is applied at campaign compile time (and
    # covered by dedicated unit tests).
    calib_panel = lakehouse.load_point_in_time_panel(
        symbols=sorted(SYMBOLS),
        cadence="5m",
        start_utc=START,
        end_utc=calib_end,
        decision_offset_ms=150,
    ).collect()
    _bracket = NotionalMarginBracket(float("inf"), 0.005, 0.0, 20.0)
    _suite = SpikeAndRecoveryCalibrationSuite(
        compiler=Stage06DeclarativeCompiler(),
        stage08_validator=Stage08ValidatorAdapter(
            Stage08ScientificValidation(stage08_config_for("5m"))
        ),
        brackets_by_symbol={s: [_bracket] for s in SYMBOLS},
        work_dir=tmp_path / "calibration_out",
        micro_cfg=MicrostructureConfig(usd_brl_initial_rate=5.0),
    )
    _regimes = (
        CalibrationRegimeSpec("NULL_NOISE_SR_0.0", 0.0, 0.0, 0.00, 0.01),
        CalibrationRegimeSpec("SUB_HURDLE_SR_0.6", 0.6, 0.15, 0.00, 0.10),
        CalibrationRegimeSpec("HURDLE_THRESHOLD_SR_1.0", 1.0, 2.4, 0.80, 1.00),
        CalibrationRegimeSpec("STRONG_ALPHA_SR_1.4", 1.4, 3.5, 0.98, 1.00),
    )
    report = _suite.run_full_calibration(
        calib_panel, [spec], trials_per_regime=10, regimes=_regimes
    )
    assert report.overall_passed, (
        "Spike-and-Recovery suite did not certify the instrument: "
        + "; ".join(
            f"{r.regime_name} pass={r.pass_rate} band_ok={r.within_acceptance_band}"
            for r in report.regimes
        )
    )
    calibration_hash = report.calibration_hash
    engine = create_async_engine(DB_URL, pool_pre_ping=True)
    repo = PostgresGovernanceRepository(async_sessionmaker(engine, expire_on_commit=False))
    try:
        # Isolate reruns on a shared test DB: prior E2E validations legitimately
        # accumulate historical trials (docs/04 §A), which would deflate the
        # DSR of identical reruns.  The audit log is append-only by design and
        # stays; only the Gate-08 evidence rows of this hypothesis are reset.
        async with engine.begin() as conn:
            await conn.execute(
                text(
                    "DELETE FROM statistical_validations WHERE campaign_id IN ("
                    "SELECT campaign_id FROM research_campaigns "
                    "WHERE hypothesis_id = (SELECT hypothesis_id FROM hypotheses "
                    "WHERE code = 'FUNDING_IMBALANCE_5M'))"
                )
            )
        await repo.register_calibration(
            calibration_hash,
            True,
            {"source": "spike-and-recovery-e2e", "regimes": [r.__dict__ for r in report.regimes]},
        )
        blueprint = CandidateHypothesisBlueprint(
            code="FUNDING_IMBALANCE_5M",
            mechanism_family="FUNDING_IMBALANCE",
            economic_rationale=(
                "Perpetual funding payments every eight hours force crowded leveraged "
                "carry positions to converge toward the underlying index over time, "
                "creating a predictable mean-reversion premium after extreme funding."
            ),
            falsification_criterion=(
                "Extreme funding must not predict positive net returns after fees, "
                "funding and slippage out of sample."
            ),
            target_cadence="5m",
            expected_holding_bars_min=12,
            expected_holding_bars_max=36,
            planned_variant_count_m=1,
            required_features=["close", "last_funding_rate", "mark_price"],
        )
        from strategy_finder.stages.s02_hypothesis_factory import Stage02HypothesisFactory

        outcome = Stage02HypothesisFactory().execute([blueprint], {}, [])
        await repo.register_ranked_hypotheses(outcome.evidence_payload["ranked_hypotheses"])
        campaign_id = await repo.create_campaign(
            "FUNDING_IMBALANCE_5M",
            initial_capital_brl=50_000.0,
            allocated_compute_budget_sec=3600.0,
        )

        from strategy_finder.orchestration.config import CampaignConfig

        cfg = CampaignConfig.model_validate(
            {
                "lakehouse_root": str(lakehouse_root),
                "manifest_path": str(manifest_path),
                "cache_dir": str(tmp_path / "cache"),
                "manifest_start_utc": "2026-01-01T00:00:00Z",
                "manifest_end_utc": "2026-01-31T00:00:00Z",
                "feasibility": {
                    "initial_capital_brl": 50_000.0,
                    "usd_brl_rate": 5.0,
                    "annual_hurdle_brl": 100.0,
                    "expected_annual_gross_return_brl": 500.0,
                    "max_gross_leverage": 2.0,
                    "target_concurrent_positions": 2,
                    "maker_ratio": 0.5,
                    "median_spread_bps": 1.0,
                    "bar_volatility_pct": 0.0018,
                    "avg_holding_bars": 24.0,
                    "min_notional_usdt": 5.0,
                    "adv_30d_usdt": 1e8,
                },
                "planned_bars": 9000,
                "min_required_bars": 2000,
                "dataset_merkle_root": dataset_merkle_root,
                "calibration_hash": calibration_hash,
                "calibration_passed": True,
                "returns_dir": str(tmp_path / "returns"),
                "usd_brl_rate": 5.0,
                "variant_indices": [0],
                "brackets": {
                    sym: [
                        {
                            "notional_cap_usdt": 50_000.0,
                            "mmr": 0.005,
                            "ma": 0.0,
                            "max_leverage": 20.0,
                        },
                        {"notional_cap_usdt": None, "mmr": 0.01, "ma": 0.0, "max_leverage": 10.0},
                    ]
                    for sym in SYMBOLS
                },
                "signer_private_key": str(priv),
                "allowed_signers": str(allowed),
                "econ": {
                    "initial_capital_brl": 50_000.0,
                    "strategy_return_usdt": 0.0,
                    "usd_brl_entry_ask": 5.0,
                    "usd_brl_exit_bid": 5.0,
                    "tesouro_selic_net_brl_return": 0.004,
                    "selic_effective_return": 0.004,
                    "sofr_return": 0.002,
                    "horizon_years": 0.033,
                    "max_drawdown_oos": 0.01,
                },
                "production_manifest": str(
                    REPO_ROOT / "examples" / "production_manifest.example.yaml"
                ),
                "derive_econ_from_sim": True,
                "duckdb_threads": 2,
            }
        )
        deps = cli_mod._build_deps(cfg, repo)
        runner = ScientificPipelineRunner(repo, cast(Any, build_stage_registry(deps)))
        final_ctx = await runner.run_campaign_until_stop(campaign_id)

        async with engine.connect() as conn:
            transitions = (
                await conn.execute(
                    text(
                        "SELECT from_state, to_state FROM state_transition_log "
                        "WHERE campaign_id = :c ORDER BY log_id ASC"
                    ),
                    {"c": campaign_id},
                )
            ).fetchall()
            admitted = (
                (
                    await conn.execute(
                        text(
                            "SELECT artifact_id, manifest_yaml, manifest_sha256, "
                            "compiler_signature_blob, compiler_signer_identity, deployment_stage "
                            "FROM admitted_strategies WHERE campaign_id = :c"
                        ),
                        {"c": campaign_id},
                    )
                )
                .mappings()
                .first()
            )
            validation = (
                (
                    await conn.execute(
                        text(
                            "SELECT dsr, pbo, passed_gate_08 FROM statistical_validations "
                            "WHERE campaign_id = :c"
                        ),
                        {"c": campaign_id},
                    )
                )
                .mappings()
                .first()
            )
            qualification = (
                (
                    await conn.execute(
                        text(
                            "SELECT delta_r_brl_hedged, passed_gate_09 "
                            "FROM economic_qualifications "
                            "WHERE campaign_id = :c"
                        ),
                        {"c": campaign_id},
                    )
                )
                .mappings()
                .first()
            )
        report = await repo.campaign_report(campaign_id)
        return {
            "report": report,
            "final_state": final_ctx.current_state,
            "transitions": [(str(a), str(b)) for a, b in transitions],
            "admitted": dict(admitted) if admitted else None,
            "validation": dict(validation) if validation else None,
            "qualification": dict(qualification) if qualification else None,
            "campaign_id": campaign_id,
            "allowed_signers": allowed,
        }
    finally:
        await engine.dispose()


async def _upgrade_schema_async(url: str) -> None:
    import asyncio

    await asyncio.to_thread(_upgrade_schema, url)


@pytest.mark.asyncio
async def test_e2e_campaign_reaches_admitted_shadow(tmp_path: Path) -> None:
    result = await _run_e2e(tmp_path)

    assert result["final_state"] == CampaignState.ADMITTED_SHADOW
    tos = [to for _, to in result["transitions"]]
    for expected in (
        "03_FEASIBILITY_PASSED",
        "04_CAMPAIGN_DESIGNED",
        "05_PIT_DATA_LOCKED",
        "06_COMPILED_DAG",
        "07_SIMULATION_COMPLETED",
        "08_STATISTICALLY_VALIDATED",
        "09_ECONOMICALLY_QUALIFIED",
        "10_ADMITTED_SHADOW",
    ):
        assert expected in tos, f"missing transition to {expected}: {tos}"
    assert result["report"]["current_state"] == "10_ADMITTED_SHADOW"
    assert result["report"]["admitted"]["deployment_stage"] == "SHADOW_INCUBATION"
    assert result["validation"]["passed_gate_08"] is True
    assert result["validation"]["dsr"] >= 0.95
    assert result["qualification"]["passed_gate_09"] is True

    admitted = result["admitted"]
    assert admitted is not None
    assert admitted["deployment_stage"] == "SHADOW_INCUBATION"
    manifest_yaml = admitted["manifest_yaml"]
    signer = SshManifestSigner(allowed_signers_file=result["allowed_signers"])
    envelope = SignedManifestEnvelope(
        payload_sha256=str(admitted["manifest_sha256"]),
        signer_identity=str(admitted["compiler_signer_identity"]),
        namespace=SshManifestSigner.COMPILER_NAMESPACE,
        signature_blob=str(admitted["compiler_signature_blob"]),
    )
    assert signer.verify_manifest_signature(manifest_yaml, envelope)
    proofs = yaml.safe_load(manifest_yaml)["metadata"]["validation_proofs"]
    assert float(proofs["deflated_sharpe_ratio"]) >= 0.95
    assert float(proofs["pbo_probability"]) <= 0.20
