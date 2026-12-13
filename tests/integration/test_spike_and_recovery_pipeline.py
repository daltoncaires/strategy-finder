"""Integration test: Stage 06 -> 07 -> 08 through Spike-and-Recovery calibration."""

from __future__ import annotations

import numpy as np
import polars as pl

from strategy_finder.adapters.duckdb_parquet_store import UniverseFilterSpec
from strategy_finder.calibration.spike_and_recovery import (
    CalibrationRegimeSpec,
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


def _panel(n: int = 2600) -> pl.DataFrame:
    rng = np.random.default_rng(2026)
    ts = np.arange(n, dtype=np.int64) * 300_000_000 + 1_700_000_000_000_000
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.002, n)))
    half = close * 0.00005
    cuts = np.zeros(n, dtype=bool)
    cuts[::96] = True
    return pl.DataFrame(
        {
            "timestamp_us": ts,
            "decision_time_us": ts + 150_000,
            "available_at_us": ts + 50_000,
            "symbol": ["BTCUSDT"] * n,
            "open": close,
            "high": close * 1.001,
            "low": close * 0.999,
            "close": close,
            "volume": np.full(n, 10.0),
            "quote_volume": np.full(n, 1000.0),
            "mark_price": close,
            "mark_high": close * 1.001,
            "mark_low": close * 0.999,
            "best_bid": close - half,
            "best_ask": close + half,
            "depth_10bps_usdt": np.full(n, 250_000.0),
            "last_funding_rate": rng.normal(0.0, 0.0002, n),
            "is_funding_cut": cuts,
            "open_interest_usdt": np.full(n, 1e9),
        }
    )


def _spec(entry: float) -> CompiledManifestSpec:
    return CompiledManifestSpec.model_validate(
        {
            "schema_version": "strategy_manifest.v1",
            "base_cadence": "5m",
            "decision_offset_ms": 150,
            "universe_filter": UniverseFilterSpec(1e8, 2.0, 1e5, 180, 10).__dict__,
            "feature_dag": {
                "warmup_bars": 20,
                "nodes": [
                    {"id": "ret_1b", "op": "LOG_RETURN", "inputs": ["close"], "params": {"lag": 1}},
                    {
                        "id": "vol_24",
                        "op": "ROLLING_STD",
                        "inputs": ["ret_1b"],
                        "params": {"window": 10, "min_periods": 10, "annualize_factor": 105120},
                    },
                ],
            },
            "signal_and_sizing": {
                "entry_long_expr": f"ret_1b > {entry}",
                "entry_short_expr": f"ret_1b < -{entry}",
                "exit_long_expr": "ret_1b <= 0.0",
                "exit_short_expr": "ret_1b >= 0.0",
                "sizing": {
                    "method": "INVERSE_VOLATILITY_TARGET",
                    "target_annual_vol": 0.12,
                    "vol_input_node": "vol_24",
                    "max_weight_per_asset": 0.5,
                    "max_gross_leverage": 2.0,
                },
            },
            "parity_verification": {"test_cases": []},
        }
    )


def _suite(work_dir) -> SpikeAndRecoveryCalibrationSuite:
    bracket = NotionalMarginBracket(float("inf"), 0.005, 0.0, 100.0)
    return SpikeAndRecoveryCalibrationSuite(
        compiler=Stage06DeclarativeCompiler(),
        stage08_validator=Stage08ValidatorAdapter(),
        brackets_by_symbol={"BTCUSDT": [bracket]},
        work_dir=work_dir,
        micro_cfg=MicrostructureConfig(usd_brl_initial_rate=5.5),
    )


def test_spike_and_recovery_is_deterministic_and_reports_all_regimes(tmp_path) -> None:
    panel = _panel()
    specs = [_spec(0.001), _spec(0.002)]
    regimes = (
        CalibrationRegimeSpec("NULL", 0.0, 0.0, 0.0, 1.0),
        CalibrationRegimeSpec("SIGNAL", 1.0, 0.115, 0.0, 1.0),
    )

    report_a = _suite(tmp_path / "a").run_full_calibration(
        panel, specs, trials_per_regime=2, base_seed=7, regimes=regimes
    )
    report_b = _suite(tmp_path / "b").run_full_calibration(
        panel, specs, trials_per_regime=2, base_seed=7, regimes=regimes
    )

    assert len(report_a.calibration_hash) == 64
    assert report_a.calibration_hash == report_b.calibration_hash
    assert len(report_a.regimes) == 2
    assert all(r.trials_run == 2 for r in report_a.regimes)
    assert all(0.0 <= r.pass_rate <= 1.0 for r in report_a.regimes)
