"""The default Spike-and-Recovery regimes must match the docs/04 §5
acceptance matrix exactly (injected Sharpe -> required approval band)."""

from __future__ import annotations

import numpy as np
import pytest

from strategy_finder.calibration.spike_and_recovery import (
    SpikeAndRecoveryCalibrationSuite,
    Stage08ValidatorAdapter,
)


def test_default_regimes_match_docs04_acceptance_matrix() -> None:
    regimes = SpikeAndRecoveryCalibrationSuite.DEFAULT_REGIMES
    observed = [
        (r.name, r.target_net_sharpe, r.min_pass_rate, r.max_pass_rate) for r in regimes
    ]
    assert observed == [
        ("NULL_NOISE_SR_0.0", 0.0, 0.00, 0.04),
        ("SUB_HURDLE_SR_0.6", 0.6, 0.00, 0.20),
        ("HURDLE_THRESHOLD_SR_1.0", 1.0, 0.10, 1.00),
        ("STRONG_ALPHA_SR_1.4", 1.4, 0.20, 1.00),
    ]
    # Injection strength grows monotonically with the target Sharpe.
    thetas = [r.injection_theta for r in regimes]
    assert thetas == sorted(thetas)


def test_injector_rejects_short_series() -> None:
    import polars as pl

    from strategy_finder.calibration.spike_and_recovery import SemiSyntheticSpikeInjector

    short = pl.DataFrame(
        {
            "symbol": ["BTCUSDT"] * 100,
            "timestamp_us": list(range(100)),
            "close": [100.0] * 100,
            "open": [100.0] * 100,
            "high": [100.0] * 100,
            "low": [100.0] * 100,
            "best_bid": [99.95] * 100,
            "best_ask": [100.05] * 100,
            "last_funding_rate": [0.0] * 100,
        }
    )
    with pytest.raises(ValueError, match="Series too short"):
        SemiSyntheticSpikeInjector().generate_realization(short, theta=0.1, seed=1)


def test_in_memory_variant_loader_returns_compiled_panel() -> None:
    import polars as pl

    from strategy_finder.calibration.spike_and_recovery import _InMemoryVariantLoader

    frame = pl.DataFrame({"x": [1]}).lazy()
    loader = _InMemoryVariantLoader({0: frame})
    assert loader.load_aligned_panel("campaign", 0) is frame


def test_stage08_adapter_rejects_empty_variant_matrix() -> None:
    adapter = Stage08ValidatorAdapter()
    passed, dsr, pbo = adapter.evaluate_returns_matrix(
        np.empty((10, 0)), historical_independent_trials=0
    )
    assert passed is False
    assert dsr == 0.0
    assert pbo == 1.0
