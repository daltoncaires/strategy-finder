"""The default Spike-and-Recovery regimes must match the docs/04 §5
acceptance matrix exactly (injected Sharpe -> required approval band)."""

from __future__ import annotations

import numpy as np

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
        ("NULL_NOISE_SR_0.0", 0.0, 0.00, 0.01),
        ("SUB_HURDLE_SR_0.6", 0.6, 0.00, 0.10),
        ("HURDLE_THRESHOLD_SR_1.0", 1.0, 0.80, 1.00),
        ("STRONG_ALPHA_SR_1.4", 1.4, 0.98, 1.00),
    ]
    # Injection strength grows monotonically with the target Sharpe.
    thetas = [r.injection_theta for r in regimes]
    assert thetas == sorted(thetas)


def test_stage08_adapter_rejects_empty_variant_matrix() -> None:
    adapter = Stage08ValidatorAdapter()
    passed, dsr, pbo = adapter.evaluate_returns_matrix(
        np.empty((10, 0)), historical_independent_trials=0
    )
    assert passed is False
    assert dsr == 0.0
    assert pbo == 1.0
