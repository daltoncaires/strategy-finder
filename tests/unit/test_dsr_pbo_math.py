"""Property and math tests for Stage 08 (DSR, K_eff and CPCV/PBO)."""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from strategy_finder.stages.s08_scientific_validation import (
    compute_cpcv_pbo,
    compute_deflated_sharpe_ratio,
    compute_effective_trials,
)


@given(
    n_low=st.integers(min_value=1, max_value=20),
    n_high=st.integers(min_value=50, max_value=5000),
)
@settings(max_examples=30)
def test_dsr_monotonically_decreases_with_trial_count(n_low: int, n_high: int) -> None:
    rng = np.random.default_rng(42)
    returns = rng.normal(loc=0.0012, scale=0.015, size=2000)
    dsr_few = compute_deflated_sharpe_ratio(returns, k_eff=1.0, historical_independent_trials=n_low)
    dsr_many = compute_deflated_sharpe_ratio(
        returns, k_eff=1.0, historical_independent_trials=n_high
    )
    assert 0.0 <= dsr_many <= dsr_few <= 1.0


def test_identical_variants_collapse_effective_trials_to_one() -> None:
    rng = np.random.default_rng(123)
    base = rng.normal(loc=0.0015, scale=0.012, size=(2500, 1))
    collinear = np.repeat(base, 10, axis=1)
    assert abs(compute_effective_trials(collinear) - 1.0) < 1e-6


def test_cpcv_pbo_distinguishes_true_alpha_from_pure_noise() -> None:
    rng = np.random.default_rng(999)
    t_obs, m_variants = 3000, 15
    true_drifts = np.linspace(0.0001, 0.0022, m_variants)
    alpha_matrix = rng.normal(loc=0.0, scale=0.012, size=(t_obs, m_variants)) + true_drifts
    pbo_alpha, med_sr_alpha, _ = compute_cpcv_pbo(alpha_matrix)
    assert pbo_alpha <= 0.10
    assert med_sr_alpha > 0.05

    noise_matrix = rng.normal(loc=0.0, scale=0.012, size=(t_obs, m_variants))
    pbo_noise, _, _ = compute_cpcv_pbo(noise_matrix)
    assert pbo_noise >= 0.25
    assert pbo_noise > pbo_alpha
