"""Unit tests for Stage 08 Scientific Validation (DSR, CPCV/PBO, Bootstrap, Gate 8.4)."""

import math

import numpy as np
import pytest
from scipy.stats import norm

from strategy_finder.domain.state_machine import CampaignState
from strategy_finder.stages.s08_scientific_validation import (
    EULER_MASCHERONI,
    Stage08ScientificValidation,
    compute_cpcv_pbo,
    compute_deflated_sharpe_ratio,
    compute_effective_trials,
)


def test_collinear_variants_collapse_k_eff_to_one() -> None:
    rng = np.random.default_rng(7)
    base = rng.normal(0.001, 0.01, size=(500, 1))
    collinear = np.repeat(base, 5, axis=1)
    k_eff = compute_effective_trials(collinear)
    assert abs(k_eff - 1.0) < 1e-6


def test_dsr_bounded_and_monotonic_with_trials() -> None:
    rng = np.random.default_rng(11)
    ret = rng.normal(0.002, 0.01, size=600)
    dsr_low = compute_deflated_sharpe_ratio(ret, k_eff=1.0, historical_independent_trials=0)
    dsr_high = compute_deflated_sharpe_ratio(ret, k_eff=1.0, historical_independent_trials=500)
    assert 0.0 <= dsr_high <= dsr_low <= 1.0


def test_cpcv_pbo_distinguishes_alpha_from_noise() -> None:
    rng = np.random.default_rng(42)
    alpha_col = rng.normal(0.004, 0.01, size=(400, 1))
    noise_cols = rng.normal(0.0, 0.01, size=(400, 3))
    alpha = np.hstack([alpha_col, noise_cols])
    pbo_alpha, med_sr_alpha, _ = compute_cpcv_pbo(
        alpha, n_splits=10, n_test_splits=2, embargo_bars=5
    )
    assert pbo_alpha <= 0.15
    assert med_sr_alpha > 0.80

    noise = rng.normal(0.0, 0.01, size=(400, 12))
    pbo_noise, _, _ = compute_cpcv_pbo(noise, n_splits=10, n_test_splits=2, embargo_bars=5)
    assert pbo_noise >= 0.30


def test_dsr_matches_docs04_reference_formula() -> None:
    rng = np.random.default_rng(5)
    returns = rng.standard_t(df=5, size=900) * 0.01 + 0.0012
    k_eff, historical = 2.5, 40
    k_total = k_eff + historical

    sr = float(np.mean(returns) / np.std(returns, ddof=1))
    z = (returns - np.mean(returns)) / np.std(returns, ddof=1)
    g3 = float(np.mean(z**3))
    g4 = float(np.mean(z**4))
    sr_var = (1.0 - g3 * sr + ((g4 - 1.0) / 4.0) * sr**2) / (len(returns) - 1)
    sr_std = math.sqrt(sr_var)
    z1 = norm.ppf(1.0 - 1.0 / k_total)
    z2 = norm.ppf(1.0 - 1.0 / (k_total * math.e))
    sr0 = sr_std * ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2)
    expected = float(norm.cdf((sr - sr0) / sr_std))

    assert compute_deflated_sharpe_ratio(
        returns, k_eff=k_eff, historical_independent_trials=historical
    ) == pytest.approx(expected, rel=1e-12)


def test_stage08_gate84_rejects_execution_fragility() -> None:
    rng = np.random.default_rng(42)
    strong = rng.normal(0.004, 0.01, size=(400, 1))
    validator = Stage08ScientificValidation()
    outcome = validator.evaluate(strong, best_variant_idx=0, perturbed_oos_sharpe=0.25)
    assert outcome.next_state == CampaignState.REJECTED_STATISTICAL
    assert outcome.failure_taxonomy == "EXECUTION_FRAGILITY"
