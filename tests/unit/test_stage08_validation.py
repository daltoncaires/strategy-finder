"""Unit tests for Stage 08 Scientific Validation (DSR, CPCV/PBO, Bootstrap, Gate 8.4)."""

import math

import numpy as np
import pytest
from scipy.stats import norm

from strategy_finder.domain.state_machine import CampaignState
from strategy_finder.stages.s08_scientific_validation import (
    EULER_MASCHERONI,
    Stage08ScientificValidation,
    _annualized_sharpe,
    compute_cpcv_pbo,
    compute_deflated_sharpe_ratio,
    compute_effective_trials,
    compute_stationary_block_bootstrap_pvalue,
    derive_embargo_bars,
    estimate_block_length,
    stage08_config_for,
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


def test_annualization_factor_matches_cadence() -> None:
    from strategy_finder.stages.s08_scientific_validation import (
        annualization_factor_for,
        stage08_config_for,
    )

    assert annualization_factor_for("5m") == 105_120.0
    assert annualization_factor_for("1m") == 525_600.0
    assert annualization_factor_for("4h") == 2_190.0
    assert stage08_config_for("5m").annualization_factor == 105_120.0
    with pytest.raises(ValueError, match="Unsupported cadence"):
        annualization_factor_for("7m")


def test_cadence_annualization_changes_the_oos_sharpe_gate() -> None:
    # A per-bar Sharpe of 0.017 is ~0.27 annualised as daily bars (252) but ~5.4
    # as five-minute bars (105120): the gate must use the panel cadence.
    rng = np.random.default_rng(7)
    returns = rng.normal(0.000011, 0.00066, size=(4000, 1))

    _, daily_sr, _ = compute_cpcv_pbo(returns, ann_factor=252.0)
    _, intraday_sr, _ = compute_cpcv_pbo(
        returns, ann_factor=stage08_config_for("5m").annualization_factor
    )

    assert daily_sr < 0.8 < intraday_sr


def test_stage08_rejects_non_finite_matrix() -> None:
    matrix = np.tile(np.linspace(0.001, 0.002, 300)[:, None], (1, 3))
    matrix[5, 0] = math.nan
    outcome = Stage08ScientificValidation().evaluate(
        matrix, best_variant_idx=1, historical_independent_trials=0
    )
    assert outcome.next_state == CampaignState.REJECTED_STATISTICAL
    assert outcome.failure_taxonomy == "LOW_DEFLATED_SHARPE"


@pytest.mark.parametrize("perturbed", [math.nan, math.inf])
def test_stage08_rejects_non_finite_perturbed_sharpe(perturbed: float) -> None:
    matrix = np.tile(np.linspace(0.001, 0.002, 300)[:, None], (1, 3))
    outcome = Stage08ScientificValidation().evaluate(
        matrix,
        best_variant_idx=1,
        historical_independent_trials=0,
        perturbed_oos_sharpe=perturbed,
    )
    assert outcome.next_state == CampaignState.REJECTED_STATISTICAL
    assert outcome.failure_taxonomy == "EXECUTION_FRAGILITY"


def test_derive_embargo_bars_rejects_sub_one_holding() -> None:
    with pytest.raises(ValueError, match="max_holding_bars"):
        derive_embargo_bars(0)
    assert derive_embargo_bars(7) == 14


def test_annualized_sharpe_degenerate_series_are_zero() -> None:
    assert _annualized_sharpe(np.array([0.01]), 252.0) == 0.0
    assert _annualized_sharpe(np.full(50, 0.01), 252.0) == 0.0


def test_effective_trials_of_zero_variance_is_one() -> None:
    assert compute_effective_trials(np.zeros((10, 2))) == 1.0


def test_dsr_of_short_series_is_zero() -> None:
    short = np.array([0.01, 0.02])
    assert (
        compute_deflated_sharpe_ratio(short, k_eff=1.0, historical_independent_trials=0) == 0.0
    )


def test_cpcv_pbo_degenerate_inputs_return_one() -> None:
    assert compute_cpcv_pbo(np.zeros((10, 2)), n_splits=10, n_test_splits=2) == (1.0, 0.0, 0.0)
    rng = np.random.default_rng(3)
    wide = rng.normal(0.001, 0.01, size=(400, 3))
    # Every block is a test block in the only combo: the IS side is empty.
    assert compute_cpcv_pbo(wide, n_splits=4, n_test_splits=4, embargo_bars=0) == (1.0, 0.0, 0.0)


def test_estimate_block_length_floors_at_five() -> None:
    assert estimate_block_length(np.array([0.01, 0.02])) == 5
    assert estimate_block_length(np.full(50, 0.01)) == 5


def test_bootstrap_short_series_returns_one() -> None:
    short = np.array([0.01] * 15)
    assert compute_stationary_block_bootstrap_pvalue(short, block_size=100) == 1.0


def test_stage08_rejects_insufficient_variant_returns() -> None:
    outcome = Stage08ScientificValidation().evaluate(np.zeros((5, 2)), best_variant_idx=0)
    assert outcome.next_state == CampaignState.REJECTED_STATISTICAL
    assert outcome.evidence_payload["reason"] == "insufficient_variant_returns"
    assert outcome.evidence_payload["shape"] == [5, 2]


def test_stage08_rejects_out_of_range_best_variant() -> None:
    with pytest.raises(ValueError, match="out of range"):
        Stage08ScientificValidation().evaluate(np.zeros((20, 2)), best_variant_idx=5)


def _strong_single() -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.normal(0.004, 0.01, size=(400, 1))


@pytest.mark.parametrize("override", [math.nan, math.inf, -0.1, 1.5])
def test_stage08_rejects_invalid_bootstrap_override(override: float) -> None:
    outcome = Stage08ScientificValidation().evaluate(
        _strong_single(),
        best_variant_idx=0,
        perturbed_oos_sharpe=1.0,
        bootstrap_pvalue_override=override,
    )
    assert outcome.next_state == CampaignState.REJECTED_STATISTICAL
    assert outcome.failure_taxonomy == "BOOTSTRAP_NULL_NOT_REJECTED"
    assert outcome.evidence_payload["reason"] == "non_finite_signal_bootstrap_pvalue"


def test_stage08_bootstrap_null_not_rejected() -> None:
    outcome = Stage08ScientificValidation().evaluate(
        _strong_single(),
        best_variant_idx=0,
        perturbed_oos_sharpe=1.0,
        bootstrap_pvalue_override=0.5,
    )
    assert outcome.next_state == CampaignState.REJECTED_STATISTICAL
    assert outcome.failure_taxonomy == "BOOTSTRAP_NULL_NOT_REJECTED"


def test_cpcv_slope_positive_when_is_winner_generalizes() -> None:
    rng = np.random.default_rng(11)
    strong = rng.normal(0.004, 0.01, size=(800, 1))
    weak = rng.normal(0.0, 0.01, size=(800, 1))
    _pbo, _median, slope = compute_cpcv_pbo(np.hstack([strong, weak]))
    assert slope > 0.0


def test_cpcv_slope_zero_for_identical_variants() -> None:
    rng = np.random.default_rng(11)
    strong = rng.normal(0.004, 0.01, size=(800, 1))
    _pbo, _median, slope = compute_cpcv_pbo(np.hstack([strong, strong]))
    assert slope == 0.0


def test_cpcv_slope_zero_for_single_variant() -> None:
    rng = np.random.default_rng(11)
    strong = rng.normal(0.004, 0.01, size=(800, 1))
    _pbo, _median, slope = compute_cpcv_pbo(strong)
    assert slope == 0.0


def test_stage08_rejects_identical_variants_on_slope() -> None:
    # Identical columns: DSR/PBO/bootstrap all pass, but beta_OOS~IS is 0
    # (no IS variance to generalize), so Gate 8.2 fails closed.
    rng = np.random.default_rng(42)
    strong = rng.normal(0.004, 0.01, size=(400, 1))
    matrix = np.hstack([strong, strong])
    outcome = Stage08ScientificValidation().evaluate(
        matrix,
        best_variant_idx=0,
        perturbed_oos_sharpe=1.0,
        bootstrap_pvalue_override=0.001,
    )
    assert outcome.next_state == CampaignState.REJECTED_STATISTICAL
    assert outcome.failure_taxonomy == "HIGH_OVERFITTING_PBO"
    assert outcome.evidence_payload["is_oos_slope"] == 0.0


def test_stage08_validates_strong_variant() -> None:
    outcome = Stage08ScientificValidation().evaluate(
        _strong_single(),
        best_variant_idx=0,
        perturbed_oos_sharpe=1.0,
        bootstrap_pvalue_override=0.001,
    )
    assert outcome.next_state == CampaignState.STATISTICALLY_VALIDATED
    assert outcome.failure_taxonomy == "NONE"
