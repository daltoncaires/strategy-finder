"""Stage 08: Scientific Validation (DSR, CPCV/PBO, Circular Block-Bootstrap, Stress)."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from strategy_finder.domain.state_machine import CampaignState, StageOutcome
from strategy_finder.domain.taxonomy import FailureTaxonomy

EULER_MASCHERONI = 0.5772156649015329

#: Bars per year for each supported cadence (crypto trades 24/7).
BARS_PER_YEAR: dict[str, float] = {
    "1m": 525_600.0,
    "5m": 105_120.0,
    "15m": 35_040.0,
    "1h": 8_760.0,
    "4h": 2_190.0,
}


def annualization_factor_for(cadence: str) -> float:
    """Return the number of bars per year used to annualise a per-bar Sharpe."""
    try:
        return BARS_PER_YEAR[cadence]
    except KeyError as exc:
        raise ValueError(f"Unsupported cadence for annualisation: {cadence!r}") from exc


@dataclass(frozen=True)
class Stage08Config:
    """Thresholds for Stage 08 sequential fail-closed gates."""

    min_dsr: float = 0.95
    max_pbo: float = 0.20
    min_median_oos_sharpe: float = 0.80
    max_bootstrap_pvalue: float = 0.01
    min_perturbed_sharpe: float = 0.50
    cpcv_n_splits: int = 10
    cpcv_n_test_splits: int = 2
    embargo_bars: int = 5
    bootstrap_iterations: int = 2000
    #: Bars per year. ``252`` is the daily-bar default; intraday callers must use
    #: :func:`stage08_config_for` so the OOS Sharpe gate is on the same scale.
    annualization_factor: float = 252.0


def stage08_config_for(cadence: str) -> Stage08Config:
    """Config whose Sharpe annualisation matches the panel cadence."""
    return Stage08Config(annualization_factor=annualization_factor_for(cadence))


def derive_embargo_bars(max_holding_bars: int) -> int:
    """CPCV embargo ``h = 2 * tau_max_hold`` (docs/04 §3): purged neighbours
    must clear the longest possible holding window on both sides."""
    if max_holding_bars < 1:
        raise ValueError("max_holding_bars must be >= 1")
    return 2 * int(max_holding_bars)


def _annualized_sharpe(returns: NDArray[np.float64], ann_factor: float) -> float:
    if len(returns) < 2:
        return 0.0
    std = float(np.std(returns, ddof=1))
    if std <= 1e-12:
        return 0.0
    return float(np.mean(returns) / std * math.sqrt(ann_factor))


def compute_effective_trials(variant_returns: NDArray[np.float64]) -> float:
    """Compute effective independent trials K_eff from correlation matrix eigenvalues."""
    if variant_returns.ndim != 2 or variant_returns.shape[1] <= 1:
        return 1.0
    corr = np.corrcoef(variant_returns, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    eigvals = np.linalg.eigvalsh(corr)
    eigvals = np.maximum(eigvals, 0.0)
    denom = float(np.sum(eigvals**2))
    if denom <= 1e-12:
        return 1.0
    k_eff = float((np.sum(eigvals) ** 2) / denom)
    return max(1.0, k_eff)


def compute_deflated_sharpe_ratio(
    returns: NDArray[np.float64],
    k_eff: float,
    historical_independent_trials: int = 0,
) -> float:
    """Deflated Sharpe Ratio with the skew/kurtosis-adjusted variance of docs/04.

    ``V[SR] = (1 - g3*SR + ((g4 - 1)/4)*SR^2) / (T - 1)`` drives both the
    expected maximum under the null (``SR0``) and the z-statistic, so the
    non-normal tail correction applies consistently to the benchmark and test.
    """
    n = len(returns)
    if n < 10:
        return 0.0
    std = float(np.std(returns, ddof=1))
    if std <= 1e-12:
        return 0.0
    sr = float(np.mean(returns) / std)
    # docs/04 skeleton: K_total floored at 2 so even a single effective trial
    # faces a positive SR0 benchmark instead of a free pass.
    total_trials = max(2.0, k_eff + float(historical_independent_trials))

    g3 = float(np.mean(((returns - np.mean(returns)) / std) ** 3))
    g4 = float(np.mean(((returns - np.mean(returns)) / std) ** 4))
    sr_var = max(
        1e-12,
        (1.0 - g3 * sr + ((g4 - 1.0) / 4.0) * (sr**2)) / (n - 1),
    )
    sr_std = math.sqrt(sr_var)

    z1 = norm.ppf(1.0 - 1.0 / total_trials)
    z2 = norm.ppf(1.0 - 1.0 / (total_trials * math.e))
    sr0 = sr_std * ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2)

    return float(norm.cdf((sr - sr0) / sr_std))


def compute_cpcv_pbo(
    variant_returns: NDArray[np.float64],
    n_splits: int = 10,
    n_test_splits: int = 2,
    embargo_bars: int = 5,
    ann_factor: float = 252.0,
) -> tuple[float, float, float]:
    """Compute Probability of Backtest Overfitting (PBO), median OOS Sharpe, and IS-OOS slope.

    The slope (docs/13 Gate 8.2: ``beta_OOS~IS > 0``) is the cross-variant
    regression of mean OOS Sharpe on mean IS Sharpe across CPCV combos: it
    is positive exactly when the in-sample variant ranking generalizes
    out-of-sample.  (A combo-wise winner regression was replaced because
    CPCV complementarity makes it mechanically negative for episodic
    signals even when selection generalizes perfectly.)
    """
    t_len, n_variants = variant_returns.shape
    if t_len < n_splits * 4 or n_variants < 1:
        return 1.0, 0.0, 0.0

    blocks = np.array_split(np.arange(t_len), n_splits)
    combos = list(itertools.combinations(range(n_splits), n_test_splits))
    logits: list[float] = []
    oos_sharpes: list[float] = []
    is_sharpes: list[float] = []
    is_totals = np.zeros(n_variants, dtype=np.float64)
    oos_totals = np.zeros(n_variants, dtype=np.float64)
    combo_count = 0

    for test_idx_tuple in combos:
        test_set = set(test_idx_tuple)
        oos_indices = np.concatenate([blocks[i] for i in test_idx_tuple])
        is_parts: list[NDArray[np.intp]] = []
        for i in range(n_splits):
            if i in test_set:
                continue
            blk = blocks[i]
            if (i - 1) in test_set and len(blk) > embargo_bars:
                blk = blk[embargo_bars:]
            if (i + 1) in test_set and len(blk) > embargo_bars:
                blk = blk[:-embargo_bars]
            if len(blk) > 0:
                is_parts.append(blk)
        if not is_parts:
            continue
        is_indices = np.concatenate(is_parts)

        is_sr = np.array(
            [
                _annualized_sharpe(variant_returns[is_indices, v], ann_factor)
                for v in range(n_variants)
            ]
        )
        oos_sr = np.array(
            [
                _annualized_sharpe(variant_returns[oos_indices, v], ann_factor)
                for v in range(n_variants)
            ]
        )
        best_v = int(np.argmax(is_sr))
        best_oos = float(oos_sr[best_v])
        is_sharpes.append(float(is_sr[best_v]))
        oos_sharpes.append(best_oos)
        is_totals += is_sr
        oos_totals += oos_sr
        combo_count += 1

        if n_variants == 1:
            logits.append(-1.0 if best_oos > 0 else 1.0)
        else:
            rank = float(np.sum(oos_sr <= best_oos)) / float(n_variants + 1)
            rank = min(max(rank, 1e-6), 1.0 - 1e-6)
            logits.append(math.log((1.0 - rank) / rank))

    if not logits:
        return 1.0, 0.0, 0.0

    pbo = float(np.mean(np.array(logits) >= 0.0))
    median_oos = float(np.median(oos_sharpes))
    slope = 0.0
    if n_variants >= 2 and combo_count > 0:
        is_means = is_totals / combo_count
        oos_means = oos_totals / combo_count
        if np.std(is_means) > 1e-12:
            slope = float(np.polyfit(is_means, oos_means, 1)[0])
    return pbo, median_oos, slope


def estimate_block_length(returns: NDArray[np.float64]) -> int:
    """Mean stationary-block length from lag-1 autocorrelation (Politis-White style).

    ``L = 2*(1+rho)/(1-rho)``-type scaling, clamped to ``[5, 50]`` so short or
    near-independent series still yield a usable block distribution.
    """
    if len(returns) < 10:
        return 5
    centered = returns - np.mean(returns)
    denom = float(np.dot(centered, centered))
    if denom <= 1e-12:
        return 5
    rho = float(np.dot(centered[:-1], centered[1:]) / denom)
    rho = min(max(rho, -0.9), 0.9)
    length = int(round((1.0 + rho) / max(1e-6, (1.0 - rho))))
    return int(min(50, max(5, length)))


def compute_stationary_block_bootstrap_pvalue(
    returns: NDArray[np.float64],
    block_size: int | None = None,
    iterations: int = 2000,
    seed: int = 42,
    ann_factor: float = 252.0,
) -> float:
    """Empirical p-value under Politis-Romano Stationary Block Bootstrap.

    Geometric block lengths (mean ``block_size``, auto-estimated from return
    autocorrelation when not given) resample the *centered* return series
    circularly; the observed annualised Sharpe is compared against that null.
    This is the returns-level form of docs/04 §4: Stage 08 receives net
    returns only, so the signal-level recompute (fees/funding per permuted
    signal) belongs to a Stage 07 replay, not this gate's contract.
    """
    n = len(returns)
    mean_len = (
        float(block_size) if block_size is not None else float(estimate_block_length(returns))
    )
    if n < max(20, int(mean_len) * 2):
        return 1.0
    observed_sr = _annualized_sharpe(returns, ann_factor)
    centered = returns - np.mean(returns)
    rng = np.random.default_rng(seed)
    p_new = 1.0 / mean_len

    exceed_count = 0
    for _ in range(iterations):
        idx = np.empty(n, dtype=np.int64)
        pos = int(rng.integers(0, n))
        for i in range(n):
            idx[i] = pos
            pos = (pos + 1) % n if rng.random() >= p_new else int(rng.integers(0, n))
        boot_sr = _annualized_sharpe(centered[idx], ann_factor)
        if boot_sr >= observed_sr:
            exceed_count += 1
    return float((exceed_count + 1) / (iterations + 1))


#: Back-compat alias (pre-stationary name); delegates to the stationary form.
compute_circular_block_bootstrap_pvalue = compute_stationary_block_bootstrap_pvalue


class Stage08ScientificValidation:
    """Executes Gates 8.1 through 8.4 in fail-closed sequential order."""

    def __init__(self, config: Stage08Config | None = None) -> None:
        self.config = config or Stage08Config()

    def evaluate(
        self,
        variant_returns: NDArray[np.float64],
        best_variant_idx: int = 0,
        historical_independent_trials: int = 0,
        perturbed_oos_sharpe: float | None = None,
        bootstrap_pvalue_override: float | None = None,
    ) -> StageOutcome:
        """``bootstrap_pvalue_override`` carries a signal-level stationary
        bootstrap p-value computed by Stage 07 replay (docs/04 §4 algorithm);
        when supplied it replaces the returns-level null in Gate 8.3."""
        """Run all statistical gates and return a StageOutcome."""
        matrix = np.asarray(variant_returns, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[0] < 10 or matrix.shape[1] < 1:
            return StageOutcome(
                next_state=CampaignState.REJECTED_STATISTICAL,
                failure_taxonomy=FailureTaxonomy.LOW_DEFLATED_SHARPE,
                evidence_payload={
                    "reason": "insufficient_variant_returns",
                    "shape": list(matrix.shape),
                },
            )
        if not 0 <= best_variant_idx < matrix.shape[1]:
            raise ValueError(
                f"best_variant_idx {best_variant_idx} out of range for {matrix.shape[1]} variants"
            )
        if not np.all(np.isfinite(matrix)):
            return StageOutcome(
                next_state=CampaignState.REJECTED_STATISTICAL,
                failure_taxonomy=FailureTaxonomy.LOW_DEFLATED_SHARPE,
                evidence_payload={"reason": "non_finite_variant_returns"},
            )
        if perturbed_oos_sharpe is not None and not math.isfinite(float(perturbed_oos_sharpe)):
            return StageOutcome(
                next_state=CampaignState.REJECTED_STATISTICAL,
                failure_taxonomy=FailureTaxonomy.EXECUTION_FRAGILITY,
                evidence_payload={"reason": "non_finite_perturbed_sharpe"},
            )
        variant_returns = matrix
        best_ret = variant_returns[:, best_variant_idx]
        k_eff = compute_effective_trials(variant_returns)
        dsr = compute_deflated_sharpe_ratio(
            best_ret,
            k_eff=k_eff,
            historical_independent_trials=historical_independent_trials,
        )

        # Compute every gate metric up front so each verdict (pass or fail)
        # carries complete evidence — no downstream fabrication of defaults.
        pbo, median_oos_sr, is_oos_slope = compute_cpcv_pbo(
            variant_returns,
            n_splits=self.config.cpcv_n_splits,
            n_test_splits=self.config.cpcv_n_test_splits,
            embargo_bars=self.config.embargo_bars,
            ann_factor=self.config.annualization_factor,
        )
        if bootstrap_pvalue_override is not None:
            if not math.isfinite(float(bootstrap_pvalue_override)) or not (
                0.0 <= float(bootstrap_pvalue_override) <= 1.0
            ):
                return StageOutcome(
                    next_state=CampaignState.REJECTED_STATISTICAL,
                    failure_taxonomy=FailureTaxonomy.BOOTSTRAP_NULL_NOT_REJECTED,
                    evidence_payload={"reason": "non_finite_signal_bootstrap_pvalue"},
                )
            p_val = float(bootstrap_pvalue_override)
        else:
            p_val = compute_stationary_block_bootstrap_pvalue(
                best_ret,
                iterations=self.config.bootstrap_iterations,
                ann_factor=self.config.annualization_factor,
            )
        full_evidence: dict[str, object] = {
            "dsr": float(dsr),
            "k_eff": float(k_eff),
            "k_historical": int(historical_independent_trials),
            "selected_variant_index": int(best_variant_idx),
            "pbo": float(pbo),
            "median_oos_sharpe": float(median_oos_sr),
            "is_oos_slope": float(is_oos_slope),
            "bootstrap_pvalue": float(p_val),
            "perturbed_oos_sharpe": (
                float(perturbed_oos_sharpe) if perturbed_oos_sharpe is not None else None
            ),
        }

        if dsr < self.config.min_dsr:
            return StageOutcome(
                next_state=CampaignState.REJECTED_STATISTICAL,
                failure_taxonomy=FailureTaxonomy.LOW_DEFLATED_SHARPE,
                evidence_payload=dict(full_evidence),
            )

        if (
            pbo > self.config.max_pbo
            or median_oos_sr < self.config.min_median_oos_sharpe
            or (variant_returns.shape[1] >= 2 and is_oos_slope <= 0.0)
        ):
            # docs/13: high PBO with a still-deflated-significant DSR signals
            # regime instability rather than pure overfitting.
            taxonomy = (
                FailureTaxonomy.REGIME_INSTABILITY
                if pbo > self.config.max_pbo and dsr > 0.85
                else FailureTaxonomy.HIGH_OVERFITTING_PBO
            )
            return StageOutcome(
                next_state=CampaignState.REJECTED_STATISTICAL,
                failure_taxonomy=taxonomy,
                evidence_payload=dict(full_evidence),
            )

        if p_val >= self.config.max_bootstrap_pvalue:
            return StageOutcome(
                next_state=CampaignState.REJECTED_STATISTICAL,
                failure_taxonomy=FailureTaxonomy.BOOTSTRAP_NULL_NOT_REJECTED,
                evidence_payload=dict(full_evidence),
            )

        if perturbed_oos_sharpe is None:
            # Gate 8.4 is mandatory and fail-closed (docs/13): the caller must
            # replay the winner under +1-bar delay and 1.5x costs (see
            # Stage07UniversalResearchEngine.perturbed_winner_sharpe).
            return StageOutcome(
                next_state=CampaignState.REJECTED_STATISTICAL,
                failure_taxonomy=FailureTaxonomy.EXECUTION_FRAGILITY,
                evidence_payload={**full_evidence, "reason": "perturbation_not_computed"},
            )
        if perturbed_oos_sharpe < self.config.min_perturbed_sharpe:
            return StageOutcome(
                next_state=CampaignState.REJECTED_STATISTICAL,
                failure_taxonomy=FailureTaxonomy.EXECUTION_FRAGILITY,
                evidence_payload=dict(full_evidence),
            )

        return StageOutcome(
            next_state=CampaignState.STATISTICALLY_VALIDATED,
            failure_taxonomy=FailureTaxonomy.NONE,
            evidence_payload=dict(full_evidence),
        )
