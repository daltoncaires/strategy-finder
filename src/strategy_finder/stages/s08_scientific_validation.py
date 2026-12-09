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
    total_trials = max(1.0, k_eff + float(historical_independent_trials))

    g3 = float(np.mean(((returns - np.mean(returns)) / std) ** 3))
    g4 = float(np.mean(((returns - np.mean(returns)) / std) ** 4))
    sr_var = max(
        1e-12,
        (1.0 - g3 * sr + ((g4 - 1.0) / 4.0) * (sr**2)) / (n - 1),
    )
    sr_std = math.sqrt(sr_var)

    if total_trials <= 1.0:
        sr0 = 0.0
    else:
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
    """Compute Probability of Backtest Overfitting (PBO), median OOS Sharpe, and IS-OOS slope."""
    t_len, n_variants = variant_returns.shape
    if t_len < n_splits * 4 or n_variants < 1:
        return 1.0, 0.0, 0.0

    blocks = np.array_split(np.arange(t_len), n_splits)
    combos = list(itertools.combinations(range(n_splits), n_test_splits))
    logits: list[float] = []
    oos_sharpes: list[float] = []
    is_sharpes: list[float] = []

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
    if len(is_sharpes) >= 2 and np.std(is_sharpes) > 1e-12:
        slope = float(np.polyfit(is_sharpes, oos_sharpes, 1)[0])
    return pbo, median_oos, slope


def compute_circular_block_bootstrap_pvalue(
    returns: NDArray[np.float64],
    block_size: int = 10,
    iterations: int = 2000,
    seed: int = 42,
    ann_factor: float = 252.0,
) -> float:
    """Compute empirical p-value of observed Sharpe against zero-mean circular block bootstrap."""
    n = len(returns)
    if n < block_size * 2:
        return 1.0
    observed_sr = _annualized_sharpe(returns, ann_factor)
    centered = returns - np.mean(returns)
    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(n / block_size)

    exceed_count = 0
    for _ in range(iterations):
        starts = rng.integers(0, n, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_size) % n for s in starts])[:n]
        boot_sr = _annualized_sharpe(centered[idx], ann_factor)
        if boot_sr >= observed_sr:
            exceed_count += 1
    return float((exceed_count + 1) / (iterations + 1))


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
    ) -> StageOutcome:
        """Run all statistical gates and return a StageOutcome."""
        best_ret = variant_returns[:, best_variant_idx]
        k_eff = compute_effective_trials(variant_returns)
        dsr = compute_deflated_sharpe_ratio(
            best_ret,
            k_eff=k_eff,
            historical_independent_trials=historical_independent_trials,
        )

        if dsr < self.config.min_dsr:
            return StageOutcome(
                next_state=CampaignState.REJECTED_STATISTICAL,
                failure_taxonomy=FailureTaxonomy.LOW_DEFLATED_SHARPE,
                evidence_payload={"dsr": dsr, "k_eff": k_eff},
            )

        pbo, median_oos_sr, is_oos_slope = compute_cpcv_pbo(
            variant_returns,
            n_splits=self.config.cpcv_n_splits,
            n_test_splits=self.config.cpcv_n_test_splits,
            embargo_bars=self.config.embargo_bars,
            ann_factor=self.config.annualization_factor,
        )

        if (
            pbo > self.config.max_pbo
            or median_oos_sr < self.config.min_median_oos_sharpe
            or (variant_returns.shape[1] >= 2 and is_oos_slope <= 0.0)
        ):
            return StageOutcome(
                next_state=CampaignState.REJECTED_STATISTICAL,
                failure_taxonomy=FailureTaxonomy.HIGH_OVERFITTING_PBO,
                evidence_payload={
                    "dsr": dsr,
                    "pbo": pbo,
                    "median_oos_sharpe": median_oos_sr,
                    "is_oos_slope": is_oos_slope,
                },
            )

        p_val = compute_circular_block_bootstrap_pvalue(
            best_ret,
            iterations=self.config.bootstrap_iterations,
            ann_factor=self.config.annualization_factor,
        )
        if p_val >= self.config.max_bootstrap_pvalue:
            return StageOutcome(
                next_state=CampaignState.REJECTED_STATISTICAL,
                failure_taxonomy=FailureTaxonomy.BOOTSTRAP_NULL_NOT_REJECTED,
                evidence_payload={"dsr": dsr, "pbo": pbo, "bootstrap_pvalue": p_val},
            )

        if (
            perturbed_oos_sharpe is not None
            and perturbed_oos_sharpe < self.config.min_perturbed_sharpe
        ):
            return StageOutcome(
                next_state=CampaignState.REJECTED_STATISTICAL,
                failure_taxonomy=FailureTaxonomy.EXECUTION_FRAGILITY,
                evidence_payload={
                    "dsr": dsr,
                    "pbo": pbo,
                    "bootstrap_pvalue": p_val,
                    "perturbed_oos_sharpe": perturbed_oos_sharpe,
                },
            )

        return StageOutcome(
            next_state=CampaignState.STATISTICALLY_VALIDATED,
            failure_taxonomy=FailureTaxonomy.NONE,
            evidence_payload={
                "dsr": dsr,
                "k_eff": k_eff,
                "pbo": pbo,
                "median_oos_sharpe": median_oos_sr,
                "is_oos_slope": is_oos_slope,
                "bootstrap_pvalue": p_val,
                "perturbed_oos_sharpe": perturbed_oos_sharpe,
            },
        )
