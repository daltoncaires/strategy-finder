"""Stage 04: Campaign Designer (sample size, statistical power, compute budget)."""

from __future__ import annotations

import math

from scipy.stats import norm

from strategy_finder.domain.state_machine import CampaignState, StageOutcome
from strategy_finder.domain.taxonomy import FailureTaxonomy


def required_bars_for_power(
    target_annual_sharpe: float,
    *,
    annualization_factor: float = 252.0,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Minimum bar count to detect ``target_annual_sharpe`` at ``alpha`` and ``power``.

    Uses the standard one-sided Sharpe test approximation
    ``n = ((z_{1-alpha} + z_{power}) / SR_bar)^2`` with
    ``SR_bar = SR_annual / sqrt(annualization_factor)``.
    """
    if target_annual_sharpe <= 0.0 or not math.isfinite(target_annual_sharpe):
        raise ValueError("target_annual_sharpe must be > 0")
    if not math.isfinite(annualization_factor) or annualization_factor <= 0.0:
        raise ValueError("annualization_factor must be > 0")
    if not 0.0 < alpha < 1.0 or not 0.0 < power < 1.0:
        raise ValueError("alpha and power must lie in (0, 1)")
    z_alpha = float(norm.ppf(1.0 - alpha))
    z_power = float(norm.ppf(power))
    sr_bar = target_annual_sharpe / math.sqrt(annualization_factor)
    return int(math.ceil(((z_alpha + z_power) / sr_bar) ** 2))


class Stage04CampaignDesigner:
    """Verifies minimum sample size and compute budget before locking PiT data."""

    def execute(
        self,
        planned_bars: int,
        min_required_bars: int | None = None,
        allocated_compute_budget_sec: float = 3600.0,
        *,
        target_annual_sharpe: float = 0.80,
        annualization_factor: float = 252.0,
        alpha: float = 0.05,
        power: float = 0.80,
    ) -> StageOutcome:
        if planned_bars < 1:
            raise ValueError("planned_bars must be >= 1")
        if min_required_bars is not None and min_required_bars < 1:
            raise ValueError("min_required_bars must be >= 1 when provided")
        if not math.isfinite(allocated_compute_budget_sec) or allocated_compute_budget_sec <= 0.0:
            raise ValueError("allocated_compute_budget_sec must be > 0")
        required = (
            min_required_bars
            if min_required_bars is not None
            else required_bars_for_power(
                target_annual_sharpe,
                annualization_factor=annualization_factor,
                alpha=alpha,
                power=power,
            )
        )
        if planned_bars < required:
            return StageOutcome(
                next_state=CampaignState.INCONCLUSIVE_POWER_DEFICIT,
                failure_taxonomy=FailureTaxonomy.COMPUTE_BUDGET_EXCEEDED,
                evidence_payload={
                    "planned_bars": planned_bars,
                    "required_bars": required,
                    "target_annual_sharpe": target_annual_sharpe,
                    "alpha": alpha,
                    "power": power,
                },
            )
        return StageOutcome(
            next_state=CampaignState.CAMPAIGN_DESIGNED,
            failure_taxonomy=FailureTaxonomy.NONE,
            evidence_payload={
                "planned_bars": planned_bars,
                "required_bars": required,
                "allocated_compute_budget_sec": allocated_compute_budget_sec,
            },
        )
