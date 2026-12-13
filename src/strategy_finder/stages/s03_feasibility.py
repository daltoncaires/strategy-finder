"""Stage 03: Pre-simulation Economic Feasibility Gate."""

from __future__ import annotations

import math
from dataclasses import dataclass

from strategy_finder.domain.state_machine import CampaignState, StageOutcome
from strategy_finder.domain.taxonomy import FailureTaxonomy


@dataclass(frozen=True)
class FeasibilityInput:
    """Inputs for Stage 03 capital, capacity, friction, and hurdle check."""

    initial_capital_brl: float
    usd_brl_rate: float
    annual_hurdle_brl: float
    expected_annual_gross_return_brl: float
    max_gross_leverage: float
    target_concurrent_positions: int
    maker_ratio: float
    median_spread_bps: float
    bar_volatility_pct: float
    avg_holding_bars: float
    min_notional_usdt: float
    adv_30d_usdt: float


class Stage03EconomicFeasibility:
    """Fail-closed pre-simulation feasibility gate."""

    def execute(self, inp: FeasibilityInput) -> StageOutcome:
        if not 0.0 <= inp.maker_ratio <= 1.0:
            raise ValueError("maker_ratio must lie in [0, 1]")
        if inp.usd_brl_rate <= 0.0 or not math.isfinite(inp.usd_brl_rate):
            raise ValueError("usd_brl_rate must be > 0")
        if inp.initial_capital_brl <= 0.0:
            raise ValueError("initial_capital_brl must be > 0")
        if inp.target_concurrent_positions < 1:
            raise ValueError("target_concurrent_positions must be >= 1")
        if inp.max_gross_leverage <= 0.0 or inp.adv_30d_usdt <= 0.0 or inp.min_notional_usdt < 0.0:
            raise ValueError(
                "max_gross_leverage/adv_30d_usdt must be > 0 and min_notional_usdt >= 0"
            )
        if (
            inp.median_spread_bps < 0.0
            or inp.bar_volatility_pct < 0.0
            or inp.avg_holding_bars <= 0.0
        ):
            raise ValueError(
                "median_spread_bps/bar_volatility_pct must be >= 0 and avg_holding_bars > 0"
            )
        initial_usdt = (inp.initial_capital_brl / inp.usd_brl_rate) * 0.999
        usable_notional = initial_usdt * inp.max_gross_leverage * 0.85
        per_slot_usdt = usable_notional / max(1, inp.target_concurrent_positions)

        if per_slot_usdt < inp.min_notional_usdt * 1.25 or per_slot_usdt > inp.adv_30d_usdt * 0.005:
            return StageOutcome(
                next_state=CampaignState.REJECTED_FEASIBILITY,
                failure_taxonomy=FailureTaxonomy.INSUFFICIENT_CAPACITY,
                evidence_payload={"per_slot_usdt": per_slot_usdt},
            )

        eff_fee_bps = inp.maker_ratio * 2.0 + (1.0 - inp.maker_ratio) * 5.0
        rt_cost_bps = 2.0 * eff_fee_bps + (1.0 - inp.maker_ratio) * inp.median_spread_bps
        expected_move_bps = (inp.bar_volatility_pct * 10000.0) * math.sqrt(
            max(1.0, inp.avg_holding_bars)
        )

        if expected_move_bps < 2.0 * rt_cost_bps:
            return StageOutcome(
                next_state=CampaignState.REJECTED_FEASIBILITY,
                failure_taxonomy=FailureTaxonomy.COST_FRICTION_EXCEEDED,
                evidence_payload={
                    "expected_move_bps": expected_move_bps,
                    "round_trip_cost_bps": rt_cost_bps,
                },
            )

        if inp.expected_annual_gross_return_brl < inp.annual_hurdle_brl:
            return StageOutcome(
                next_state=CampaignState.REJECTED_FEASIBILITY,
                failure_taxonomy=FailureTaxonomy.BELOW_SELIC_HURDLE,
                evidence_payload={
                    "expected_annual_gross_return_brl": inp.expected_annual_gross_return_brl,
                    "annual_hurdle_brl": inp.annual_hurdle_brl,
                },
            )

        return StageOutcome(
            next_state=CampaignState.FEASIBILITY_PASSED,
            failure_taxonomy=FailureTaxonomy.NONE,
            evidence_payload={
                "per_slot_usdt": per_slot_usdt,
                "expected_move_bps": expected_move_bps,
                "round_trip_cost_bps": rt_cost_bps,
                "annual_hurdle_brl": inp.annual_hurdle_brl,
            },
        )
