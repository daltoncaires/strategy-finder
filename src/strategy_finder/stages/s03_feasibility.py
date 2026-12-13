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


@dataclass(frozen=True)
class ExchangeContractSpec:
    """Physical spec of one Binance USD-M perpetual contract (docs/12 §1)."""

    symbol: str
    min_notional_usdt: float
    step_size: float
    tick_size: float
    mark_price_usdt: float
    median_spread_bps: float
    bar_volatility_pct: float
    adv_30d_usdt: float


def evaluate_per_contract(
    contracts: list[ExchangeContractSpec],
    *,
    initial_capital_brl: float,
    usd_brl_rate: float,
    max_gross_leverage: float,
    target_concurrent_positions: int,
    maker_ratio: float,
    avg_holding_bars: float,
    annual_hurdle_brl: float | None = None,
    maker_fee_bps: float = 2.0,
    taker_fee_bps: float = 5.0,
    min_notional_safety_mult: float = 1.25,
    edge_to_friction_ratio: float = 2.0,
    max_adv_participation: float = 0.005,
    min_universe_size: int | None = None,
) -> StageOutcome:
    """Per-contract feasibility gate (docs/12 §1 steps 1-3).

    A contract is tradable when the per-slot notional covers
    ``max(min_notional, step_size*mark) * safety_mult`` and stays within
    the ADV participation cap; at least ``target_concurrent_positions``
    tradable contracts must also clear the friction-vs-edge test
    (expected move over the holding window >= edge_ratio * round trip).
    The Selic hurdle is evidence-only here (docs/12 pass condition is
    capacity + friction); callers wanting the scalar hurdle rejection
    keep using :meth:`Stage03EconomicFeasibility.execute`.
    """
    if not 0.0 <= maker_ratio <= 1.0:
        raise ValueError("maker_ratio must lie in [0, 1]")
    if usd_brl_rate <= 0.0 or not math.isfinite(usd_brl_rate):
        raise ValueError("usd_brl_rate must be > 0")
    if initial_capital_brl <= 0.0:
        raise ValueError("initial_capital_brl must be > 0")
    if target_concurrent_positions < 1:
        raise ValueError("target_concurrent_positions must be >= 1")
    if max_gross_leverage <= 0.0 or avg_holding_bars <= 0.0:
        raise ValueError("max_gross_leverage and avg_holding_bars must be > 0")
    # Fail-closed: NaN comparisons are all False, so non-finite scalars would
    # otherwise pass the range checks above and approve the gate.
    for _name, _value in (
        ("initial_capital_brl", initial_capital_brl),
        ("usd_brl_rate", usd_brl_rate),
        ("max_gross_leverage", max_gross_leverage),
        ("maker_ratio", maker_ratio),
        ("avg_holding_bars", avg_holding_bars),
        ("annual_hurdle_brl", annual_hurdle_brl),
    ):
        if _value is not None and not math.isfinite(_value):
            raise ValueError(f"{_name} must be finite")
    if not contracts:
        return StageOutcome(
            next_state=CampaignState.REJECTED_FEASIBILITY,
            failure_taxonomy=FailureTaxonomy.INSUFFICIENT_CAPACITY,
            evidence_payload={"reason": "no_candidate_contracts", "tradable_contracts_count": 0},
        )

    initial_usdt = (initial_capital_brl / usd_brl_rate) * 0.999
    usable_notional = initial_usdt * max_gross_leverage * 0.85
    per_slot_usdt = usable_notional / target_concurrent_positions

    tradable: list[ExchangeContractSpec] = []
    for c in contracts:
        if (
            c.mark_price_usdt <= 0.0
            or c.step_size < 0.0
            or c.min_notional_usdt < 0.0
            or c.adv_30d_usdt <= 0.0
            or c.median_spread_bps < 0.0
            or c.bar_volatility_pct < 0.0
            or not math.isfinite(c.mark_price_usdt)
            or not math.isfinite(c.step_size)
            or not math.isfinite(c.min_notional_usdt)
            or not math.isfinite(c.adv_30d_usdt)
            or not math.isfinite(c.median_spread_bps)
            or not math.isfinite(c.bar_volatility_pct)
        ):
            raise ValueError(f"Invalid contract spec for {c.symbol!r}")
        required_min = max(c.min_notional_usdt, c.step_size * c.mark_price_usdt) * (
            min_notional_safety_mult
        )
        within_capacity = per_slot_usdt <= c.adv_30d_usdt * max_adv_participation
        if per_slot_usdt >= required_min and within_capacity:
            tradable.append(c)

    if min_universe_size is not None and len(tradable) < min_universe_size:
        return StageOutcome(
            next_state=CampaignState.REJECTED_FEASIBILITY,
            failure_taxonomy=FailureTaxonomy.INSUFFICIENT_CAPACITY,
            evidence_payload={
                "reason": "below_universe_profile_minimum",
                "tradable_contracts_count": len(tradable),
                "min_universe_size": min_universe_size,
                "per_slot_usdt": round(per_slot_usdt, 2),
            },
        )
    if len(tradable) < target_concurrent_positions:
        return StageOutcome(
            next_state=CampaignState.REJECTED_FEASIBILITY,
            failure_taxonomy=FailureTaxonomy.INSUFFICIENT_CAPACITY,
            evidence_payload={
                "initial_usdt": round(initial_usdt, 2),
                "per_slot_usdt": round(per_slot_usdt, 2),
                "tradable_contracts_count": len(tradable),
                "required_concurrent_positions": target_concurrent_positions,
                "tradable_symbols": [c.symbol for c in tradable],
            },
        )

    eff_fee_bps = maker_ratio * maker_fee_bps + (1.0 - maker_ratio) * taker_fee_bps
    viable = 0
    diagnostics: list[dict[str, float | str]] = []
    for c in tradable:
        rt_cost = 2.0 * eff_fee_bps + (1.0 - maker_ratio) * c.median_spread_bps
        move = (c.bar_volatility_pct * 10_000.0) * math.sqrt(avg_holding_bars)
        if move >= edge_to_friction_ratio * rt_cost:
            viable += 1
        diagnostics.append(
            {
                "symbol": c.symbol,
                "round_trip_cost_bps": round(rt_cost, 3),
                "expected_move_bps": round(move, 3),
            }
        )

    base_evidence: dict[str, object] = {
        "initial_usdt": round(initial_usdt, 2),
        "per_slot_usdt": round(per_slot_usdt, 2),
        "tradable_contracts_count": len(tradable),
        "viable_after_friction_count": viable,
        "tradable_symbols": [c.symbol for c in tradable],
    }
    if annual_hurdle_brl is not None:
        base_evidence["annual_hurdle_brl"] = annual_hurdle_brl
    if viable < target_concurrent_positions:
        return StageOutcome(
            next_state=CampaignState.REJECTED_FEASIBILITY,
            failure_taxonomy=FailureTaxonomy.COST_FRICTION_EXCEEDED,
            evidence_payload={**base_evidence, "sample_diagnostics": diagnostics[:5]},
        )
    return StageOutcome(
        next_state=CampaignState.FEASIBILITY_PASSED,
        failure_taxonomy=FailureTaxonomy.NONE,
        evidence_payload=base_evidence,
    )


class Stage03EconomicFeasibility:
    """Fail-closed pre-simulation feasibility gate.

    ``execute`` keeps the scalar model used by the current pipeline wiring;
    ``execute_per_contract`` implements the docs/12 per-contract gate and is
    selected by the pipeline when candidate contract specs are supplied.
    """

    def execute_per_contract(
        self,
        contracts: list[ExchangeContractSpec],
        inp: FeasibilityInput,
        *,
        initial_capital_brl: float | None = None,
        min_universe_size: int | None = None,
    ) -> StageOutcome:
        return evaluate_per_contract(
            contracts,
            initial_capital_brl=(
                initial_capital_brl if initial_capital_brl is not None else inp.initial_capital_brl
            ),
            usd_brl_rate=inp.usd_brl_rate,
            max_gross_leverage=inp.max_gross_leverage,
            target_concurrent_positions=inp.target_concurrent_positions,
            maker_ratio=inp.maker_ratio,
            avg_holding_bars=inp.avg_holding_bars,
            annual_hurdle_brl=inp.annual_hurdle_brl,
            min_universe_size=min_universe_size,
        )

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
        # Fail-closed: NaN comparisons are all False, so a non-finite input
        # would otherwise sail through every range check above and pass.
        for _field in (
            "initial_capital_brl",
            "usd_brl_rate",
            "annual_hurdle_brl",
            "expected_annual_gross_return_brl",
            "max_gross_leverage",
            "maker_ratio",
            "median_spread_bps",
            "bar_volatility_pct",
            "avg_holding_bars",
            "min_notional_usdt",
            "adv_30d_usdt",
        ):
            if not math.isfinite(float(getattr(inp, _field))):
                raise ValueError(f"{_field} must be finite")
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
