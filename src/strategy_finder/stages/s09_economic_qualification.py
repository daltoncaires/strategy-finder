"""Stage 09: Economic qualification of BRL net excess return vs TESOURO_SELIC_NET_BRL."""

from __future__ import annotations

import math
from dataclasses import dataclass

from strategy_finder.domain.state_machine import CampaignState, StageOutcome
from strategy_finder.domain.taxonomy import FailureTaxonomy


@dataclass(frozen=True)
class BRLAccountingInputs:
    """Inputs for the dual-ledger BRL decomposition (hedged vs unhedged)."""

    initial_capital_brl: float
    strategy_return_usdt: float
    usd_brl_entry_ask: float
    usd_brl_exit_bid: float
    tesouro_selic_net_brl_return: float
    selic_effective_return: float
    sofr_return: float
    horizon_years: float
    max_drawdown_oos: float
    spot_fee: float = 0.001
    ir_rate: float = 0.15
    hedge_cost_annual: float = 0.0045


def compute_brl_returns(inp: BRLAccountingInputs) -> dict[str, float]:
    """Decompose the artifact's USDT return into net BRL (hedged and unhedged)."""
    c0 = inp.initial_capital_brl
    entry_usdt = c0 / (inp.usd_brl_entry_ask * (1.0 + inp.spot_fee))
    final_usdt = entry_usdt * (1.0 + inp.strategy_return_usdt)

    gross_brl_unhedged = final_usdt * inp.usd_brl_exit_bid * (1.0 - inp.spot_fee)
    gain_unhedged = max(0.0, gross_brl_unhedged - c0)
    net_brl_unhedged = gross_brl_unhedged - inp.ir_rate * gain_unhedged
    r_unhedged = net_brl_unhedged / c0 - 1.0

    carry = (1.0 + inp.selic_effective_return) / (1.0 + inp.sofr_return) - 1.0
    # Annual hedge cost compounded as a retention factor (docs/03 annual psi):
    # (1-psi)^h, not 1 - [(1+psi)^h - 1] which overstates drag for h != 1 and
    # turns negative for very long horizons.
    hedge_factor = (1.0 - inp.hedge_cost_annual) ** inp.horizon_years
    gross_hedged = (1.0 + inp.strategy_return_usdt) * (1.0 + carry) * hedge_factor - 1.0
    net_hedged = gross_hedged - inp.ir_rate * max(0.0, gross_hedged)
    r_hedged = net_hedged

    return {
        "artifact_brl_unhedged_return": r_unhedged,
        "artifact_brl_hedged_return": r_hedged,
        "delta_r_brl_unhedged": r_unhedged - inp.tesouro_selic_net_brl_return,
        "delta_r_brl_hedged": r_hedged - inp.tesouro_selic_net_brl_return,
    }


class Stage09EconomicQualification:
    """Evaluates BRL net excess return (hedged & unhedged) and OOS max drawdown."""

    def __init__(self, annual_risk_premium_pp: float = 0.0670, max_dd: float = 0.10) -> None:
        self.annual_risk_premium_pp = annual_risk_premium_pp
        self.max_dd = max_dd

    @property
    def stage_name(self) -> str:
        return "stage_09_economic_qualification"

    def evaluate(self, inp: BRLAccountingInputs) -> StageOutcome:
        """Compute the BRL decomposition and apply the Gate 09 hurdle."""
        numeric = (
            inp.initial_capital_brl,
            inp.strategy_return_usdt,
            inp.usd_brl_entry_ask,
            inp.usd_brl_exit_bid,
            inp.tesouro_selic_net_brl_return,
            inp.selic_effective_return,
            inp.sofr_return,
            inp.horizon_years,
            inp.max_drawdown_oos,
            inp.spot_fee,
            inp.ir_rate,
            inp.hedge_cost_annual,
        )
        if not all(math.isfinite(v) for v in numeric):
            return StageOutcome(
                next_state=CampaignState.REJECTED_ECONOMIC_HURDLE,
                failure_taxonomy=FailureTaxonomy.BELOW_SELIC_HURDLE,
                evidence_payload={"reason": "non_finite_inputs"},
            )
        if (
            inp.initial_capital_brl <= 0.0
            or inp.usd_brl_entry_ask <= 0.0
            or inp.usd_brl_exit_bid <= 0.0
            or inp.horizon_years <= 0.0
            or not (0.0 <= inp.spot_fee < 1.0)
            or not (0.0 <= inp.ir_rate < 1.0)
            or not (0.0 <= inp.hedge_cost_annual < 1.0)
            or inp.max_drawdown_oos < 0.0
        ):
            return StageOutcome(
                next_state=CampaignState.REJECTED_ECONOMIC_HURDLE,
                failure_taxonomy=FailureTaxonomy.BELOW_SELIC_HURDLE,
                evidence_payload={"reason": "invalid_inputs"},
            )
        metrics = compute_brl_returns(inp)
        if not all(math.isfinite(v) for v in metrics.values()):
            return StageOutcome(
                next_state=CampaignState.REJECTED_ECONOMIC_HURDLE,
                failure_taxonomy=FailureTaxonomy.BELOW_SELIC_HURDLE,
                evidence_payload={"reason": "non_finite_computed_returns"},
            )
        required_excess = (1.0 + self.annual_risk_premium_pp) ** inp.horizon_years - 1.0
        evidence = {
            **{k: round(v, 6) for k, v in metrics.items()},
            "tesouro_selic_net_brl": round(inp.tesouro_selic_net_brl_return, 6),
            "required_excess_period": round(required_excess, 6),
            "max_drawdown_oos": round(inp.max_drawdown_oos, 6),
        }

        if inp.max_drawdown_oos > self.max_dd:
            return StageOutcome(
                next_state=CampaignState.REJECTED_ECONOMIC_HURDLE,
                failure_taxonomy=FailureTaxonomy.DRAWDOWN_LIMIT_BREACHED,
                evidence_payload={**evidence, "reason": "DRAWDOWN_LIMIT_BREACHED"},
            )
        if metrics["delta_r_brl_hedged"] < required_excess:
            return StageOutcome(
                next_state=CampaignState.REJECTED_ECONOMIC_HURDLE,
                failure_taxonomy=FailureTaxonomy.BELOW_SELIC_HURDLE,
                evidence_payload={**evidence, "reason": "BELOW_SELIC_HURDLE"},
            )
        return StageOutcome(
            next_state=CampaignState.ECONOMICALLY_QUALIFIED,
            failure_taxonomy=FailureTaxonomy.NONE,
            evidence_payload=evidence,
        )

    def execute(
        self,
        artifact_return_brl_hedged: float,
        artifact_return_brl_unhedged: float,
        tesouro_selic_net_brl: float,
        max_drawdown_oos: float,
        horizon_days: int = 252,
    ) -> StageOutcome:
        """Legacy direct-return entry point retained for callers with precomputed BRL returns."""
        if (
            not all(
                math.isfinite(v)
                for v in (
                    artifact_return_brl_hedged,
                    artifact_return_brl_unhedged,
                    tesouro_selic_net_brl,
                    max_drawdown_oos,
                )
            )
            or horizon_days < 1
        ):
            return StageOutcome(
                next_state=CampaignState.REJECTED_ECONOMIC_HURDLE,
                failure_taxonomy=FailureTaxonomy.BELOW_SELIC_HURDLE,
                evidence_payload={"reason": "non_finite_or_invalid_inputs"},
            )
        horizon_years = horizon_days / 252.0
        required_excess = (1.0 + self.annual_risk_premium_pp) ** horizon_years - 1.0
        delta_r_hedged = artifact_return_brl_hedged - tesouro_selic_net_brl
        delta_r_unhedged = artifact_return_brl_unhedged - tesouro_selic_net_brl
        evidence = {
            "delta_r_brl_hedged": delta_r_hedged,
            "delta_r_brl_unhedged": delta_r_unhedged,
            "required_excess_period": required_excess,
            "max_drawdown_oos": max_drawdown_oos,
        }
        if max_drawdown_oos > self.max_dd:
            return StageOutcome(
                next_state=CampaignState.REJECTED_ECONOMIC_HURDLE,
                failure_taxonomy=FailureTaxonomy.DRAWDOWN_LIMIT_BREACHED,
                evidence_payload={**evidence, "reason": "DRAWDOWN_LIMIT_BREACHED"},
            )
        if delta_r_hedged < required_excess:
            return StageOutcome(
                next_state=CampaignState.REJECTED_ECONOMIC_HURDLE,
                failure_taxonomy=FailureTaxonomy.BELOW_SELIC_HURDLE,
                evidence_payload={**evidence, "reason": "BELOW_SELIC_HURDLE"},
            )
        return StageOutcome(
            next_state=CampaignState.ECONOMICALLY_QUALIFIED,
            failure_taxonomy=FailureTaxonomy.NONE,
            evidence_payload=evidence,
        )
