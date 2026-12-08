"""Stage 09: Economic Qualification vs TESOURO_SELIC_NET_BRL."""

from __future__ import annotations

from strategy_finder.domain.state_machine import CampaignState, StageOutcome


class Stage09EconomicQualification:
    """Evaluates BRL net excess return (hedged & unhedged) and OOS max drawdown."""

    def __init__(self, annual_risk_premium_pp: float = 0.0670, max_dd: float = 0.10) -> None:
        self.annual_risk_premium_pp = annual_risk_premium_pp
        self.max_dd = max_dd

    def execute(
        self,
        artifact_return_brl_hedged: float,
        artifact_return_brl_unhedged: float,
        tesouro_selic_net_brl: float,
        max_drawdown_oos: float,
        horizon_days: int = 252,
    ) -> StageOutcome:
        required_excess = (1.0 + self.annual_risk_premium_pp) ** (horizon_days / 252.0) - 1.0
        delta_r_hedged = artifact_return_brl_hedged - tesouro_selic_net_brl
        delta_r_unhedged = artifact_return_brl_unhedged - tesouro_selic_net_brl

        if delta_r_hedged < required_excess or max_drawdown_oos > self.max_dd:
            return StageOutcome(
                next_state=CampaignState.REJECTED_ECON_HURDLE,
                failure_taxonomy="ECON_HURDLE_NOT_MET",
                evidence_payload={
                    "delta_r_hedged": delta_r_hedged,
                    "delta_r_unhedged": delta_r_unhedged,
                    "required_excess": required_excess,
                    "max_drawdown_oos": max_drawdown_oos,
                },
            )

        return StageOutcome(
            next_state=CampaignState.ECON_QUALIFICATION_PASSED,
            failure_taxonomy="NONE",
            evidence_payload={
                "delta_r_hedged": delta_r_hedged,
                "delta_r_unhedged": delta_r_unhedged,
                "required_excess": required_excess,
                "max_drawdown_oos": max_drawdown_oos,
            },
        )
