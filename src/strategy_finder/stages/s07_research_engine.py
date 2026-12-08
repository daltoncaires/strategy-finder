"""Stage 07: Universal Research Engine (Event-driven Cross-Margin Ledger)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from strategy_finder.domain.state_machine import CampaignState, StageOutcome


@dataclass(frozen=True)
class MicrostructureConfig:
    """Execution and margin configuration (no hardcoded FX rate)."""

    usd_brl_initial_rate: float
    maker_fee_bps: float = 2.0
    taker_fee_bps: float = 5.0
    maker_fill_prob: float = 0.0
    impact_eta: float = 0.12
    insurance_clearance_fee: float = 0.015
    max_initial_margin_util: float = 0.85


class Stage07UniversalResearchEngine:
    """Simulates Cross-Margin USDT accounting with intrabar solvency & 8h funding."""

    def __init__(self, config: MicrostructureConfig) -> None:
        if config.usd_brl_initial_rate <= 0.0:
            raise ValueError("usd_brl_initial_rate must be > 0 (must come from PiT FX data)")
        self.config = config

    def simulate_single_variant(
        self,
        initial_equity_usdt: float,
        mid_prices: NDArray[np.float64],
        target_weights: NDArray[np.float64],
        funding_rates: NDArray[np.float64],
        is_funding_cut: NDArray[np.bool_],
        mmr: float = 0.005,
    ) -> tuple[NDArray[np.float64], bool]:
        """Run bar-by-bar cross-margin simulation. Returns (net_returns, liquidated)."""
        t_len, n_assets = mid_prices.shape
        wallet = initial_equity_usdt
        qty = np.zeros(n_assets, dtype=np.float64)
        equity_curve = np.zeros(t_len, dtype=np.float64)
        liquidated = False

        fee_rate = (
            self.config.maker_fill_prob * self.config.maker_fee_bps
            + (1.0 - self.config.maker_fill_prob) * self.config.taker_fee_bps
        ) / 10000.0

        for t in range(t_len):
            px = mid_prices[t]
            notional = np.abs(qty * px)
            mm = float(np.sum(notional * mmr))
            equity = wallet
            if equity <= mm and np.sum(notional) > 0:
                liquidated = True
                equity_curve[t:] = 0.0
                break

            if is_funding_cut[t]:
                wallet -= float(np.sum(qty * px * funding_rates[t]))

            desired_notional = target_weights[t] * wallet * self.config.max_initial_margin_util
            desired_qty = np.where(px > 0.0, desired_notional / px, 0.0)
            delta_qty = desired_qty - qty
            trade_notional = np.abs(delta_qty * px)
            valid_trade = trade_notional >= 5.0
            delta_qty = np.where(valid_trade, delta_qty, 0.0)

            fees = float(np.sum(np.abs(delta_qty * px) * fee_rate))
            wallet -= fees
            qty += delta_qty
            if t + 1 < t_len:
                pnl = float(np.sum(qty * (mid_prices[t + 1] - px)))
                wallet += pnl
            equity_curve[t] = max(0.0, wallet)

        returns = np.zeros(t_len, dtype=np.float64)
        for t in range(1, t_len):
            if equity_curve[t - 1] > 0.0:
                returns[t] = (equity_curve[t] / equity_curve[t - 1]) - 1.0
        return returns, liquidated

    def evaluate_variants(
        self,
        initial_equity_usdt: float,
        mid_prices: NDArray[np.float64],
        variant_weights: list[NDArray[np.float64]],
        funding_rates: NDArray[np.float64],
        is_funding_cut: NDArray[np.bool_],
    ) -> StageOutcome:
        """Simulate all variants; reject if all liquidate."""
        sharpes: list[float] = []
        any_survived = False
        for w in variant_weights:
            ret, liq = self.simulate_single_variant(
                initial_equity_usdt, mid_prices, w, funding_rates, is_funding_cut
            )
            if not liq:
                any_survived = True
            std = float(np.std(ret, ddof=1)) if len(ret) > 1 else 0.0
            sr = float(np.mean(ret) / std * math.sqrt(252.0)) if std > 1e-12 else 0.0
            sharpes.append(sr)

        if not any_survived:
            return StageOutcome(
                next_state=CampaignState.REJECTED_INSOLVENCY,
                failure_taxonomy="INSOLVENCY_LIQUIDATION",
                evidence_payload={"variant_count": len(variant_weights)},
            )
        return StageOutcome(
            next_state=CampaignState.SIMULATION_COMPLETED,
            failure_taxonomy="NONE",
            evidence_payload={"best_sharpe_is": max(sharpes) if sharpes else 0.0},
        )
