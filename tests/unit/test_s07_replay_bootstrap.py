"""Stage 07 signal-level bootstrap (Gate 8.3) and perturbation replay (Gate 8.4)
over small synthetic panels: the expensive replay paths, exercised cheaply."""

from __future__ import annotations

import math
from collections.abc import Callable
from uuid import uuid4

import numpy as np
import polars as pl
import pytest

from strategy_finder.domain.state_machine import CampaignContext, CampaignState
from strategy_finder.stages.s07_research_engine import (
    MicrostructureConfig,
    NotionalMarginBracket,
    Stage07UniversalResearchEngine,
)

_TS0 = 1_700_000_000_000_000


def _panel(
    n_bars: int = 60,
    *,
    symbols: tuple[str, ...] = ("BTCUSDT",),
    weights: Callable[[int, str], float] | None = None,
    vol: Callable[[int], float] | None = None,
    maker: bool = True,
    funding_col: str = "funding_rate",
    price: Callable[[int], float] | None = None,
    depth: float = 1_000_000.0,
) -> pl.DataFrame:
    px = price or (lambda t: 100.0 + (t % 7))
    rows: list[dict[str, object]] = []
    for symbol in symbols:
        for t in range(n_bars):
            ts = _TS0 + t * 300_000_000
            point = px(t)
            if weights is None:
                w = 1.0 if px(min(t + 1, n_bars - 1)) >= point else -1.0
            else:
                w = weights(t, symbol)
            row: dict[str, object] = {
                "timestamp_us": ts,
                "symbol": symbol,
                "decision_time_us": ts + 150_000,
                "available_at_us": ts + 50_000,
                "mark_price": point,
                "mark_high": point * 1.001,
                "mark_low": point * 0.999,
                "best_bid": point - 0.05,
                "best_ask": point + 0.05,
                "depth_10bps_usdt": depth,
                "realized_vol_bar": vol(t) if vol else 0.002,
                "is_funding_cut": False,
                "target_weight": w,
                funding_col: 0.0,
            }
            if maker:
                row["maker_fill_prob"] = 0.5
            rows.append(row)
    return pl.DataFrame(rows)


def _ctx() -> CampaignContext:
    return CampaignContext(
        campaign_id=uuid4(),
        hypothesis_id=uuid4(),
        current_state=CampaignState.COMPILED_DAG,
        last_evidence_hash="0" * 64,
        initial_capital_brl=50_000.0,
        allocated_compute_budget_sec=3600.0,
        consumed_compute_sec=0.0,
    )


def _engine(**config_overrides: object) -> Stage07UniversalResearchEngine:
    cfg = MicrostructureConfig(usd_brl_initial_rate=5.5, **config_overrides)  # type: ignore[arg-type]
    return Stage07UniversalResearchEngine(cfg)


def test_perturbed_replay_missing_columns_raise() -> None:
    panel = _panel(10).drop("mark_price")
    with pytest.raises(ValueError, match="missing required columns"):
        _engine().perturbed_winner_sharpe(_ctx(), 0, 252.0, panel_lf=panel.lazy())


def test_perturbed_replay_single_bar_panel_raises() -> None:
    with pytest.raises(ValueError, match="at least 2 timestamps"):
        _engine().perturbed_winner_sharpe(_ctx(), 0, 252.0, panel_lf=_panel(1).lazy())


def test_perturbed_replay_without_maker_column_or_funding_alias() -> None:
    # No maker_fill_prob column (zero matrix path) and funding carried under
    # last_funding_rate only (alias branch in _prepare_panel).
    panel = _panel(30, maker=False, funding_col="last_funding_rate")
    result = _engine().perturbed_winner_sharpe(_ctx(), 0, 252.0, panel_lf=panel.lazy())
    assert isinstance(result, float)
    assert math.isfinite(result)


def test_simulate_single_variant_phase_c_equity_breach_liquidates() -> None:
    # Bar 1 closes the long into a volatility-spike slippage print that drives
    # the wallet negative with a flat position; bar 2 then trips the Phase C
    # equity<=0 liquidation branch.
    panel = _panel(
        3,
        weights=lambda t, _s: 1.0 if t == 0 else 0.0,
        vol=lambda t: 10.0 if t >= 1 else 0.002,
        price=lambda t: 100.0,
        depth=1000.0,
    )
    result = _engine()._simulate_single_variant(_ctx(), 0, panel.lazy(), write_returns=False)
    assert result.liquidation_occurred is True


def test_simulate_single_variant_intrabar_worst_mark_liquidates() -> None:
    panel = _panel(3, weights=lambda t, _s: 10.0 if t == 0 else 0.0, price=lambda t: 100.0)
    ts1 = _TS0 + 300_000_000
    panel = panel.with_columns(
        pl.when(pl.col("timestamp_us") == ts1)
        .then(pl.lit(90.0))
        .otherwise(pl.col("mark_low"))
        .alias("mark_low")
    )
    result = _engine()._simulate_single_variant(_ctx(), 0, panel.lazy(), write_returns=False)
    assert result.liquidation_occurred is True
    assert result.step_returns is not None
    assert result.step_returns[1] == -1.0


def test_perturbed_replay_margin_cap_scales_oversized_weights() -> None:
    cfg = MicrostructureConfig(usd_brl_initial_rate=5.5)
    tier = NotionalMarginBracket(float("inf"), 0.005, 0.0, 1.0)
    engine = Stage07UniversalResearchEngine(
        cfg, brackets_by_symbol={"BTCUSDT": [tier], "ETHUSDT": [tier]}
    )
    panel = _panel(12, symbols=("BTCUSDT", "ETHUSDT"), weights=lambda _t, _s: 1.0)
    result = engine.perturbed_winner_sharpe(_ctx(), 0, 252.0, panel_lf=panel.lazy())
    assert math.isfinite(result)


def test_perturbed_replay_slippage_abort_refuses_all_fills() -> None:
    engine = _engine(max_slippage_bps=0.0)
    result = engine.perturbed_winner_sharpe(_ctx(), 0, 252.0, panel_lf=_panel(30).lazy())
    assert result == 0.0


def test_perturbed_replay_maker_only_refuses_without_maker_prob() -> None:
    engine = _engine(fallback_action="MAKER_ONLY")
    panel = _panel(30, maker=False)
    result = engine.perturbed_winner_sharpe(_ctx(), 0, 252.0, panel_lf=panel.lazy())
    assert result == 0.0


def test_compute_tiered_mm_clamps_to_last_real_tier() -> None:
    engine = Stage07UniversalResearchEngine
    assert (
        engine._compute_tiered_mm(
            np.empty(0), np.empty((0, 1)), np.empty((0, 1)), np.empty((0, 1))
        )
        == 0.0
    )
    caps = np.array([[100.0, 200.0]])
    mmr = np.array([[0.01, 0.02]])
    ma = np.zeros((1, 2))
    # Default tier_counts path.
    assert engine._compute_tiered_mm(np.array([150.0]), caps, mmr, ma) == pytest.approx(3.0)
    # Notional above every cap clamps to the last real tier, not tier 0.
    mm = engine._compute_tiered_mm(
        np.array([1.0e9]), caps, mmr, ma, tier_counts=np.array([2])
    )
    assert mm == pytest.approx(2.0e7)


def test_signal_bootstrap_requires_loader() -> None:
    with pytest.raises(RuntimeError, match="Signal bootstrap requires a PiT panel loader"):
        _engine().signal_bootstrap_pvalue(_ctx(), 0, 252.0)


def test_perturbed_replay_requires_loader() -> None:
    with pytest.raises(RuntimeError, match="Perturbation replay requires a PiT panel loader"):
        _engine().perturbed_winner_sharpe(_ctx(), 0, 252.0)


def test_signal_bootstrap_tiny_panel_returns_one() -> None:
    pvalue = _engine().signal_bootstrap_pvalue(
        _ctx(), 0, 252.0, iterations=3, panel_lf=_panel(2).lazy()
    )
    assert pvalue == 1.0


def test_perturbed_replay_tiny_panel_returns_zero() -> None:
    result = _engine().perturbed_winner_sharpe(_ctx(), 0, 252.0, panel_lf=_panel(2).lazy())
    assert result == 0.0


def test_perturbed_replay_zero_signal_returns_zero() -> None:
    panel = _panel(30, weights=lambda _t, _s: 0.0)
    result = _engine().perturbed_winner_sharpe(_ctx(), 0, 252.0, panel_lf=panel.lazy())
    assert result == 0.0


def test_signal_bootstrap_zero_signal_returns_one() -> None:
    panel = _panel(30, weights=lambda _t, _s: 0.0)
    pvalue = _engine().signal_bootstrap_pvalue(
        _ctx(), 0, 252.0, iterations=3, panel_lf=panel.lazy()
    )
    assert pvalue == 1.0


def test_signal_bootstrap_profitable_panel_returns_valid_pvalue() -> None:
    pvalue = _engine().signal_bootstrap_pvalue(
        _ctx(), 0, 252.0, iterations=5, panel_lf=_panel(60).lazy()
    )
    assert 1.0 / 6.0 <= pvalue <= 1.0


def test_evaluate_variants_all_liquidated_rejects_insolvency() -> None:
    engine = _engine()
    prices = np.array([[100.0], [80.0], [80.0]])
    outcome = engine.evaluate_variants(
        1000.0,
        prices,
        [np.full((3, 1), 10.0)],
        np.zeros((3, 1)),
        np.zeros(3, dtype=bool),
    )
    assert outcome.next_state == CampaignState.REJECTED_INSOLVENCY
    assert outcome.failure_taxonomy == "MARGIN_LIQUIDATION"
    assert outcome.evidence_payload["variants"][0]["liquidation_occurred"] is True


def test_array_ledger_liquidation_and_funding_cost() -> None:
    engine = _engine()
    crash = np.array([[100.0], [80.0], [80.0]])
    _returns, liquidated = engine.simulate_single_variant(
        1000.0, crash, np.full((3, 1), 10.0), np.zeros((3, 1)), np.zeros(3, dtype=bool)
    )
    assert liquidated is True

    flat = np.full((5, 1), 100.0)
    returns, liquidated = engine.simulate_single_variant(
        1000.0,
        flat,
        np.ones((5, 1)),
        np.full((5, 1), 0.01),
        np.array([False, True, True, True, True]),
    )
    assert liquidated is False
    assert float(np.sum(returns)) < 0.0


def test_perturbed_replay_missing_funding_columns_raise() -> None:
    panel = _panel(10).drop("funding_rate")
    with pytest.raises(ValueError, match="missing required columns"):
        _engine().perturbed_winner_sharpe(_ctx(), 0, 252.0, panel_lf=panel.lazy())
    # last_funding_rate alone satisfies the alias branch instead.
    panel_alias = _panel(10, funding_col="last_funding_rate")
    result = _engine().perturbed_winner_sharpe(_ctx(), 0, 252.0, panel_lf=panel_alias.lazy())
    assert isinstance(result, float)


def test_signal_bootstrap_uses_loader_panel_when_not_supplied() -> None:
    class _Loader:
        def load_aligned_panel(self, campaign_id: str, variant_index: int) -> pl.LazyFrame:
            return _panel(2).lazy()

    engine = Stage07UniversalResearchEngine(
        MicrostructureConfig(usd_brl_initial_rate=5.5), data_loader=_Loader()  # type: ignore[arg-type]
    )
    assert engine.signal_bootstrap_pvalue(_ctx(), 0, 252.0, iterations=1) == 1.0
