"""Stage 07: Hybrid research engine (Polars vectorized + event-driven ledger)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import polars as pl
from numpy.typing import NDArray

from strategy_finder.domain.state_machine import (
    CampaignContext,
    CampaignState,
    StageOutcome,
)
from strategy_finder.domain.taxonomy import FailureTaxonomy


@dataclass(frozen=True)
class NotionalMarginBracket:
    """One tier of the Binance USD-M maintenance-margin ladder."""

    notional_cap_usdt: float
    maint_margin_rate: float
    maint_amount_usdt: float
    max_leverage: float


@dataclass(frozen=True)
class MicrostructureConfig:
    """Execution and margin configuration (FX rate must come from PiT data)."""

    usd_brl_initial_rate: float
    maker_fee: float = 0.0002
    taker_fee: float = 0.0005
    impact_eta: float = 0.12
    max_margin_utilization: float = 0.85
    insurance_clearance_fee: float = 0.015
    min_order_notional_usdt: float = 5.0
    #: Execution-policy constraints from the manifest (None = unenforced).
    #: Production CLI always populates these from StrategyManifest v1 §5.
    max_slippage_bps: float | None = None
    max_book_participation: float | None = None
    min_notional_buffer_mult: float = 1.0
    fallback_action: str | None = None
    reduce_only_on_exit: bool = False


@dataclass(frozen=True)
class SimulationArtifactResult:
    """Per-variant accounting result."""

    variant_index: int
    total_trades: int
    gross_pnl_usdt: float
    total_fees_usdt: float
    net_funding_usdt: float
    net_pnl_usdt: float
    liquidation_occurred: bool
    max_margin_utilization: float
    sharpe_raw_is: float
    returns_parquet_uri: str
    #: In-memory per-bar net returns (set only for non-persisted perturbation runs).
    step_returns: NDArray[np.float64] | None = field(default=None, repr=False, compare=False)


class PiTMarketDataLoader(Protocol):
    """Port for the compiled PiT panel (already Point-in-Time filtered)."""

    def load_aligned_panel(self, campaign_id: str, variant_index: int) -> pl.LazyFrame: ...


_DEFAULT_BRACKET = NotionalMarginBracket(
    notional_cap_usdt=float("inf"),
    maint_margin_rate=0.005,
    maint_amount_usdt=0.0,
    max_leverage=100.0,
)


class Stage07UniversalResearchEngine:
    """Cross-margin USDT ledger with intrabar solvency, 8h funding and costs."""

    def __init__(
        self,
        config: MicrostructureConfig | None = None,
        *,
        data_loader: PiTMarketDataLoader | None = None,
        brackets_by_symbol: dict[str, list[NotionalMarginBracket]] | None = None,
        output_dir: Path | None = None,
        variant_indices: list[int] | None = None,
        micro_cfg: MicrostructureConfig | None = None,
    ) -> None:
        cfg = micro_cfg or config
        if cfg is None:
            raise ValueError("MicrostructureConfig is required")
        if cfg.usd_brl_initial_rate <= 0.0:
            raise ValueError("usd_brl_initial_rate must be > 0 (must come from PiT FX data)")
        self.config = cfg
        self._loader = data_loader
        self._brackets = brackets_by_symbol or {}
        self._output_dir = output_dir or Path(".")
        self._variants = variant_indices or [0]
        #: Column position of the winning variant inside the returns matrix,
        #: recorded so Stage 08 consumes the same winner chosen here.
        self.last_best_variant_position: int | None = None

    @property
    def stage_name(self) -> str:
        return "stage_07_universal_research_engine"

    async def execute(self, ctx: CampaignContext) -> StageOutcome:
        if self._loader is None:
            raise RuntimeError("Stage 07 requires a PiT market data loader.")

        results: list[SimulationArtifactResult] = []
        for v_idx in self._variants:
            lf = self._loader.load_aligned_panel(str(ctx.campaign_id), v_idx)
            results.append(self._simulate_single_variant(ctx, v_idx, lf))

        if all(r.liquidation_occurred for r in results):
            self.last_best_variant_position = None
            return StageOutcome(
                next_state=CampaignState.REJECTED_INSOLVENCY,
                failure_taxonomy=FailureTaxonomy.MARGIN_LIQUIDATION,
                evidence_payload={
                    "variants_simulated": len(results),
                    "liquidated_variants": len(results),
                    "variants": [self._variant_payload(r) for r in results],
                },
            )

        survivors = [r for r in results if not r.liquidation_occurred]
        best = max(survivors, key=lambda r: r.sharpe_raw_is)
        self.last_best_variant_position = self._variants.index(best.variant_index)
        self._persist_winner(ctx, best)
        return StageOutcome(
            next_state=CampaignState.SIMULATION_COMPLETED,
            failure_taxonomy=FailureTaxonomy.NONE,
            evidence_payload={
                "variants_simulated": len(results),
                "any_variant_liquidated": any(r.liquidation_occurred for r in results),
                "variants": [self._variant_payload(r) for r in results],
                "best_variant_index": best.variant_index,
                "best_total_trades": best.total_trades,
                "best_gross_pnl_usdt": round(best.gross_pnl_usdt, 6),
                "best_sharpe_raw_is": round(best.sharpe_raw_is, 6),
                "best_net_pnl_usdt": round(best.net_pnl_usdt, 6),
                "best_net_funding_usdt": round(best.net_funding_usdt, 6),
                "best_total_fees_usdt": round(best.total_fees_usdt, 6),
                "max_margin_utilization": round(best.max_margin_utilization, 6),
                "returns_parquet_uri": best.returns_parquet_uri,
            },
        )

    def _persist_winner(self, ctx: CampaignContext, best: SimulationArtifactResult) -> None:
        """Write the winning variant so Stage 08 can reuse it across processes."""
        payload = {
            "campaign_id": str(ctx.campaign_id),
            "best_variant_index": best.variant_index,
            "best_variant_position": self._variants.index(best.variant_index),
            "sharpe_raw_is": best.sharpe_raw_is,
        }
        target = self._output_dir / f"{ctx.campaign_id}_winner.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        tmp.replace(target)

    @staticmethod
    def _variant_payload(result: SimulationArtifactResult) -> dict[str, float | int | bool | str]:
        """Serialize one variant for the ``simulation_runs`` audit table."""
        return {
            "variant_index": result.variant_index,
            "total_trades": result.total_trades,
            "gross_pnl_usdt": round(result.gross_pnl_usdt, 6),
            "total_fees_usdt": round(result.total_fees_usdt, 6),
            "net_funding_usdt": round(result.net_funding_usdt, 6),
            "net_pnl_usdt": round(result.net_pnl_usdt, 6),
            "liquidation_occurred": result.liquidation_occurred,
            "max_margin_utilization": round(result.max_margin_utilization, 6),
            "sharpe_raw_is": round(result.sharpe_raw_is, 6),
            "returns_parquet_uri": result.returns_parquet_uri,
        }

    # ------------------------------------------------------------------
    # Vectorized preparation
    # ------------------------------------------------------------------
    def _prepare_panel(self, lf: pl.LazyFrame) -> pl.DataFrame:
        required = {
            "timestamp_us",
            "symbol",
            "mark_price",
            "target_weight",
            "available_at_us",
            "decision_time_us",
            "best_bid",
            "best_ask",
            "depth_10bps_usdt",
            "realized_vol_bar",
            "mark_high",
            "mark_low",
            "is_funding_cut",
        }
        cols = set(lf.collect_schema().names())
        missing = required - cols
        if "funding_rate" not in cols and "last_funding_rate" not in cols:
            missing.add("funding_rate|last_funding_rate")
        if missing:
            raise ValueError(f"Aligned panel missing required columns: {sorted(missing)}")
        # Point-in-Time invariant (AGENTS §2): never simulate on data that was
        # not yet available at decision time.  Rows violating it are dropped
        # fail-closed (the DuckDB ASOF panel already guarantees this; the
        # stage-level filter protects every other loader, incl. calibration).
        lf = lf.filter(pl.col("available_at_us") <= pl.col("decision_time_us"))

        if "best_bid" in cols and "best_ask" in cols:
            lf = lf.with_columns(
                ((pl.col("best_bid") + pl.col("best_ask")) * 0.5).alias("mid_price"),
                ((pl.col("best_ask") - pl.col("best_bid")) * 0.5).alias("half_spread"),
            )
        else:  # pragma: no cover - required-column check above already raised
            raise ValueError("Aligned panel missing best_bid/best_ask")

        maker_prob = pl.col("maker_fill_prob") if "maker_fill_prob" in cols else pl.lit(0.0)
        depth = pl.col("depth_10bps_usdt").clip(lower_bound=1000.0)
        vol = pl.col("realized_vol_bar")

        exprs: list[pl.Expr] = [
            ((1.0 - maker_prob) * pl.col("half_spread")).alias("spread_cost_px"),
            (self.config.impact_eta * vol * pl.col("mid_price") / depth.sqrt()).alias(
                "impact_slope"
            ),
        ]
        if "funding_rate" not in cols:
            exprs.append(pl.col("last_funding_rate").alias("funding_rate"))

        prepared = lf.with_columns(exprs).sort(["symbol", "timestamp_us"]).collect()
        # Panel gaps (delisted symbol, missing bar) must never become a zero
        # mark: forward-fill executable prices per symbol, then re-sort for
        # the matrix pivots.
        return prepared.with_columns(
            pl.col("mid_price").forward_fill().over("symbol"),
            pl.col("mark_price").forward_fill().over("symbol"),
            pl.col("mark_high").forward_fill().over("symbol"),
            pl.col("mark_low").forward_fill().over("symbol"),
        ).sort(["timestamp_us", "symbol"])

    def _to_matrix(
        self, df: pl.DataFrame, col: str, symbols: list[str], timestamps: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        if col not in df.columns:
            return np.zeros((len(timestamps), len(symbols)), dtype=np.float64)
        pivot = (
            df.select(["timestamp_us", "symbol", col])
            .pivot(on="symbol", index="timestamp_us", values=col, aggregate_function="first")
            .sort("timestamp_us")
        )
        for sym in symbols:
            if sym not in pivot.columns:
                pivot = pivot.with_columns(pl.lit(None).alias(sym))
        return pivot.select(symbols).fill_null(0.0).to_numpy().astype(np.float64, copy=False)

    # ------------------------------------------------------------------
    # Event-driven ledger
    # ------------------------------------------------------------------
    def _simulate_single_variant(
        self,
        ctx: CampaignContext,
        variant_index: int,
        lf: pl.LazyFrame,
        *,
        cost_multiplier: float = 1.0,
        write_returns: bool = True,
    ) -> SimulationArtifactResult:
        df = self._prepare_panel(lf)
        symbols = df["symbol"].unique(maintain_order=True).to_list()
        timestamps = df["timestamp_us"].unique(maintain_order=True).to_numpy()
        n_steps, n_assets = len(timestamps), len(symbols)
        if n_steps < 2 or n_assets == 0:
            raise ValueError("Aligned panel needs at least 2 timestamps and 1 asset")

        mid_px = self._to_matrix(df, "mid_price", symbols, timestamps)
        mark_px = self._to_matrix(df, "mark_price", symbols, timestamps)
        mark_high = self._to_matrix(df, "mark_high", symbols, timestamps)
        mark_low = self._to_matrix(df, "mark_low", symbols, timestamps)
        spread_cost = self._to_matrix(df, "spread_cost_px", symbols, timestamps)
        impact_slope = self._to_matrix(df, "impact_slope", symbols, timestamps)
        funding_rate = self._to_matrix(df, "funding_rate", symbols, timestamps)
        target_weights = self._to_matrix(df, "target_weight", symbols, timestamps)
        maker_prob = self._to_matrix(df, "maker_fill_prob", symbols, timestamps)
        depth_10bps = self._to_matrix(df, "depth_10bps_usdt", symbols, timestamps)
        is_funding = self._to_matrix(df, "is_funding_cut", symbols, timestamps).astype(bool)

        caps, mmr, ma, max_lev, tier_counts = self._compile_bracket_arrays(symbols)

        initial_usdt = ctx.initial_capital_brl / self.config.usd_brl_initial_rate
        wallet = initial_usdt
        positions = np.zeros(n_assets, dtype=np.float64)
        avg_entry = np.zeros(n_assets, dtype=np.float64)

        equity_curve = np.zeros(n_steps, dtype=np.float64)
        step_returns = np.zeros(n_steps, dtype=np.float64)
        total_fees = 0.0
        net_funding = 0.0
        gross_realized = 0.0
        total_trades = 0
        max_util = 0.0
        liquidated = False

        for t in range(n_steps):
            # Phase A: intrabar solvency on the worst mark price
            if np.any(positions != 0.0):
                worst_mark = np.where(positions > 0.0, mark_low[t], mark_high[t])
                worst_equity = wallet + float(np.sum(positions * (worst_mark - avg_entry)))
                worst_notional = np.abs(positions) * worst_mark
                mm = self._compute_tiered_mm(worst_notional, caps, mmr, ma, tier_counts)
                if worst_equity <= mm:
                    liq_fee = float(np.sum(worst_notional)) * self.config.insurance_clearance_fee
                    wallet = max(0.0, worst_equity - liq_fee)
                    positions.fill(0.0)
                    avg_entry.fill(0.0)
                    liquidated = True
                    equity_curve[t:] = wallet
                    if t > 0 and equity_curve[t - 1] > 0.0:
                        step_returns[t] = (wallet / equity_curve[t - 1]) - 1.0
                    break

            # Phase B: 8h funding settlement on positions held at t^-
            if np.any(is_funding[t]) and np.any(positions != 0.0):
                active = is_funding[t] & (positions != 0.0)
                funding_cf = -positions[active] * mark_px[t, active] * funding_rate[t, active]
                step_funding = float(np.sum(funding_cf))
                wallet += step_funding
                net_funding += step_funding

            # Phase C: equity, initial-margin gate and rebalancing with costs
            unrealized = float(np.sum(positions * (mark_px[t] - avg_entry)))
            equity = wallet + unrealized
            if equity <= 0.0:
                liquidated = True
                equity_curve[t:] = 0.0
                if t > 0 and equity_curve[t - 1] > 0.0:
                    step_returns[t] = -1.0
                break

            desired_notional = target_weights[t] * equity
            cap_per_asset = equity * max_lev * self.config.max_margin_utilization
            desired_notional = np.clip(desired_notional, -cap_per_asset, cap_per_asset)

            req_init_margin = float(np.sum(np.abs(desired_notional) / max_lev))
            margin_cap = equity * self.config.max_margin_utilization
            if req_init_margin > margin_cap > 0.0:
                desired_notional *= margin_cap / req_init_margin

            desired_qty = np.where(mark_px[t] > 0.0, desired_notional / mark_px[t], 0.0)
            delta_q = desired_qty - positions

            for i in range(n_assets):
                dq = delta_q[i]
                # Reductions that shrink an open position always trade, even
                # below min-notional (otherwise residuals can never close).
                is_reduction = abs(positions[i] + dq) < abs(positions[i]) - 1e-12
                # Book-participation cap: never take more than the configured
                # fraction of displayed 10bps depth in a single fill.
                if self.config.max_book_participation is not None and mid_px[t, i] > 0.0:
                    cap_notional = self.config.max_book_participation * depth_10bps[t, i]
                    if abs(dq) * mid_px[t, i] > cap_notional:
                        dq = float(np.sign(dq) * cap_notional / mid_px[t, i])
                # reduce_only_on_exit: on flat-target (exit) bars, only
                # trades that shrink the open position are allowed.
                if (
                    self.config.reduce_only_on_exit
                    and target_weights[t, i] == 0.0
                    and positions[i] != 0.0
                    and abs(positions[i] + dq) > abs(positions[i])
                ):
                    continue
                # MAKER_ONLY fallback: refuse fills with no maker probability.
                if self.config.fallback_action == "MAKER_ONLY" and maker_prob[t, i] <= 0.0:
                    continue
                eff_min_notional = (
                    self.config.min_order_notional_usdt * self.config.min_notional_buffer_mult
                )
                if not is_reduction and abs(dq) * mid_px[t, i] < eff_min_notional:
                    continue
                side = 1.0 if dq > 0.0 else -1.0
                trade_notional = abs(dq) * mid_px[t, i]
                slippage = cost_multiplier * (
                    spread_cost[t, i] + impact_slope[t, i] * np.sqrt(trade_notional)
                )
                # Slippage abort (fallback IOC_LIMIT): refuse fills that would
                # cross more than the manifest's max_slippage_bps.
                if (
                    self.config.max_slippage_bps is not None
                    and mid_px[t, i] > 0.0
                    and (slippage / mid_px[t, i]) * 10_000.0 > self.config.max_slippage_bps
                ):
                    continue
                exec_px = mid_px[t, i] + side * slippage

                eff_fee = cost_multiplier * (
                    maker_prob[t, i] * self.config.maker_fee
                    + (1.0 - maker_prob[t, i]) * self.config.taker_fee
                )
                fee = abs(dq) * exec_px * eff_fee
                wallet -= fee
                total_fees += fee
                total_trades += 1

                q_prev = positions[i]
                if q_prev == 0.0 or np.sign(q_prev) == np.sign(dq):
                    new_q = q_prev + dq
                    avg_entry[i] = (abs(q_prev) * avg_entry[i] + abs(dq) * exec_px) / abs(new_q)
                    positions[i] = new_q
                else:
                    closed_qty = min(abs(q_prev), abs(dq))
                    realized = closed_qty * (exec_px - avg_entry[i]) * np.sign(q_prev)
                    wallet += realized
                    gross_realized += realized
                    new_q = q_prev + dq
                    if abs(new_q) < 1e-12:
                        positions[i] = 0.0
                        avg_entry[i] = 0.0
                    elif np.sign(new_q) != np.sign(q_prev):
                        positions[i] = new_q
                        avg_entry[i] = exec_px
                    else:
                        positions[i] = new_q

            post_equity = wallet + float(np.sum(positions * (mark_px[t] - avg_entry)))
            equity_curve[t] = post_equity
            if t > 0 and equity_curve[t - 1] > 0.0:
                step_returns[t] = (post_equity / equity_curve[t - 1]) - 1.0

            cur_notional = np.abs(positions) * mark_px[t]
            cur_mm = self._compute_tiered_mm(cur_notional, caps, mmr, ma, tier_counts)
            if post_equity > 0.0:
                max_util = max(max_util, cur_mm / post_equity)

        out_path = self._output_dir / f"{ctx.campaign_id}_v{variant_index:03d}_returns.parquet"
        if write_returns:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            pl.DataFrame(
                {
                    "timestamp_us": timestamps,
                    "equity_usdt": equity_curve,
                    "net_return": step_returns,
                    "liquidated": np.full(n_steps, liquidated, dtype=bool),
                }
            ).write_parquet(out_path, compression="zstd", compression_level=3)

        tail = step_returns[1:]
        std = float(np.std(tail, ddof=1)) if len(tail) > 1 else 0.0
        sharpe = float(np.mean(tail) / std) if std > 1e-12 else 0.0
        net_pnl = float(equity_curve[-1] - initial_usdt)

        return SimulationArtifactResult(
            variant_index=variant_index,
            total_trades=total_trades,
            gross_pnl_usdt=gross_realized,
            total_fees_usdt=total_fees,
            net_funding_usdt=net_funding,
            net_pnl_usdt=net_pnl,
            liquidation_occurred=liquidated,
            max_margin_utilization=max_util,
            sharpe_raw_is=sharpe,
            returns_parquet_uri=str(out_path),
            step_returns=None if write_returns else step_returns,
        )

    def _compile_bracket_arrays(
        self, symbols: list[str]
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.int64],
    ]:
        max_tiers = max(
            (len(self._brackets.get(s, [_DEFAULT_BRACKET])) for s in symbols), default=1
        )
        n = len(symbols)
        caps = np.full((n, max_tiers), np.inf, dtype=np.float64)
        mmr = np.zeros((n, max_tiers), dtype=np.float64)
        ma = np.zeros((n, max_tiers), dtype=np.float64)
        max_lev = np.ones(n, dtype=np.float64)
        tier_counts = np.ones(n, dtype=np.int64)

        for idx, sym in enumerate(symbols):
            tiers = sorted(
                self._brackets.get(sym, [_DEFAULT_BRACKET]), key=lambda b: b.notional_cap_usdt
            )
            max_lev[idx] = tiers[0].max_leverage
            tier_counts[idx] = len(tiers)
            for k, b in enumerate(tiers):
                caps[idx, k] = b.notional_cap_usdt
                mmr[idx, k] = b.maint_margin_rate
                ma[idx, k] = b.maint_amount_usdt
        return caps, mmr, ma, max_lev, tier_counts

    @staticmethod
    def _compute_tiered_mm(
        notionals: NDArray[np.float64],
        caps: NDArray[np.float64],
        mmr: NDArray[np.float64],
        ma: NDArray[np.float64],
        tier_counts: NDArray[np.int64] | None = None,
    ) -> float:
        if len(notionals) == 0:
            return 0.0
        asset_idx = np.arange(len(notionals))
        if tier_counts is None:
            tier_counts = np.full(len(notionals), caps.shape[1], dtype=np.int64)
        in_range = (notionals[:, None] <= caps) & (
            np.arange(caps.shape[1])[None, :] < tier_counts[:, None]
        )
        has_tier = in_range.any(axis=1)
        tier_idx = np.argmax(in_range, axis=1)
        # Notional above every real cap (or padded tiers): clamp to the last
        # real tier instead of silently using tier 0 / a padded inf tier.
        tier_idx = np.where(has_tier, tier_idx, tier_counts - 1)
        mm = notionals * mmr[asset_idx, tier_idx] - ma[asset_idx, tier_idx]
        return float(np.sum(np.maximum(0.0, mm)))

    def signal_bootstrap_pvalue(
        self,
        ctx: CampaignContext,
        variant_index: int,
        ann_factor: float,
        *,
        iterations: int = 2000,
        seed: int = 42,
        panel_lf: pl.LazyFrame | None = None,
    ) -> float:
        """Gate 8.3 signal-level null (docs/04 §4): stationary-block resample
        of the *target-weight signal* (same time indices across symbols,
        geometric blocks with mean length estimated from signal
        autocorrelation), recomputing net returns by full Stage 07 replay
        (fees/funding/slippage included) for each permuted signal.

        Expensive by construction (one simulation per iteration); callers
        opt in explicitly.  Returns (1 + #{SR_null >= SR_obs}) / (B + 1).
        """
        if panel_lf is None:
            if self._loader is None:
                raise RuntimeError("Signal bootstrap requires a PiT panel loader.")
            panel_lf = self._loader.load_aligned_panel(str(ctx.campaign_id), variant_index)

        def _ann_sharpe(result: SimulationArtifactResult) -> float:
            series = result.step_returns
            if series is None or len(series) < 3:
                return 0.0
            tail = series[1:]
            std = float(np.std(tail, ddof=1))
            if std <= 1e-12 or not np.isfinite(std):
                return 0.0
            return float(np.mean(tail) / std * np.sqrt(ann_factor))

        base = self._simulate_single_variant(ctx, variant_index, panel_lf, write_returns=False)
        observed = _ann_sharpe(base)
        prepared = self._prepare_panel(panel_lf)
        timestamps_sorted = np.sort(prepared["timestamp_us"].unique().to_numpy())
        n = len(timestamps_sorted)
        if n < 20:
            return 1.0
        weights = self._to_matrix(
            prepared,
            "target_weight",
            list(prepared["symbol"].unique(maintain_order=True)),
            timestamps_sorted.astype(np.int64),
        )
        from strategy_finder.stages.s08_scientific_validation import estimate_block_length

        mean_len = float(estimate_block_length(weights.mean(axis=1)))
        p_new = 1.0 / mean_len
        rng = np.random.default_rng(seed)

        symbols_list = list(prepared["symbol"].unique(maintain_order=True))
        sym_to_idx = {s: i for i, s in enumerate(symbols_list)}
        row_ts = prepared["timestamp_us"].to_numpy()
        row_tidx = np.searchsorted(timestamps_sorted, row_ts)
        row_sidx = prepared["symbol"].replace_strict(sym_to_idx).to_numpy()
        base_panel = prepared.drop("target_weight")
        exceed = 0
        for _ in range(iterations):
            idx = np.empty(n, dtype=np.int64)
            pos = int(rng.integers(0, n))
            for i in range(n):
                idx[i] = pos
                pos = (pos + 1) % n if rng.random() >= p_new else int(rng.integers(0, n))
            permuted_flat = weights[idx][row_tidx, row_sidx]
            panel2 = base_panel.with_columns(
                pl.Series("target_weight", permuted_flat.astype(np.float64))
            ).sort(["symbol", "timestamp_us"])
            null_result = self._simulate_single_variant(
                ctx, variant_index, panel2.lazy(), write_returns=False
            )
            if _ann_sharpe(null_result) >= observed:
                exceed += 1
        return float((exceed + 1) / (iterations + 1))

    def perturbed_winner_sharpe(
        self,
        ctx: CampaignContext,
        variant_index: int,
        ann_factor: float,
        *,
        panel_lf: pl.LazyFrame | None = None,
    ) -> float:
        """Gate 8.4 evidence: min(annualised Sharpe of +1-bar-delayed signal,
        1.5x-cost replay) for one variant.  Perturbation runs never overwrite
        the base returns parquet (``write_returns=False``)."""
        if panel_lf is None:
            if self._loader is None:
                raise RuntimeError("Perturbation replay requires a PiT panel loader.")
            panel_lf = self._loader.load_aligned_panel(str(ctx.campaign_id), variant_index)
        delayed_lf = panel_lf.sort(["symbol", "timestamp_us"]).with_columns(
            pl.col("target_weight").shift(1).over("symbol").fill_null(0.0)
        )

        def _ann_sharpe(result: SimulationArtifactResult) -> float:
            series = result.step_returns
            if series is None or len(series) < 3:
                return 0.0
            tail = series[1:]
            std = float(np.std(tail, ddof=1))
            if std <= 1e-12 or not np.isfinite(std):
                return 0.0
            return float(np.mean(tail) / std * np.sqrt(ann_factor))

        delayed = self._simulate_single_variant(ctx, variant_index, delayed_lf, write_returns=False)
        stressed = self._simulate_single_variant(
            ctx, variant_index, panel_lf, cost_multiplier=1.5, write_returns=False
        )
        return min(_ann_sharpe(delayed), _ann_sharpe(stressed))

    # ------------------------------------------------------------------
    # Array convenience API (used by calibration and tests)
    # ------------------------------------------------------------------
    def evaluate_variants(
        self,
        initial_equity_usdt: float,
        mid_prices: NDArray[np.float64],
        variant_weights: list[NDArray[np.float64]],
        funding_rates: NDArray[np.float64],
        is_funding_cut: NDArray[np.bool_],
    ) -> StageOutcome:
        """Simulate pre-computed weight matrices and return the stage outcome."""
        sharpes: list[float] = []
        variants: list[dict[str, float | int | bool]] = []
        any_survived = False
        for index, weights in enumerate(variant_weights):
            returns, liquidated = self.simulate_single_variant(
                initial_equity_usdt, mid_prices, weights, funding_rates, is_funding_cut
            )
            if not liquidated:
                any_survived = True
            std = float(np.std(returns[1:], ddof=1)) if len(returns) > 2 else 0.0
            sharpe = float(np.mean(returns[1:]) / std) if std > 1e-12 else 0.0
            sharpes.append(sharpe)
            variants.append(
                {
                    "variant_index": index,
                    "sharpe_raw_is": sharpe,
                    "liquidation_occurred": liquidated,
                }
            )

        if not any_survived:
            return StageOutcome(
                next_state=CampaignState.REJECTED_INSOLVENCY,
                failure_taxonomy=FailureTaxonomy.MARGIN_LIQUIDATION,
                evidence_payload={"variant_count": len(variant_weights), "variants": variants},
            )
        return StageOutcome(
            next_state=CampaignState.SIMULATION_COMPLETED,
            failure_taxonomy=FailureTaxonomy.NONE,
            evidence_payload={
                "best_sharpe_is": max(sharpes) if sharpes else 0.0,
                "variants": variants,
            },
        )

    def simulate_single_variant(
        self,
        initial_equity_usdt: float,
        mid_prices: NDArray[np.float64],
        target_weights: NDArray[np.float64],
        funding_rates: NDArray[np.float64],
        is_funding_cut: NDArray[np.bool_],
    ) -> tuple[NDArray[np.float64], bool]:
        """Lightweight array ledger used by unit tests only.

        .. deprecated::
            Calibration and production must use the full panel ledger
            (``_simulate_single_variant``).  This helper exists for array-level
            smoke tests; it applies no slippage/bracket tiers and stamps
            equity at bar t before applying the t -> t+1 move (no look-ahead
            embedded in the returned artifact).
        """
        t_len, n_assets = mid_prices.shape
        wallet = float(initial_equity_usdt)
        positions = np.zeros(n_assets, dtype=np.float64)
        equity_curve = np.zeros(t_len, dtype=np.float64)
        liquidated = False
        fee_rate = self.config.taker_fee  # conservative taker-only

        for t in range(t_len):
            px = mid_prices[t]
            notional = np.abs(positions * px)
            if float(np.sum(notional)) > 0.0 and wallet <= float(np.sum(notional * 0.005)):
                liquidated = True
                equity_curve[t:] = 0.0
                break

            if t < len(is_funding_cut) and bool(is_funding_cut[t]):
                wallet -= float(np.sum(positions * px * funding_rates[t]))

            desired = target_weights[t] * wallet * self.config.max_margin_utilization
            desired_qty = np.where(px > 0.0, desired / px, 0.0)
            delta_q = desired_qty - positions
            valid = np.abs(delta_q * px) >= self.config.min_order_notional_usdt
            delta_q = np.where(valid, delta_q, 0.0)
            wallet -= float(np.sum(np.abs(delta_q * px) * fee_rate))
            positions = positions + delta_q
            # Stamp equity at t (post-trade, pre-move), then carry to t+1.
            equity_curve[t] = max(0.0, wallet)
            if t + 1 < t_len:
                wallet += float(np.sum(positions * (mid_prices[t + 1] - px)))

        returns = np.zeros(t_len, dtype=np.float64)
        for t in range(1, t_len):
            if equity_curve[t - 1] > 0.0:
                returns[t] = (equity_curve[t] / equity_curve[t - 1]) - 1.0
        return returns, liquidated
