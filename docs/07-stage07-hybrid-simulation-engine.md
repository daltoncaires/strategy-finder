A arquitetura híbrida do **Estágio 07 (`s07_research_engine.py`)** combina **Polars** (para alinhamento *Point-in-Time*, pré-cálculo vetorizado de preços efetivos de execução com impacto de livro e agrupamento cronológico multi-ativo) com um **núcleo contábil *event-driven* enxuto em NumPy** que percorre exclusivamente os *timestamps* de decisão/liquidação. Essa separação preserva a velocidade colunar na ingestão e garante precisão exata na dependência de caminho (*path-dependency*) da margem cruzada (*Cross-Margin*), *funding rate* de 8h e solvência intrabarra.

---

## 1. Arquitetura Híbrida (Polars Vectorized + Event-Driven Ledger)

1. **Camada Vetorizada (Polars):**
* Valida o invariante `available_at_us <= decision_time_us`.
* Calcula o *mid-price* $M_{i,t}$, o *half-spread* $s_{i,t}$ e o coeficiente de impacto não linear (*square-root law*) sobre a profundidade `depth_10bps_usdt`.
* Materializa tensores contíguos `(T, N_assets)` em memória para o laço de execução.


2. **Camada Event-Driven Contábil (NumPy / Ledger Cross-Margin):**
* **Fase A (Solvência Intrabarra):** Antes de processar novas ordens na barra $t$, avalia o pior caso do *Mark Price* intrabarra (`mark_low` para posições *long*, `mark_high` para *short*) contra a tabela escalonada de margem de manutenção ($\text{MMR}_i$ e $\text{MA}_i$). Se $E_t^{\text{worst}} \le \text{MM}_t$, encerra a simulação com `REJECTED_INSOLVENCY`.
* **Fase B (Liquidação de Funding):** Quando `is_funding_timestamp[t]` é verdadeiro (`00:00`, `08:00`, `16:00 UTC` ou ciclo específico do contrato), aplica $F_{i,t} = -q_{i,t^-} \cdot P_{i,t}^{\text{mark}} \cdot r_{i,t}^{\text{fund}}$ diretamente no `wallet_balance`.
* **Fase C (Rebalanceamento e Custos):** Aplica o *gate* de margem inicial livre ($\le 85\%$ do patrimônio líquido), executa ordens com slippage de microestrutura e deduz taxas *maker/taker*.



---

## 2. Implementação Completa (`src/strategy_finder/stages/s07_research_engine.py`)

```python
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import polars as pl

from strategy_finder.domain.state_machine import (
    CampaignContext,
    CampaignState,
    StageOutcome,
)


@dataclass(frozen=True)
class NotionalMarginBracket:
    """Faixa escalonada de margem de manutenção da Binance USD-M Futures."""

    notional_cap_usdt: float
    maint_margin_rate: float   # MMR_i
    maint_amount_usdt: float   # MA_i (dedução acumulada da faixa)
    max_leverage: float        # L_max


@dataclass(frozen=True)
class MicrostructureConfig:
    maker_fee: float = 0.0002          # 2.0 bps (VIP 0)
    taker_fee: float = 0.0005          # 5.0 bps (VIP 0)
    impact_eta: float = 0.12           # Coeficiente empírico da lei da raiz quadrada
    max_margin_utilization: float = 0.85
    insurance_clearance_fee: float = 0.015
    usd_brl_initial_rate: float = 5.65


@dataclass(frozen=True)
class SimulationArtifactResult:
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


class PiTMarketDataLoader(Protocol):
    """Porta de leitura para o Data Lakehouse Parquet/DuckDB."""

    def load_aligned_panel(
        self,
        campaign_id: str,
        variant_index: int,
    ) -> pl.LazyFrame:
        """
        Retorna LazyFrame contendo obrigatoriamente:
        - timestamp_us (Int64)
        - available_at_us (Int64)
        - symbol (Utf8)
        - best_bid, best_ask, mark_price, mark_high, mark_low (Float64)
        - realized_vol_bar, depth_10bps_usdt (Float64)
        - funding_rate (Float64), is_funding_cut (Boolean)
        - target_weight (Float64), maker_fill_prob (Float64)
        """
        ...


class Stage07UniversalResearchEngine:
    """
    Motor de simulação híbrido (Polars vetorizado + Ledger Cross-Margin event-driven)
    para contratos perpétuos Binance USD-M Futures.
    """

    def __init__(
        self,
        data_loader: PiTMarketDataLoader,
        brackets_by_symbol: dict[str, list[NotionalMarginBracket]],
        output_dir: Path,
        micro_cfg: MicrostructureConfig | None = None,
        variant_indices: list[int] | None = None,
    ) -> None:
        self._loader = data_loader
        self._brackets = brackets_by_symbol
        self._output_dir = output_dir
        self._cfg = micro_cfg or MicrostructureConfig()
        self._variants = variant_indices or [0]

    @property
    def stage_name(self) -> str:
        return "stage_07_universal_research_engine"

    async def execute(self, ctx: CampaignContext) -> StageOutcome:
        results: list[SimulationArtifactResult] = []
        any_insolvency = False

        for v_idx in self._variants:
            lf = self._loader.load_aligned_panel(str(ctx.campaign_id), v_idx)
            sim_res = self._simulate_single_variant(ctx, v_idx, lf)
            results.append(sim_res)
            if sim_res.liquidation_occurred:
                any_insolvency = True

        # Se todas as variantes sofreram liquidação forçada, rejeita por insolvência
        if all(r.liquidation_occurred for r in results):
            return StageOutcome(
                next_state=CampaignState.REJECTED_INSOLVENCY,
                failure_taxonomy="MARGIN_LIQUIDATION",
                evidence_payload={
                    "variants_simulated": len(results),
                    "liquidated_variants": len(results),
                },
                elapsed_compute_sec=0.0,
            )

        best_valid = max(
            (r for r in results if not r.liquidation_occurred),
            key=lambda r: r.sharpe_raw_is,
        )

        return StageOutcome(
            next_state=CampaignState.SIMULATION_COMPLETED,
            failure_taxonomy="NONE",
            evidence_payload={
                "variants_simulated": len(results),
                "any_variant_liquidated": any_insolvency,
                "best_variant_index": best_valid.variant_index,
                "best_sharpe_raw_is": round(best_valid.sharpe_raw_is, 6),
                "best_net_pnl_usdt": round(best_valid.net_pnl_usdt, 6),
                "best_net_funding_usdt": round(best_valid.net_funding_usdt, 6),
                "best_total_fees_usdt": round(best_valid.total_fees_usdt, 6),
                "max_margin_utilization": round(best_valid.max_margin_utilization, 6),
                "returns_parquet_uri": best_valid.returns_parquet_uri,
            },
            elapsed_compute_sec=0.0,
        )

    def _simulate_single_variant(
        self,
        ctx: CampaignContext,
        variant_index: int,
        lf: pl.LazyFrame,
    ) -> SimulationArtifactResult:
        # 1. CAMADA VETORIZADA POLARS: Gate Point-in-Time e pré-cálculo de microestrutura
        prepared_df = (
            lf.filter(pl.col("available_at_us") <= pl.col("timestamp_us"))
            .with_columns([
                ((pl.col("best_bid") + pl.col("best_ask")) * 0.5).alias("mid_price"),
                ((pl.col("best_ask") - pl.col("best_bid")) * 0.5).alias("half_spread"),
            ])
            .with_columns([
                # Componente linear de spread (parcela taker)
                ((1.0 - pl.col("maker_fill_prob")) * pl.col("half_spread")).alias("spread_cost_px"),
                # Coeficiente pré-computado da lei da raiz quadrada para impacto de mercado
                (
                    self._cfg.impact_eta
                    * pl.col("realized_vol_bar")
                    * pl.col("mid_price")
                    / pl.col("depth_10bps_usdt").clip(lower_bound=1000.0).sqrt()
                ).alias("impact_slope"),
            ])
            .sort(["timestamp_us", "symbol"])
            .collect()
        )

        symbols = prepared_df["symbol"].unique(maintain_order=True).to_list()
        timestamps = prepared_df["timestamp_us"].unique(maintain_order=True).to_numpy()
        n_steps = len(timestamps)
        n_assets = len(symbols)

        # Converte painéis Polars para matrizes densas (T, N_assets) contíguas
        def _to_matrix(col_name: str, fill_value: float = 0.0) -> np.ndarray:
            pivoted = (
                prepared_df.pivot(
                    on="symbol",
                    index="timestamp_us",
                    values=col_name,
                    aggregate_function="first",
                )
                .sort("timestamp_us")
                .select(symbols)
                .fill_null(fill_value)
            )
            return pivoted.to_numpy().astype(np.float64, copy=False)

        mid_px = _to_matrix("mid_price")
        mark_px = _to_matrix("mark_price")
        mark_high = _to_matrix("mark_high")
        mark_low = _to_matrix("mark_low")
        spread_cost = _to_matrix("spread_cost_px")
        impact_slope = _to_matrix("impact_slope")
        funding_rate = _to_matrix("funding_rate")
        is_funding = _to_matrix("is_funding_cut").astype(bool)
        target_weights = _to_matrix("target_weight")
        maker_prob = _to_matrix("maker_fill_prob")

        # Pré-compila tabelas de margem escalonada por ativo em arrays NumPy
        bracket_caps, bracket_mmr, bracket_ma, max_lev_arr = self._compile_bracket_arrays(symbols)

        # 2. CAMADA EVENT-DRIVEN CONTÁBIL (CROSS-MARGIN LEDGER)
        initial_usdt = ctx.initial_capital_brl / self._cfg.usd_brl_initial_rate
        wallet_balance = initial_usdt
        positions = np.zeros(n_assets, dtype=np.float64)     # q_{i,t}
        avg_entry_px = np.zeros(n_assets, dtype=np.float64)  # \bar{P}_{i,t}^{entry}

        equity_curve = np.empty(n_steps, dtype=np.float64)
        step_returns = np.zeros(n_steps, dtype=np.float64)

        total_fees = 0.0
        net_funding = 0.0
        gross_realized_pnl = 0.0
        total_trades = 0
        max_util = 0.0
        liquidated = False

        for t in range(n_steps):
            # --- FASE A: VERIFICAÇÃO DE SOLVÊNCIA INTRABARRA (PIOR CASO MARK PRICE) ---
            if np.any(positions != 0.0):
                worst_mark = np.where(positions > 0.0, mark_low[t], mark_high[t])
                worst_unrealized = np.sum(positions * (worst_mark - avg_entry_px))
                worst_equity = wallet_balance + worst_unrealized

                worst_notional = np.abs(positions) * worst_mark
                maint_margin_req = self._compute_tiered_mm(
                    worst_notional, bracket_caps, bracket_mmr, bracket_ma
                )

                if worst_equity <= maint_margin_req:
                    # Liquidação forçada da conta Cross-Margin
                    liq_fee = np.sum(worst_notional) * self._cfg.insurance_clearance_fee
                    wallet_balance = max(0.0, worst_equity - liq_fee)
                    positions.fill(0.0)
                    avg_entry_px.fill(0.0)
                    liquidated = True
                    equity_curve[t:] = wallet_balance
                    break

            # --- FASE B: LIQUIDAÇÃO DE FUNDING RATE NOS CORTES DE 8H ---
            if np.any(is_funding[t]) and np.any(positions != 0.0):
                active_cut = is_funding[t] & (positions != 0.0)
                # F_{i,t} = - q_{i,t^-} * P_{i,t}^{mark} * r_{i,t}^{fund}
                funding_cf = -positions[active_cut] * mark_px[t, active_cut] * funding_rate[t, active_cut]
                step_funding = float(np.sum(funding_cf))
                wallet_balance += step_funding
                net_funding += step_funding

            # --- FASE C: PATRIMÔNIO CORRENTE E REBALANCEAMENTO DE POSIÇÕES ---
            unrealized_pnl = float(np.sum(positions * (mark_px[t] - avg_entry_px)))
            equity = wallet_balance + unrealized_pnl

            if equity <= 0.0:
                liquidated = True
                equity_curve[t:] = 0.0
                break

            desired_notional = target_weights[t] * equity
            # Gate de alavancagem máxima por contrato
            max_contract_notional = equity * max_lev_arr * self._cfg.max_margin_utilization
            desired_notional = np.clip(
                desired_notional, -max_contract_notional, max_contract_notional
            )

            # Gate de utilização agregada da margem inicial (teto 85% do equity)
            req_init_margin = float(np.sum(np.abs(desired_notional) / max_lev_arr))
            margin_cap = equity * self._cfg.max_margin_utilization
            if req_init_margin > margin_cap and req_init_margin > 0.0:
                desired_notional *= margin_cap / req_init_margin

            desired_qty = np.where(mark_px[t] > 0.0, desired_notional / mark_px[t], 0.0)
            delta_q = desired_qty - positions

            for i in range(n_assets):
                dq = delta_q[i]
                if abs(dq) * mid_px[t, i] < 5.0:  # Ignora micro-ajustes abaixo do minNotional
                    continue

                side = 1.0 if dq > 0.0 else -1.0
                trade_notional_est = abs(dq) * mid_px[t, i]

                # P_{i,t}^{exec} = M_{i,t} + sgn(dq) * [spread_cost + impact_slope * sqrt(Notional)]
                slippage_px = spread_cost[t, i] + impact_slope[t, i] * np.sqrt(trade_notional_est)
                exec_px = mid_px[t, i] + side * slippage_px

                # Taxa efetiva ponderada pela probabilidade de preenchimento maker
                eff_fee_rate = (
                    maker_prob[t, i] * self._cfg.maker_fee
                    + (1.0 - maker_prob[t, i]) * self._cfg.taker_fee
                )
                fee_usdt = abs(dq) * exec_px * eff_fee_rate
                wallet_balance -= fee_usdt
                total_fees += fee_usdt
                total_trades += 1

                # Contabilidade de preço médio e PnL realizado
                q_prev = positions[i]
                if q_prev == 0.0 or np.sign(q_prev) == np.sign(dq):
                    # Abertura ou aumento de posição
                    new_q = q_prev + dq
                    avg_entry_px[i] = (abs(q_prev) * avg_entry_px[i] + abs(dq) * exec_px) / abs(new_q)
                    positions[i] = new_q
                else:
                    # Redução parcial, fechamento total ou inversão de mão
                    closed_qty = min(abs(q_prev), abs(dq))
                    realized = closed_qty * (exec_px - avg_entry_px[i]) * np.sign(q_prev)
                    wallet_balance += realized
                    gross_realized_pnl += realized

                    new_q = q_prev + dq
                    if abs(new_q) < 1e-12:
                        positions[i] = 0.0
                        avg_entry_px[i] = 0.0
                    elif np.sign(new_q) != np.sign(q_prev):
                        positions[i] = new_q
                        avg_entry_px[i] = exec_px
                    else:
                        positions[i] = new_q

            # Atualiza patrimônio pós-execução e registra utilização de margem
            post_unrealized = float(np.sum(positions * (mark_px[t] - avg_entry_px)))
            post_equity = wallet_balance + post_unrealized
            equity_curve[t] = post_equity

            if t > 0 and equity_curve[t - 1] > 0.0:
                step_returns[t] = (post_equity / equity_curve[t - 1]) - 1.0

            cur_notional = np.abs(positions) * mark_px[t]
            cur_mm = self._compute_tiered_mm(cur_notional, bracket_caps, bracket_mmr, bracket_ma)
            if post_equity > 0.0:
                max_util = max(max_util, cur_mm / post_equity)

        # 3. PERSISTÊNCIA DA SÉRIE DE RETORNOS EM PARQUET PARA O ESTÁGIO 08
        out_path = self._output_dir / f"{ctx.campaign_id}_v{variant_index:03d}_returns.parquet"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame({
            "timestamp_us": timestamps,
            "equity_usdt": equity_curve,
            "net_return": step_returns,
        }).write_parquet(out_path, compression="zstd", compression_level=3)

        std_ret = float(np.std(step_returns[1:], ddof=1)) if n_steps > 2 else 0.0
        sharpe_raw = float(np.mean(step_returns[1:]) / std_ret) if std_ret > 1e-12 else 0.0
        net_pnl = float(equity_curve[-1] - initial_usdt)

        return SimulationArtifactResult(
            variant_index=variant_index,
            total_trades=total_trades,
            gross_pnl_usdt=gross_realized_pnl,
            total_fees_usdt=total_fees,
            net_funding_usdt=net_funding,
            net_pnl_usdt=net_pnl,
            liquidation_occurred=liquidated,
            max_margin_utilization=max_util,
            sharpe_raw_is=sharpe_raw,
            returns_parquet_uri=str(out_path),
        )

    def _compile_bracket_arrays(
        self, symbols: list[str]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Converte listas de brackets heterogêneas em matrizes retangulares NumPy."""
        max_tiers = max(len(self._brackets[s]) for s in symbols)
        n_assets = len(symbols)
        caps = np.full((n_assets, max_tiers), np.inf, dtype=np.float64)
        mmr = np.zeros((n_assets, max_tiers), dtype=np.float64)
        ma = np.zeros((n_assets, max_tiers), dtype=np.float64)
        max_lev = np.ones(n_assets, dtype=np.float64)

        for idx, sym in enumerate(symbols):
            tiers = sorted(self._brackets[sym], key=lambda b: b.notional_cap_usdt)
            max_lev[idx] = tiers[0].max_leverage
            for k, b in enumerate(tiers):
                caps[idx, k] = b.notional_cap_usdt
                mmr[idx, k] = b.maint_margin_rate
                ma[idx, k] = b.maint_amount_usdt

        return caps, mmr, ma, max_lev

    @staticmethod
    def _compute_tiered_mm(
        notionals: np.ndarray,
        caps: np.ndarray,
        mmr: np.ndarray,
        ma: np.ndarray,
    ) -> float:
        """Calcula MM_t = sum_i [ N_{i,t} * MMR_i(N_{i,t}) - MA_i(N_{i,t}) ]."""
        # Localiza o primeiro bracket cujo teto supera o nocional atual
        tier_idx = np.argmax(notionals[:, None] <= caps, axis=1)
        asset_idx = np.arange(len(notionals))
        selected_mmr = mmr[asset_idx, tier_idx]
        selected_ma = ma[asset_idx, tier_idx]
        mm_per_asset = np.maximum(0.0, notionals * selected_mmr - selected_ma)
        return float(np.sum(mm_per_asset))

```

---

## 3. Pontos Críticos de Fidelidade Contábil Garantidos no Código

* **Impossibilidade de *Look-Ahead* na Barra:** O filtro `pl.col("available_at_us") <= pl.col("timestamp_us")` é aplicado antes de qualquer pivotagem, garantindo que dados atrasados de *Open Interest* ou *Book Ticker* nunca contaminem a decisão.
* **Ordem Causal Exata Dentro da Barra ($t$):**
1. **Solvência antes da ordem:** Verifica se o portfólio sobreviveu aos extremos intrabarra (`mark_low` / `mark_high`) **antes** de permitir que o rebalanceamento tente zerar ou reduzir uma posição que já teria sido liquidada pela engine de risco da Binance.
2. **Funding antes do rebalanceamento:** O corte de `00:00`, `08:00` ou `16:00 UTC` incide sobre `positions` mantidas no instante imediatamente anterior ($t^-$), debitando ou creditando `wallet_balance` antes da abertura de novas posições no ciclo $t$.


* **Inversão de Posição (*Flip*) sem Distorção de Preço Médio:** Quando uma ordem reverte o sinal da posição (`np.sign(new_q) != np.sign(q_prev)`), o motor realiza primeiro o PnL da perna encerrada contra `avg_entry_px[i]` e reinicia `avg_entry_px[i]` exatamente no preço de execução `exec_px` da parcela remanescente.

---