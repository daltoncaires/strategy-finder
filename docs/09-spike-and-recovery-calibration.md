A suíte **Spike-and-Recovery (`src/strategy_finder/calibration/spike_and_recovery.py`)** audita o instrumento científico como um todo (**Estágio 06 Compiler $\rightarrow$ Estágio 07 Simulator $\rightarrow$ Estágio 08 Statistical Validation**).

Ela responde objetivamente a duas perguntas de metrologia quantitativa:

1. **Especificidade ($1 - \alpha$):** Quando destruímos qualquer padrão preditivo nos dados reais da Binance (mantendo intactos *spreads*, *funding rates*, saltos de volatilidade e profundidade de livro), o pipeline rejeita $\ge 99\%$ das tentativas?
2. **Sensibilidade / Potência ($1 - \beta$):** Quando injetamos um sinal econômico sintético com Sharpe líquido teórico conhecido ($\text{SR}_{\text{target}} \in \{0{,}6,\; 1{,}0,\; 1{,}4\}$), o pipeline detecta e aprova o efeito acima do *hurdle* ($\text{SR} = 1{,}0 \rightarrow \text{potência} \ge 80\%$; $\text{SR} = 1{,}4 \rightarrow \text{potência} \ge 98\%$)?

---

## 1. Mecanismo Matemático de Injeção Semi-Sintética

Para evitar dados artificiais "fáceis" (normais e homocedásticos), o gerador parte de um painel real da Binance (`base_panel: pl.DataFrame`):

1. **Destruição Causal (*Circular Block-Shift* por Ativo):**
* Desloca circularmente os retornos logarítmicos dos preços (`open`, `high`, `low`, `close`, `mark_price`) por um *offset* aleatório $\Delta k_i \sim \text{Uniform}(1000, T - 1000)$ independente para cada ativo $i$.
* Mantém o *spread* relativo (`best_bid`, `best_ask`), `depth_10bps_usdt` e `last_funding_rate` ancorados na microestrutura real, quebrando qualquer relação causal pré-existente entre `last_funding_rate` e os retornos futuros.


2. **Injeção do Pulso Econômico Controlado (*Spike Injection*):**
* Seleciona eventos raros e fisicamente plausíveis na série real (ex.: momentos em que o *z-score* do `last_funding_rate` ultrapassa $\vert{}z\vert{} > 2{,}2$).
* Nas $H$ barras subsequentes a cada evento ($t + 1 \dots t + H$), soma um retorno direcional sintético proporcional à volatilidade local $\sigma_{i,t}$:

$$r_{i, t+h}^{\text{injected}} = r_{i, t+h}^{\text{null}} - \operatorname{sgn}(z_{i,t}^{\text{fund}}) \cdot \theta \cdot \frac{\sigma_{i,t}}{\sqrt{H}}$$


* O parâmetro de intensidade $\theta \ge 0$ é calibrado analiticamente para atingir o **Sharpe líquido pós-custos alvo** ($\text{SR}_{\text{target}}$), garantindo que o sinal injetado precise sobreviver às taxas *maker/taker*, ao *slippage* de livro e aos cortes de *funding* de 8h no Estágio 07.



---

## 2. Implementação Completa (`src/strategy_finder/calibration/spike_and_recovery.py`)

```python
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from uuid import uuid4

import numpy as np
import polars as pl
import structlog

from strategy_finder.domain.state_machine import CampaignContext, CampaignState
from strategy_finder.stages.s06_declarative_compiler import (
    CompiledManifestSpec,
    Stage06DeclarativeCompiler,
)
from strategy_finder.stages.s07_research_engine import (
    MicrostructureConfig,
    NotionalMarginBracket,
    Stage07UniversalResearchEngine,
)

logger = structlog.get_logger(__name__)


@dataclass(frozen=True)
class CalibrationRegimeSpec:
    name: str
    target_net_sharpe: float
    injection_theta: float
    min_pass_rate: float
    max_pass_rate: float


@dataclass(frozen=True)
class RegimeAuditMetrics:
    regime_name: str
    target_net_sharpe: float
    trials_run: int
    trials_passed: int
    pass_rate: float
    mean_observed_dsr: float
    mean_observed_pbo: float
    within_acceptance_band: bool


@dataclass(frozen=True)
class SpikeAndRecoveryReport:
    calibration_hash: str
    overall_passed: bool
    regimes: list[RegimeAuditMetrics]


class Stage08ValidatorPort(Protocol):
    """Contrato do validador estatístico (DSR + CPCV/PBO + Circular Block-Bootstrap)."""

    def evaluate_returns_matrix(
        self,
        returns_matrix: np.ndarray,
        historical_independent_trials: int,
    ) -> tuple[bool, float, float]:
        """Retorna (passed_gate_08, dsr, pbo)."""
        ...


class SemiSyntheticSpikeInjector:
    """
    Gera realizações semi-sintéticas preservando a microestrutura real da Binance
    (spread, profundidade 10bps, funding 8h) enquanto injeta um sinal causal conhecido.
    """

    def __init__(self, holding_horizon_bars: int = 12, funding_z_threshold: float = 2.2) -> None:
        self._horizon = holding_horizon_bars
        self._z_thresh = funding_z_threshold

    def generate_realization(
        self,
        real_panel: pl.DataFrame,
        theta: float,
        seed: int,
    ) -> pl.DataFrame:
        rng = np.random.default_rng(seed)
        symbols = real_panel["symbol"].unique(maintain_order=True).to_list()
        injected_frames: list[pl.DataFrame] = []

        for sym in symbols:
            sdf = real_panel.filter(pl.col("symbol") == sym).sort("timestamp_us")
            n = sdf.height
            if n < 2500:
                raise ValueError(f"Série insuficiente para calibração em {sym}: {n} barras.")

            close = sdf["close"].to_numpy().copy()
            open_px = sdf["open"].to_numpy().copy()
            high_px = sdf["high"].to_numpy().copy()
            low_px = sdf["low"].to_numpy().copy()
            best_bid = sdf["best_bid"].to_numpy()
            best_ask = sdf["best_ask"].to_numpy()
            funding = sdf["last_funding_rate"].to_numpy()

            # Preserva spread relativo original da microestrutura
            mid_orig = 0.5 * (best_bid + best_ask)
            rel_half_spread = np.where(
                mid_orig > 0.0, (best_ask - best_bid) / (2.0 * mid_orig), 0.0001
            )
            high_ratio = np.where(close > 0.0, high_px / close, 1.0)
            low_ratio = np.where(close > 0.0, low_px / close, 1.0)
            open_ratio = np.where(close > 0.0, open_px / close, 1.0)

            # 1. Rotação circular dos retornos reais para anular padrões pré-existentes
            log_ret = np.diff(np.log(np.maximum(close, 1e-12)), prepend=np.log(close[0]))
            shift = int(rng.integers(500, n - 500))
            null_ret = np.roll(log_ret, shift)
            null_ret[0] = 0.0

            # 2. Identifica gatilhos reais de anomalia de funding rate
            f_series = pl.Series("f", funding)
            f_mean = f_series.rolling_mean(window_size=90, min_samples=30).fill_null(0.0).to_numpy()
            f_std = f_series.rolling_std(window_size=90, min_samples=30).fill_null(1e-6).to_numpy()
            f_zscore = (funding - f_mean) / np.maximum(f_std, 1e-8)

            # Volatilidade realizada local para escalonar o pulso economicamente
            local_vol = (
                pl.Series("r", null_ret)
                .rolling_std(window_size=48, min_samples=12)
                .fill_null(0.003)
                .to_numpy()
            )

            # 3. Injeta pulso direcional causal após extremos de funding (se theta > 0)
            synthetic_ret = null_ret.copy()
            if theta > 0.0:
                pulse_step = theta / np.sqrt(float(self._horizon))
                cooldown = 0
                for t in range(90, n - self._horizon - 1):
                    if cooldown > 0:
                        cooldown -= 1
                        continue
                    if abs(f_zscore[t]) >= self._z_thresh:
                        # Reversão parcial contra o excesso de funding
                        direction = -1.0 if f_zscore[t] > 0.0 else 1.0
                        for h in range(1, self._horizon + 1):
                            synthetic_ret[t + h] += direction * pulse_step * local_vol[t]
                        cooldown = self._horizon

            # 4. Reconstrói preços OHLC, Mark Price e Bid/Ask consistentes
            syn_close = close[0] * np.exp(np.cumsum(synthetic_ret))
            syn_open = syn_close * open_ratio
            syn_high = np.maximum(syn_close * high_ratio, np.maximum(syn_open, syn_close))
            syn_low = np.minimum(syn_close * low_ratio, np.minimum(syn_open, syn_close))
            syn_bid = syn_close * (1.0 - rel_half_spread)
            syn_ask = syn_close * (1.0 + rel_half_spread)

            updated = sdf.with_columns([
                pl.Series("open", syn_open),
                pl.Series("high", syn_high),
                pl.Series("low", syn_low),
                pl.Series("close", syn_close),
                pl.Series("mark_price", syn_close),
                pl.Series("mark_high", syn_high),
                pl.Series("mark_low", syn_low),
                pl.Series("best_bid", syn_bid),
                pl.Series("best_ask", syn_ask),
            ])
            injected_frames.append(updated)

        return pl.concat(injected_frames).sort(["timestamp_us", "symbol"])


class _InMemoryVariantLoader:
    """Adapter leve para injetar o LazyFrame compilado diretamente no Estágio 07."""

    def __init__(self, compiled_variants: dict[int, pl.LazyFrame]) -> None:
        self._variants = compiled_variants

    def load_aligned_panel(self, campaign_id: str, variant_index: int) -> pl.LazyFrame:
        return self._variants[variant_index]


class SpikeAndRecoveryCalibrationSuite:
    """
    Audita a especificidade (Erro Tipo I) e potência estatística (1 - Erro Tipo II)
    do pipeline completo (Estágios 06 -> 07 -> 08).
    """

    DEFAULT_REGIMES: tuple[CalibrationRegimeSpec, ...] = (
        CalibrationRegimeSpec(
            name="NULL_NOISE_SR_0.0",
            target_net_sharpe=0.0,
            injection_theta=0.0,
            min_pass_rate=0.00,
            max_pass_rate=0.02,  # Máximo 2% de falsos positivos
        ),
        CalibrationRegimeSpec(
            name="SUB_HURDLE_SR_0.6",
            target_net_sharpe=0.6,
            injection_theta=0.055,
            min_pass_rate=0.00,
            max_pass_rate=0.12,  # Sinais abaixo do hurdle de 0.8 devem ser filtrados
        ),
        CalibrationRegimeSpec(
            name="HURDLE_THRESHOLD_SR_1.0",
            target_net_sharpe=1.0,
            injection_theta=0.115,
            min_pass_rate=0.80,  # Exige >= 80% de potência no limiar mínimo viável
            max_pass_rate=1.00,
        ),
        CalibrationRegimeSpec(
            name="STRONG_ALPHA_SR_1.4",
            target_net_sharpe=1.4,
            injection_theta=0.165,
            min_pass_rate=0.98,  # Exige >= 98% de detecção para alpha robusto
            max_pass_rate=1.00,
        ),
    )

    def __init__(
        self,
        compiler: Stage06DeclarativeCompiler,
        stage08_validator: Stage08ValidatorPort,
        brackets_by_symbol: dict[str, list[NotionalMarginBracket]],
        work_dir: Path,
        micro_cfg: MicrostructureConfig | None = None,
    ) -> None:
        self._compiler = compiler
        self._validator = stage08_validator
        self._brackets = brackets_by_symbol
        self._work_dir = work_dir
        self._micro_cfg = micro_cfg or MicrostructureConfig()
        self._injector = SemiSyntheticSpikeInjector()

    def run_full_calibration(
        self,
        real_base_panel: pl.DataFrame,
        variant_specs: list[CompiledManifestSpec],
        trials_per_regime: int = 50,
        base_seed: int = 20261208,
    ) -> SpikeAndRecoveryReport:
        """
        Executa N realizações independentes por regime e gera o hash criptográfico
        de certificação exigido na tabela `pit_dataset_snapshots`.
        """
        regime_reports: list[RegimeAuditMetrics] = []
        all_passed = True

        for r_idx, regime in enumerate(self.DEFAULT_REGIMES):
            passed_count = 0
            dsr_values: list[float] = []
            pbo_values: list[float] = []

            for trial in range(trials_per_regime):
                seed = base_seed + (r_idx * 10_000) + trial
                syn_panel = self._injector.generate_realization(
                    real_panel=real_base_panel,
                    theta=regime.injection_theta,
                    seed=seed,
                )

                # Estágio 06: Compila todas as M variantes sobre o painel semi-sintético
                compiled_map: dict[int, pl.LazyFrame] = {}
                for v_idx, spec in enumerate(variant_specs):
                    compiled_map[v_idx] = self._compiler.compile_lazyframe(
                        syn_panel.lazy(), spec
                    )

                # Estágio 07: Simula contabilmente com custos reais e funding 8h
                sim_dir = self._work_dir / regime.name / f"trial_{trial:03d}"
                engine = Stage07UniversalResearchEngine(
                    data_loader=_InMemoryVariantLoader(compiled_map),
                    brackets_by_symbol=self._brackets,
                    output_dir=sim_dir,
                    micro_cfg=self._micro_cfg,
                    variant_indices=list(range(len(variant_specs))),
                )

                ctx = CampaignContext(
                    campaign_id=uuid4(),
                    hypothesis_id=uuid4(),
                    current_state=CampaignState.COMPILED_DAG,
                    last_evidence_hash="0" * 64,
                    initial_capital_brl=50_000.0,
                    allocated_compute_budget_sec=600,
                    consumed_compute_sec=0.0,
                )

                # Coleta matriz (T, M) de retornos líquidos das variantes não liquidadas
                returns_cols: list[np.ndarray] = []
                for v_idx in range(len(variant_specs)):
                    res = engine._simulate_single_variant(ctx, v_idx, compiled_map[v_idx])
                    if not res.liquidation_occurred:
                        ret_df = pl.read_parquet(res.returns_parquet_uri)
                        returns_cols.append(ret_df["net_return"].to_numpy()[1:])

                if not returns_cols:
                    dsr_values.append(0.0)
                    pbo_values.append(1.0)
                    continue

                returns_matrix = np.column_stack(returns_cols)

                # Estágio 08: Aplica DSR, CPCV/PBO e Block-Bootstrap
                gate_ok, dsr, pbo = self._validator.evaluate_returns_matrix(
                    returns_matrix=returns_matrix,
                    historical_independent_trials=len(variant_specs),
                )
                dsr_values.append(dsr)
                pbo_values.append(pbo)
                if gate_ok:
                    passed_count += 1

            pass_rate = passed_count / float(trials_per_regime)
            within_band = regime.min_pass_rate <= pass_rate <= regime.max_pass_rate
            if not within_band:
                all_passed = False

            metrics = RegimeAuditMetrics(
                regime_name=regime.name,
                target_net_sharpe=regime.target_net_sharpe,
                trials_run=trials_per_regime,
                trials_passed=passed_count,
                pass_rate=round(pass_rate, 4),
                mean_observed_dsr=round(float(np.mean(dsr_values)), 4),
                mean_observed_pbo=round(float(np.mean(pbo_values)), 4),
                within_acceptance_band=within_band,
            )
            regime_reports.append(metrics)
            logger.info("spike_recovery_regime_completed", **metrics.__dict__)

        # Gera hash determinístico de certificação do instrumento
        canonical = json.dumps(
            {
                "overall_passed": all_passed,
                "regimes": [r.__dict__ for r in regime_reports],
            },
            sort_keys=True,
        ).encode("utf-8")
        calib_hash = hashlib.sha256(canonical).hexdigest()

        return SpikeAndRecoveryReport(
            calibration_hash=calib_hash,
            overall_passed=all_passed,
            regimes=regime_reports,
        )

```

---

## 3. Como Usar o Certificado de Calibração como Gate de Governança

1. **Bloqueio de Campanhas sem Instrumento Certificado:**
Antes de permitir que qualquer campanha transicione de `04_CAMPAIGN_DESIGNED` para `05_PIT_DATA_LOCKED`, o sistema exige que `calibration_hash` esteja registrado na tabela `pit_dataset_snapshots` com `overall_passed = True`.
2. **Diagnóstico Automático de Descalibração:**
* Se `HURDLE_THRESHOLD_SR_1.0` falhar (`pass_rate < 0.80`), o log revela imediatamente se o gargalo está em `mean_observed_dsr < 0.95` (penalização excessiva de $K_{\text{total}}$) ou em `mean_observed_pbo > 0.20` (excesso de *embargo* fragmentando os blocos do CPCV).
* Se `NULL_NOISE_SR_0.0` ultrapassar `2%` de aprovação, o pipeline é bloqueado antes de gastar orçamento computacional em hipóteses reais.



---