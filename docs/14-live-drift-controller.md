O controlador ao vivo (**Shadow/Production Drift & Kill-Switch Controller**) atua como a barreira final de segurança dentro do **Trader Bot**. Ele impede a ativação de qualquer artefato não autenticado ou numericamente divergente, monitora continuamente a aderência entre a execução real e a distribuição validada no Estágio 08, e executa o protocolo *fail-closed* `FLATTEN_AND_LOCK_ARTIFACT` diante de degradação estrutural de *alpha*, explosão de *slippage* ou violação de *drawdown*.

---

## 1. Arquitetura do Controlador ao Vivo (`runtime/live_drift_controller.py`)

O ciclo de vida do artefato dentro do bot obedece a quatro barreiras sequenciais:

1. **Barreira de Autenticidade Criptográfica:**
* Para `SHADOW_INCUBATION`: valida a assinatura do compilador (`namespace="strategy-finder.manifest.v1"`).
* Para `PRODUCTION`: exige obrigatoriamente **ambas** as assinaturas válidas — do compilador e da ratificação humana (`namespace="strategy-finder.prod-ratification.v1"`).


2. **Barreira de Paridade Numérica (*Golden Vector Self-Test*):**
* Executa o grafo DAG incremental do bot sobre os casos de teste embutidos no manifesto e bloqueia a inicialização se qualquer nó ou `target_weight` divergir acima de `tolerance_atol` ($10^{-6}$).


3. **Monitores Estatísticos Contínuos (Por Trade Encerrado):**
* **EWMA Slippage Monitor:** Rastreia $\hat{s}_k = \lambda \cdot \Delta \text{slip}_k + (1 - \lambda)\hat{s}_{k-1}$ e dispara *halt* se $\hat{s}_k > \text{halt\_above}$.
* **Page-Hinkley CUSUM (Detecção de Quebra Estrutural de *Alpha*):** Monitora o desvio acumulado para baixo dos retornos líquidos por trade $r_k$ em relação à média esperada $\mu_0$ com margem de tolerância $\delta$:

$$m_k = \sum_{j=1}^{k} \left(r_j - \mu_0 + \delta\right), \qquad M_k = \max_{0 \le j \le k} m_j, \qquad \text{PH}_k = M_k - m_k$$



Quando $\text{PH}_k > h \cdot \sigma_0$, o controlador declara degradação estatística confirmada.


4. **Protocolo `FLATTEN_AND_LOCK_ARTIFACT`:**
* Envia ordens `reduceOnly` para zerar todas as posições abertas do artefato na Binance USDⓈ-M, grava um arquivo de trava imutável (`.lock`) no disco local e notifica o PostgreSQL para transicionar o estado para `RETIRED_DRIFT_HALTED`.



---

## 2. Implementação Completa (`src/strategy_finder/runtime/live_drift_controller.py`)

```python
from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import structlog
import yaml

from strategy_finder.adapters.ssh_signer import (
    CryptographicSignatureError,
    SignedManifestEnvelope,
    SshManifestSigner,
)
from strategy_finder.stages.s06_declarative_compiler import CompiledManifestSpec

logger = structlog.get_logger(__name__)


class BotExecutionMode(StrEnum):
    SHADOW_INCUBATION = "SHADOW_INCUBATION"
    PRODUCTION = "PRODUCTION"
    LOCKED_HALTED = "LOCKED_HALTED"


@dataclass(frozen=True)
class TradeTelemetryEvent:
    """Telemetria emitida pelo Trader Bot a cada trade ou ciclo de rebalanceamento."""

    timestamp_utc: datetime
    symbol: str
    expected_mid_px: float
    realized_exec_px: float
    side: int  # +1 compra, -1 venda
    realized_slippage_bps: float
    net_trade_return: float
    current_equity_usdt: float


@dataclass
class PageHinkleyCusumState:
    """Detector sequencial Page-Hinkley para quebra negativa na média de retornos."""

    expected_mean: float
    expected_std: float
    delta: float
    threshold_h: float
    cumulative_sum: float = 0.0
    running_max: float = 0.0
    observations: int = 0

    def update(self, net_return: float) -> tuple[bool, float]:
        """
        Atualiza estatística PH_k = M_k - m_k.
        Retorna (triggered, ph_statistic).
        """
        self.observations += 1
        # Acumula desvio em relação a (mu_0 - delta)
        self.cumulative_sum += net_return - (self.expected_mean - self.delta)
        if self.cumulative_sum > self.running_max:
            self.running_max = self.cumulative_sum

        ph_stat = self.running_max - self.cumulative_sum
        critical_limit = self.threshold_h * self.expected_std
        return (ph_stat > critical_limit), ph_stat


@dataclass
class EwmaSlippageState:
    """Monitor exponencial de derrapagem (slippage real vs. simulado)."""

    expected_mean_bps: float
    halt_above_bps: float
    window_trades: int
    ewma_value: float = field(init=False)
    alpha: float = field(init=False)
    observations: int = 0
    recent_samples: deque[float] = field(init=False)

    def __post_init__(self) -> None:
        self.ewma_value = self.expected_mean_bps
        self.alpha = 2.0 / (float(self.window_trades) + 1.0)
        self.recent_samples = deque(maxlen=self.window_trades)

    def update(self, slippage_bps: float) -> tuple[bool, float]:
        self.observations += 1
        self.recent_samples.append(slippage_bps)
        self.ewma_value = (self.alpha * slippage_bps) + ((1.0 - self.alpha) * self.ewma_value)
        # Exige amostra mínima de 5 trades antes de disparar por slippage isolado
        triggered = (self.observations >= 5) and (self.ewma_value > self.halt_above_bps)
        return triggered, self.ewma_value


class BotRuntimeEnginePort(Protocol):
    """Interface do motor incremental de execução do Trader Bot."""

    def evaluate_golden_case(
        self,
        spec: CompiledManifestSpec,
        timestamp_utc: datetime,
        symbol: str,
    ) -> tuple[dict[str, float], float]:
        """Retorna (valores_calculados_dos_nos, target_weight) usando o motor ao vivo."""
        ...

    async def flatten_all_positions_reduce_only(self, artifact_id: str) -> list[str]:
        """Cancela ordens abertas e encerra posições do artefato via reduceOnly."""
        ...


class GovernanceAlertPort(Protocol):
    """Porta de comunicação do Bot com o catálogo PostgreSQL do Strategy Finder."""

    async def report_artifact_halted(
        self,
        artifact_id: str,
        reason_code: str,
        diagnostics: dict[str, Any],
    ) -> None: ...


class LiveArtifactGuardController:
    """
    Controlador de integridade, incubação Shadow e Kill-Switch estatístico ao vivo.
    Garante que o Trader Bot opere estritamente dentro do envelope validado no Estágio 08/09.
    """

    def __init__(
        self,
        signer: SshManifestSigner,
        bot_engine: BotRuntimeEnginePort,
        governance_port: GovernanceAlertPort,
        lock_dir: Path,
    ) -> None:
        self._signer = signer
        self._bot = bot_engine
        self._gov = governance_port
        self._lock_dir = lock_dir.resolve()
        self._lock_dir.mkdir(parents=True, exist_ok=True)

        self._active_spec: CompiledManifestSpec | None = None
        self._artifact_id: str = ""
        self._mode: BotExecutionMode = BotExecutionMode.LOCKED_HALTED
        self._peak_equity_usdt: float = 0.0
        self._max_drawdown_limit: float = 0.085
        self._cusum: PageHinkleyCusumState | None = None
        self._slippage_mon: EwmaSlippageState | None = None

    @property
    def mode(self) -> BotExecutionMode:
        return self._mode

    def load_and_arm_manifest(
        self,
        manifest_yaml: str,
        compiler_sig: SignedManifestEnvelope,
        prod_ratification_sig: SignedManifestEnvelope | None,
        initial_equity_usdt: float,
    ) -> None:
        """
        Carrega, autentica criptograficamente e executa auto-teste de paridade
        antes de armar a estratégia no Trader Bot.
        """
        raw_doc = yaml.safe_load(manifest_yaml)
        metadata = raw_doc["metadata"]
        artifact_id = str(metadata["artifact_id"])
        requested_state = str(metadata["lifecycle_state"])

        # 1. Bloqueio imediato se existir arquivo de trava local de incidente anterior
        lock_file = self._lock_dir / f"{artifact_id}.lock"
        if lock_file.exists():
            raise RuntimeError(
                f"Artefato '{artifact_id}' possui trava de segurança ativa em {lock_file}."
            )

        # 2. Verificação da assinatura do Compiler (obrigatória em Shadow e Produção)
        if compiler_sig.namespace != SshManifestSigner.COMPILER_NAMESPACE:
            raise CryptographicSignatureError("Namespace inválido na assinatura do compilador.")
        if not self._signer.verify_manifest_signature(manifest_yaml, compiler_sig):
            raise CryptographicSignatureError(
                f"Assinatura do compilador inválida para o artefato '{artifact_id}'."
            )

        # 3. Verificação da co-assinatura humana se o modo solicitado for PRODUCTION
        if requested_state == BotExecutionMode.PRODUCTION.value:
            if prod_ratification_sig is None:
                raise CryptographicSignatureError(
                    "Modo PRODUCTION exige co-assinatura humana de ratificação de capital."
                )
            if prod_ratification_sig.namespace != SshManifestSigner.PRODUCTION_NAMESPACE:
                raise CryptographicSignatureError("Namespace inválido na ratificação humana.")
            if not self._signer.verify_manifest_signature(manifest_yaml, prod_ratification_sig):
                raise CryptographicSignatureError(
                    f"Assinatura humana inválida para produção do artefato '{artifact_id}'."
                )
            target_mode = BotExecutionMode.PRODUCTION
        elif requested_state == BotExecutionMode.SHADOW_INCUBATION.value:
            target_mode = BotExecutionMode.SHADOW_INCUBATION
        else:
            raise ValueError(f"Estado de ciclo de vida não executável no bot: '{requested_state}'")

        # 4. Validação estrutural e auto-teste de paridade (Golden Vectors)
        spec = CompiledManifestSpec.model_validate(raw_doc)
        self._run_parity_self_test(spec)

        # 5. Inicializa monitores estatísticos a partir dos parâmetros do manifesto
        risk_cfg = raw_doc["risk_and_killswitch"]
        self._max_drawdown_limit = float(risk_cfg["hard_limits"]["max_strategy_drawdown_pct"])

        for mon in risk_cfg["statistical_drift_monitors"]:
            if mon["metric"] == "SLIPPAGE_DELTA_BPS":
                self._slippage_mon = EwmaSlippageState(
                    expected_mean_bps=float(mon["expected_mean"]),
                    halt_above_bps=float(mon["halt_above"]),
                    window_trades=int(mon["window_trades"]),
                )
            elif mon["metric"] == "NET_TRADE_RETURN":
                self._cusum = PageHinkleyCusumState(
                    expected_mean=float(mon["expected_mean"]),
                    expected_std=float(mon["expected_std"]),
                    delta=float(mon["delta"]),
                    threshold_h=float(mon["threshold_h"]),
                )

        if self._cusum is None or self._slippage_mon is None:
            raise ValueError("Manifesto incompleto: monitores CUSUM e SLIPPAGE são obrigatórios.")

        self._active_spec = spec
        self._artifact_id = artifact_id
        self._peak_equity_usdt = initial_equity_usdt
        self._mode = target_mode

        logger.info(
            "artifact_armed_successfully",
            artifact_id=artifact_id,
            mode=self._mode.value,
            max_dd_limit=self._max_drawdown_limit,
        )

    def _run_parity_self_test(self, spec: CompiledManifestSpec) -> None:
        tol = spec.parity_verification.tolerance_atol
        for tc in spec.parity_verification.test_cases:
            calc_nodes, calc_weight = self._bot.evaluate_golden_case(
                spec, tc.timestamp_utc, tc.symbol
            )
            for node_id, expected_val in tc.expected_nodes.items():
                actual_val = calc_nodes.get(node_id)
                if actual_val is None or not np.isclose(actual_val, expected_val, atol=tol):
                    raise RuntimeError(
                        f"Falha de paridade ao vivo no nó '{node_id}' ({tc.symbol}): "
                        f"esperado={expected_val}, bot={actual_val}"
                    )
            if not np.isclose(calc_weight, tc.expected_target_weight, atol=tol):
                raise RuntimeError(
                    f"Falha de paridade em target_weight ({tc.symbol}): "
                    f"esperado={tc.expected_target_weight}, bot={calc_weight}"
                )

    async def on_trade_telemetry(self, event: TradeTelemetryEvent) -> bool:
        """
        Processa telemetria em tempo real. Retorna True se o artefato permanece
        saudável; dispara FLATTEN_AND_LOCK_ARTIFACT e retorna False se houver quebra.
        """
        if self._mode == BotExecutionMode.LOCKED_HALTED:
            return False

        assert self._cusum is not None and self._slippage_mon is not None

        # 1. Monitor de Drawdown Máximo da Estratégia
        if event.current_equity_usdt > self._peak_equity_usdt:
            self._peak_equity_usdt = event.current_equity_usdt

        current_dd = 0.0
        if self._peak_equity_usdt > 0.0:
            current_dd = (self._peak_equity_usdt - event.current_equity_usdt) / self._peak_equity_usdt

        if current_dd >= self._max_drawdown_limit:
            await self._trigger_flatten_and_lock(
                reason_code="DRAWDOWN_LIMIT_BREACHED",
                diagnostics={
                    "current_drawdown": round(current_dd, 6),
                    "limit": self._max_drawdown_limit,
                    "equity_usdt": event.current_equity_usdt,
                },
            )
            return False

        # 2. Monitor EWMA de Slippage Real vs. Simulado
        slip_triggered, ewma_slip = self._slippage_mon.update(event.realized_slippage_bps)
        if slip_triggered:
            await self._trigger_flatten_and_lock(
                reason_code="LIVE_SLIPPAGE_DRIFT",
                diagnostics={
                    "ewma_slippage_bps": round(ewma_slip, 4),
                    "halt_above_bps": self._slippage_mon.halt_above_bps,
                    "symbol": event.symbol,
                },
            )
            return False

        # 3. Monitor Sequencial Page-Hinkley CUSUM sobre Retorno Líquido
        cusum_triggered, ph_stat = self._cusum.update(event.net_trade_return)
        if cusum_triggered:
            await self._trigger_flatten_and_lock(
                reason_code="PAGE_HINKLEY_ALPHA_DECAY",
                diagnostics={
                    "ph_statistic": round(ph_stat, 6),
                    "threshold_limit": round(
                        self._cusum.threshold_h * self._cusum.expected_std, 6
                    ),
                    "observations": self._cusum.observations,
                },
            )
            return False

        return True

    async def _trigger_flatten_and_lock(
        self,
        reason_code: str,
        diagnostics: dict[str, Any],
    ) -> None:
        """Executa protocolo fail-closed irreversível: zera posições, trava arquivo e reporta."""
        previous_mode = self._mode
        self._mode = BotExecutionMode.LOCKED_HALTED

        logger.critical(
            "killswitch_flatten_and_lock_triggered",
            artifact_id=self._artifact_id,
            previous_mode=previous_mode.value,
            reason=reason_code,
            diagnostics=diagnostics,
        )

        # 1. Encerra posições na Binance apenas se estava enviando ordens reais
        closed_orders: list[str] = []
        if previous_mode == BotExecutionMode.PRODUCTION:
            closed_orders = await self._bot.flatten_all_positions_reduce_only(self._artifact_id)

        # 2. Grava arquivo de trava local para impedir reinicialização automática após reboot
        lock_file = self._lock_dir / f"{self._artifact_id}.lock"
        lock_payload = {
            "artifact_id": self._artifact_id,
            "halted_at_utc": datetime.now(timezone.utc).isoformat(),
            "previous_mode": previous_mode.value,
            "reason_code": reason_code,
            "diagnostics": diagnostics,
            "closed_orders": closed_orders,
        }
        lock_file.write_text(json.dumps(lock_payload, indent=2), encoding="utf-8")

        # 3. Notifica o catálogo PostgreSQL para atualizar o estado e os priors EVOI
        await self._gov.report_artifact_halted(
            artifact_id=self._artifact_id,
            reason_code=reason_code,
            diagnostics=lock_payload,
        )

```

---

## 3. Fluxo de Transição Shadow $\rightarrow$ Produção

| Fase | Assinatura Exigida | Envio de Ordens Binance | Ação em Caso de Disparo do Kill-Switch |
| --- | --- | --- | --- |
| **`SHADOW_INCUBATION`** | `strategy-finder.manifest.v1` (Compiler) | **Desabilitado** (simula preenchimento contra L1/L2 em tempo real) | Grava `.lock`, aborta incubação e penaliza `LIVE_SLIPPAGE_DRIFT` no EVOI. |
| **`PRODUCTION`** | `manifest.v1` + `prod-ratification.v1` (Operador) | **Habilitado** dentro do teto `allocated_capital_brl` | Envia `reduceOnly` imediato, grava `.lock` e transiciona para `RETIRED_DRIFT_HALTED`. |

---
## 4. Fronteira com o Trader Bot (fora deste repositório)

`LiveArtifactGuardController` depende da porta `BotRuntimeEnginePort`, implementada pelo **Trader Bot externo**:

```python
class BotRuntimeEnginePort(Protocol):
    def evaluate_golden_case(
        self,
        spec: CompiledManifestSpec,
        timestamp_utc: datetime,
        symbol: str,
    ) -> tuple[dict[str, float], float]: ...

    async def flatten_all_positions_reduce_only(self, artifact_id: str) -> list[str]: ...
```

O que **este** repositório entrega:

* o `StrategyManifest v1` assinado (`Stage10DecisionKnowledge` + `SshManifestSigner`);
* o controlador de deriva, que decide `HALT`/`FLATTEN_AND_LOCK_ARTIFACT` e grava `.lock`;
* o estado `10_ADMITTED_PRODUCTION` e a promoção via `ratify-prod` (co-assinatura humana);
* o registro de `admitted_strategies` com `deployment_stage`.

O que **falta** e não pode ser simulado aqui:

1. **Runtime de execução** — loop de eventos que consome telemetria (fills, book, funding) e mantém posições; `BotRuntimeEnginePort` não tem implementação neste repo nem CLI própria.
2. **Feed de telemetria ao vivo** — WebSocket de *user data* e *market data*, reconexão, *sequence gap* handling.
3. **Gestão de ordens** — roteamento, cancelamento, `reduceOnly`, reconciliação de posição com a exchange.
4. **Entrypoint de operação** — o bot precisa carregar o manifesto, rodar os *golden vectors* e só então aceitar `PRODUCTION`.

Portanto `ratify-prod` leva a campanha até `10_ADMITTED_PRODUCTION` **no catálogo de governança**; operar capital real exige o bot externo implementando a porta e o feed. Enquanto isso, o estado máximo seguro é `SHADOW_INCUBATION`, onde o controlador valida deriva contra dados reais sem enviar ordens.
