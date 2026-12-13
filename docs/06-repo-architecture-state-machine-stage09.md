Abaixo está a arquitetura completa do repositório `strategy-finder`, organizada sob **Arquitetura Hexagonal (Ports & Adapters)** e **Domain-Driven Design (DDD)**, garantindo isolamento entre o núcleo científico puro, o armazenamento colunar (`Parquet` + `DuckDB`/`Polars`) e a persistência transacional (`PostgreSQL`).

---

## 1. Árvore de Diretórios do Repositório

```text
strategy-finder/
├── pyproject.toml
├── uv.lock
├── alembic.ini
├── migrations/
│   └── versions/
│       └── 0001_initial_scientific_governance.py
├── schemas/
│   └── strategy_manifest.v1.schema.json
├── src/
│   └── strategy_finder/
│       ├── __init__.py
│       ├── domain/                                 # Núcleo puro (sem dependências de I/O)
│       │   ├── models.py                           # Entidades: Hypothesis, Campaign, Manifest
│       │   ├── state_machine.py                    # Grafo de transições e invariantes fail-closed
│       │   ├── evoi.py                             # Cálculo Bayesiano Beta-Binomial de EVOI
│       │   └── economics.py                        # Paridade BRL/USDT, Selic líquida e Hurdle
│       ├── ports/                                  # Interfaces abstratas (Protocols)
│       │   ├── governance_repo.py                  # Contrato de persistência PostgreSQL
│       │   ├── pit_lakehouse.py                    # Contrato de leitura Parquet/DuckDB
│       │   └── cryptographic_signer.py             # Assinatura ssh-ed25519 dos manifestos
│       ├── stages/                                 # Implementação isolada dos 10 estágios
│       │   ├── s01_intelligence.py
│       │   ├── s02_hypothesis_factory.py
│       │   ├── s03_feasibility.py
│       │   ├── s04_campaign_designer.py
│       │   ├── s05_pit_data.py
│       │   ├── s06_declarative_compiler.py
│       │   ├── s07_research_engine.py              # Simulador vetorizado Polars (funding/margem)
│       │   ├── s08_scientific_validation.py        # DSR, CPCV/PBO e Block-Bootstrap
│       │   ├── s09_economic_qualification.py       # ΔR Hedged/Unhedged vs. TESOURO_SELIC_NET_BRL
│       │   └── s10_decision_knowledge.py           # Emissão de Artifact Bundle + atualização EVOI
│       ├── calibration/
│       │   └── spike_and_recovery.py               # Suíte de injeção sintética (potência 1 - β)
│       ├── adapters/                               # Implementações concretas de infraestrutura
│       │   ├── postgres_repo.py                    # SQLAlchemy 2.0 + transações atômicas de log
│       │   ├── duckdb_parquet_store.py             # Leitura zero-copy Hive-partitioned
│       │   └── ssh_signer.py                       # Wrapper ssh-keygen -Y sign
│       └── orchestration/
│           ├── runner.py                           # Motor determinístico e idempotente dos 10 estágios
│           └── cli.py                              # Entrypoint operacional
└── tests/
    ├── unit/
    │   ├── test_state_machine_invariants.py
    │   ├── test_dsr_pbo_math.py
    │   └── test_brl_selic_parity.py
    └── integration/
        └── test_spike_and_recovery_pipeline.py

```

---

## 2. Configuração do Projeto (`pyproject.toml`)

```toml
[build-system]
requires = ["hatchling>=1.25.0"]
build-backend = "hatchling.build"

[project]
name = "strategy-finder"
version = "0.1.0"
description = "Autonomous Economic Discovery Engine for Binance USD-M Futures"
readme = "README.md"
requires-python = ">=3.12"
dependencies = [
    "polars>=1.14.0",
    "duckdb>=1.1.3",
    "pyarrow>=18.0.0",
    "numpy>=2.1.0",
    "scipy>=1.14.0",
    "pydantic>=2.9.2",
    "pydantic-settings>=2.6.0",
    "sqlalchemy[asyncio]>=2.0.36",
    "asyncpg>=0.30.0",
    "alembic>=1.14.0",
    "pyyaml>=6.0.2",
    "structlog>=24.4.0",
    "typer>=0.13.0",
]

[dependency-groups]
dev = [
    "pytest>=8.3.3",
    "pytest-asyncio>=0.24.0",
    "hypothesis>=6.118.0",
    "ruff>=0.7.4",
    "mypy>=1.13.0",
    "bandit>=1.7.10",
    "types-PyYAML>=6.0.12",
]

[project.scripts]
strategy-finder = "strategy_finder.orchestration.cli:app"

[tool.hatch.build.targets.wheel]
packages = ["src/strategy_finder"]

[tool.ruff]
line-length = 100
target-version = "py312"

[tool.ruff.lint]
select = ["E", "F", "I", "N", "UP", "B", "SIM", "PTH", "RUF"]

[tool.mypy]
python_version = "3.12"
strict = true
warn_return_any = true
warn_unused_configs = true
disallow_untyped_defs = true

```

---

## 3. Contratos de Domínio e Máquina de Estados (`domain/state_machine.py`)

Este módulo define os estados, as transições legalmente permitidas e o envelope imutável de saída (`StageResult`) que cada estágio deve devolver ao orquestrador.

```python
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any
from uuid import UUID


class CampaignState(StrEnum):
    INTELLIGENCE_DRAFT = "01_INTELLIGENCE_DRAFT"
    HYPOTHESIS_FORMULATED = "02_HYPOTHESIS_FORMULATED"
    FEASIBILITY_PASSED = "03_FEASIBILITY_PASSED"
    CAMPAIGN_DESIGNED = "04_CAMPAIGN_DESIGNED"
    PIT_DATA_LOCKED = "05_PIT_DATA_LOCKED"
    COMPILED_DAG = "06_COMPILED_DAG"
    SIMULATION_COMPLETED = "07_SIMULATION_COMPLETED"
    STATISTICALLY_VALIDATED = "08_STATISTICALLY_VALIDATED"
    ECONOMICALLY_QUALIFIED = "09_ECONOMICALLY_QUALIFIED"
    ADMITTED_SHADOW = "10_ADMITTED_SHADOW"
    ADMITTED_PRODUCTION = "10_ADMITTED_PRODUCTION"

    # Estados Terminais de Rejeição / Encerramento
    REJECTED_FEASIBILITY = "REJECTED_FEASIBILITY"
    REJECTED_DATA_INADMISSIBLE = "REJECTED_DATA_INADMISSIBLE"
    REJECTED_INSOLVENCY = "REJECTED_INSOLVENCY"
    REJECTED_STATISTICAL = "REJECTED_STATISTICAL"
    REJECTED_ECONOMIC_HURDLE = "REJECTED_ECONOMIC_HURDLE"
    INCONCLUSIVE_POWER_DEFICIT = "INCONCLUSIVE_POWER_DEFICIT"
    RETIRED_DRIFT_HALTED = "RETIRED_DRIFT_HALTED"


TERMINAL_STATES: frozenset[CampaignState] = frozenset({
    CampaignState.REJECTED_FEASIBILITY,
    CampaignState.REJECTED_DATA_INADMISSIBLE,
    CampaignState.REJECTED_INSOLVENCY,
    CampaignState.REJECTED_STATISTICAL,
    CampaignState.REJECTED_ECONOMIC_HURDLE,
    CampaignState.INCONCLUSIVE_POWER_DEFICIT,
    CampaignState.RETIRED_DRIFT_HALTED,
})


# Grafo estrito de transições válidas (Fail-Closed)
# Espelha exatamente ALLOWED_TRANSITIONS em domain/state_machine.py.
# INCONCLUSIVE_POWER_DEFICIT é alcançável a partir de qualquer estado não-terminal
# (inclusive 09_ECONOMICALLY_QUALIFIED) porque o runner pode esgotar o orçamento
# de cómputo em qualquer gate; REJECTED_FEASIBILITY também é emitido pelo Stage 02
# a partir de 01_INTELLIGENCE_DRAFT (executor dobrado dentro do Stage 01).
ALLOWED_TRANSITIONS: dict[CampaignState, frozenset[CampaignState]] = {
    CampaignState.INTELLIGENCE_DRAFT: frozenset({
        CampaignState.HYPOTHESIS_FORMULATED,
        CampaignState.REJECTED_FEASIBILITY,
        CampaignState.INCONCLUSIVE_POWER_DEFICIT,
    }),
    CampaignState.HYPOTHESIS_FORMULATED: frozenset({
        CampaignState.FEASIBILITY_PASSED,
        CampaignState.REJECTED_FEASIBILITY,
        CampaignState.INCONCLUSIVE_POWER_DEFICIT,
    }),
    CampaignState.FEASIBILITY_PASSED: frozenset({
        CampaignState.CAMPAIGN_DESIGNED,
        CampaignState.INCONCLUSIVE_POWER_DEFICIT,
    }),
    CampaignState.CAMPAIGN_DESIGNED: frozenset({
        CampaignState.PIT_DATA_LOCKED,
        CampaignState.REJECTED_DATA_INADMISSIBLE,
        CampaignState.INCONCLUSIVE_POWER_DEFICIT,
    }),
    CampaignState.PIT_DATA_LOCKED: frozenset({
        CampaignState.COMPILED_DAG,
        CampaignState.REJECTED_DATA_INADMISSIBLE,
        CampaignState.INCONCLUSIVE_POWER_DEFICIT,
    }),
    CampaignState.COMPILED_DAG: frozenset({
        CampaignState.SIMULATION_COMPLETED,
        CampaignState.REJECTED_INSOLVENCY,
        CampaignState.INCONCLUSIVE_POWER_DEFICIT,
    }),
    CampaignState.SIMULATION_COMPLETED: frozenset({
        CampaignState.STATISTICALLY_VALIDATED,
        CampaignState.REJECTED_STATISTICAL,
        CampaignState.INCONCLUSIVE_POWER_DEFICIT,
    }),
    CampaignState.STATISTICALLY_VALIDATED: frozenset({
        CampaignState.ECONOMICALLY_QUALIFIED,
        CampaignState.REJECTED_ECONOMIC_HURDLE,
        CampaignState.INCONCLUSIVE_POWER_DEFICIT,
    }),
    CampaignState.ECONOMICALLY_QUALIFIED: frozenset({
        CampaignState.ADMITTED_SHADOW,
        CampaignState.INCONCLUSIVE_POWER_DEFICIT,
    }),
    CampaignState.ADMITTED_SHADOW: frozenset({
        CampaignState.ADMITTED_PRODUCTION,
        CampaignState.RETIRED_DRIFT_HALTED,
    }),
    CampaignState.ADMITTED_PRODUCTION: frozenset({
        CampaignState.RETIRED_DRIFT_HALTED,
    }),
}


class IllegalStateTransitionError(ValueError):
    """Violação de invariante na máquina de estados científica."""


@dataclass(frozen=True)
class CampaignContext:
    campaign_id: UUID
    hypothesis_id: UUID
    current_state: CampaignState
    last_evidence_hash: str
    initial_capital_brl: float
    allocated_compute_budget_sec: float
    consumed_compute_sec: float


@dataclass(frozen=True)
class StageOutcome:
    next_state: CampaignState
    failure_taxonomy: str
    evidence_payload: dict[str, Any]
    elapsed_compute_sec: float
    evidence_hash: str = field(init=False)

    def __post_init__(self) -> None:
        canonical = json.dumps(
            {
                "next_state": self.next_state.value,
                "failure_taxonomy": self.failure_taxonomy,
                "evidence_payload": self.evidence_payload,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")
        object.__setattr__(self, "evidence_hash", hashlib.sha256(canonical).hexdigest())
        # NOTA: sem default=str de propósito — payloads não-serializáveis
        # (ex.: UUID) falham ruidosamente na origem em vez de hash silencioso.


def validate_transition(current: CampaignState, target: CampaignState) -> None:
    if current in TERMINAL_STATES:
        raise IllegalStateTransitionError(
            f"Estado terminal '{current.value}' não admite novas transições."
        )
    allowed = ALLOWED_TRANSITIONS.get(current, frozenset())
    if target not in allowed:
        raise IllegalStateTransitionError(
            f"Transição ilegal: {current.value} -> {target.value}"
        )

```

---

## 4. Runner Determinístico dos 10 Estágios (`orchestration/runner.py`)

O *Runner* executa cada campanha passo a passo, impondo **teto de orçamento computacional**, **idempotência por hash de evidência**, **persistência atômica no PostgreSQL** e **atualização Bayesiana automática (EVOI)** no encerramento.

```python
from __future__ import annotations

import time
from typing import Protocol
from uuid import UUID

import structlog

from strategy_finder.domain.state_machine import (
    TERMINAL_STATES,
    CampaignContext,
    CampaignState,
    IllegalStateTransitionError,
    StageOutcome,
    validate_transition,
)

logger = structlog.get_logger(__name__)


class StageExecutor(Protocol):
    """Contrato único implementado por cada um dos 10 estágios."""

    @property
    def stage_name(self) -> str: ...

    async def execute(self, ctx: CampaignContext) -> StageOutcome: ...


class GovernanceRepository(Protocol):
    """Porta de persistência transacional (PostgreSQL)."""

    async def load_campaign(self, campaign_id: UUID) -> CampaignContext: ...

    async def commit_stage(  # wrapper compat: commit_transition
        self,
        campaign_id: UUID,
        from_state: CampaignState,
        outcome: StageOutcome,
        actor: str,
    ) -> CampaignContext: ...

    async def update_evoi_from_campaign(  # + update_evoi_priors(family, taxonomy, elapsed, realized)
        self,
        campaign_id: UUID,
        terminal_state: CampaignState,
        failure_taxonomy: str,
    ) -> None: ...


class ScientificPipelineRunner:
    """
    Orquestrador determinístico fail-closed para os 10 estágios do Strategy Finder.
    Garante que nenhuma campanha avance sem evidência persistida e respeita
    a fronteira de autonomia (para em ADMITTED_SHADOW aguardando assinatura humana).
    """

    def __init__(
        self,
        repo: GovernanceRepository,
        stage_registry: dict[CampaignState, StageExecutor],
    ) -> None:
        self._repo = repo
        self._stages = stage_registry

    async def run_campaign_until_stop(self, campaign_id: UUID) -> CampaignContext:
        ctx = await self._repo.load_campaign(campaign_id)
        log = logger.bind(campaign_id=str(campaign_id), hypothesis_id=str(ctx.hypothesis_id))

        while True:
            # 1. Verifica estados terminais ou fronteira de delegação humana
            if ctx.current_state in TERMINAL_STATES:
                log.info("campaign_reached_terminal_state", state=ctx.current_state.value)
                return ctx

            if ctx.current_state == CampaignState.ADMITTED_SHADOW:
                log.info(
                    "campaign_awaiting_human_ratification",
                    state=ctx.current_state.value,
                    evidence_hash=ctx.last_evidence_hash,
                )
                return ctx

            # 2. Verifica orçamento científico (Compute Budget Gate)
            if ctx.consumed_compute_sec >= ctx.allocated_compute_budget_sec:
                log.warning(
                    "compute_budget_exhausted",
                    consumed=ctx.consumed_compute_sec,
                    allocated=ctx.allocated_compute_budget_sec,
                )
                budget_outcome = StageOutcome(
                    next_state=CampaignState.INCONCLUSIVE_POWER_DEFICIT,
                    failure_taxonomy="COMPUTE_BUDGET_EXCEEDED",
                    evidence_payload={"consumed_sec": ctx.consumed_compute_sec},
                    elapsed_compute_sec=0.0,
                )
                ctx = await self._apply_safe_transition(ctx, budget_outcome, actor="budget_guard")
                await self._repo.update_evoi_priors(
                    ctx.campaign_id, ctx.current_state, budget_outcome.failure_taxonomy
                )
                return ctx

            # 3. Resolve o executor determinístico do estágio atual
            executor = self._stages.get(ctx.current_state)
            if executor is None:
                raise IllegalStateTransitionError(
                    f"Nenhum executor registrado para o estado '{ctx.current_state.value}'."
                )

            # 4. Executa o estágio com medição precisa de tempo de CPU/wall-clock
            t0 = time.perf_counter()
            try:
                raw_outcome = await executor.execute(ctx)
                elapsed = time.perf_counter() - t0
                outcome = StageOutcome(
                    next_state=raw_outcome.next_state,
                    failure_taxonomy=raw_outcome.failure_taxonomy,
                    evidence_payload=raw_outcome.evidence_payload,
                    elapsed_compute_sec=elapsed,
                )
            except Exception as exc:
                # Fail-Closed: exceções não tratadas jamais avançam a campanha
                log.exception("stage_execution_failed_closed", stage=executor.stage_name)
                raise RuntimeError(
                    f"Falha crítica fail-closed no estágio {executor.stage_name}: {exc}"
                ) from exc

            # 5. Valida transição e persiste atomicamente (estado + state_transition_log)
            ctx = await self._apply_safe_transition(ctx, outcome, actor=executor.stage_name)
            log.info(
                "stage_transition_committed",
                stage=executor.stage_name,
                new_state=ctx.current_state.value,
                evidence_hash=ctx.last_evidence_hash,
                elapsed_sec=round(outcome.elapsed_compute_sec, 4),
            )

            # 6. Retroalimentação Bayesiana (EVOI) ao atingir conclusão positiva ou negativa
            if (
                ctx.current_state in TERMINAL_STATES
                or ctx.current_state == CampaignState.ADMITTED_SHADOW
            ):
                await self._repo.update_evoi_priors(
                    campaign_id=ctx.campaign_id,
                    terminal_state=ctx.current_state,
                    failure_taxonomy=outcome.failure_taxonomy,
                )

    async def _apply_safe_transition(
        self,
        ctx: CampaignContext,
        outcome: StageOutcome,
        actor: str,
    ) -> CampaignContext:
        validate_transition(ctx.current_state, outcome.next_state)
        return await self._repo.commit_transition(
            campaign_id=ctx.campaign_id,
            from_state=ctx.current_state,
            outcome=outcome,
            actor=actor,
        )

```

---

## 5. Exemplo de Implementação de Estágio (`stages/s09_economic_qualification.py`)

Demonstra como um estágio concreto consome o `CampaignContext`, aplica o *hurdle* dinâmico em BRL sobre o `TESOURO_SELIC_NET_BRL` e devolve um `StageOutcome` auditável.

```python
from __future__ import annotations

from typing import Protocol

from strategy_finder.domain.state_machine import (
    CampaignContext,
    CampaignState,
    StageOutcome,
)


class EconomicMetricsProvider(Protocol):
    async def evaluate_campaign_brl(self, campaign_id: str) -> dict[str, float]: ...


class Stage09EconomicQualification:
    def __init__(
        self,
        metrics_provider: EconomicMetricsProvider,
        annual_risk_premium_hurdle: float = 0.0670,  # 6.70 p.p. a.a. sobre Selic líquida
        max_allowed_drawdown: float = 0.10,          # 10.0% MaxDD
    ) -> None:
        self._provider = metrics_provider
        self._annual_premium = annual_risk_premium_hurdle
        self._max_dd = max_allowed_drawdown

    @property
    def stage_name(self) -> str:
        return "stage_09_economic_qualification"

    async def execute(self, ctx: CampaignContext) -> StageOutcome:
        m = await self._provider.evaluate_campaign_brl(str(ctx.campaign_id))

        horizon_years = m["horizon_days"] / 252.0
        required_excess = (1.0 + self._annual_premium) ** horizon_years - 1.0

        delta_r_hedged = m["artifact_brl_hedged_return"] - m["tesouro_selic_net_brl_return"]
        delta_r_unhedged = m["artifact_brl_unhedged_return"] - m["tesouro_selic_net_brl_return"]
        max_dd = m["max_drawdown_oos"]

        evidence = {
            "tesouro_selic_net_brl": round(m["tesouro_selic_net_brl_return"], 6),
            "selic_effective_brl": round(m["selic_effective_brl_return"], 6),
            "selic_target_brl": round(m["selic_target_brl_rate"], 6),
            "delta_r_brl_hedged": round(delta_r_hedged, 6),
            "delta_r_brl_unhedged": round(delta_r_unhedged, 6),
            "required_excess_period": round(required_excess, 6),
            "max_drawdown_oos": round(max_dd, 6),
        }

        if max_dd > self._max_dd:
            return StageOutcome(
                next_state=CampaignState.REJECTED_ECONOMIC_HURDLE,
                failure_taxonomy="DRAWDOWN_LIMIT_BREACHED",
                evidence_payload=evidence,
                elapsed_compute_sec=0.0,
            )

        if delta_r_hedged < required_excess:
            return StageOutcome(
                next_state=CampaignState.REJECTED_ECONOMIC_HURDLE,
                failure_taxonomy="BELOW_SELIC_HURDLE",
                evidence_payload=evidence,
                elapsed_compute_sec=0.0,
            )

        return StageOutcome(
            next_state=CampaignState.ECONOMICALLY_QUALIFIED,
            failure_taxonomy="NONE",
            evidence_payload=evidence,
            elapsed_compute_sec=0.0,
        )

```

---

## 6. Fluxo de Inicialização Operacional (`uv`)

```bash
# 1. Inicializar ambiente e instalar dependências determinísticas
uv sync --dev

# 2. Aplicar migrações do catálogo de governança PostgreSQL
uv run alembic upgrade head

# 3. Executar suíte de calibragem Spike-and-Recovery antes da primeira campanha
uv run pytest tests/integration/test_spike_and_recovery_pipeline.py -v

# 4. Iniciar ciclo autônomo priorizado por EVOI
uv run strategy-finder run-queue --config examples/campaign.example.yaml --until-empty

```

---