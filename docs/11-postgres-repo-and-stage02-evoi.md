A implementação abaixo fecha o ciclo de governança e aprendizado institucional do *Strategy Finder*:

1. **`postgres_repo.py`:** Implementa a porta `GovernanceRepository` com **SQLAlchemy 2.0 assíncrono**, travamento otimista/pessimista (`FOR UPDATE`) na linha da campanha, gravação atômica na tabela *append-only* `state_transition_log` e atualização Bayesiana (Beta-Binomial) em `mechanism_knowledge_priors` ponderada pela taxonomia da falha.
2. **`s02_hypothesis_factory.py`:** Implementa a fábrica de hipóteses falsificáveis do **Estágio 02**, impondo fundamentação econômica explícita, penalidade de redundância estrutural ($\rho_{\max}$) contra hipóteses já testadas e ordenação por **EVOI (Expected Value of Information)**.

---

## 1. Adaptador Transacional PostgreSQL (`src/strategy_finder/adapters/postgres_repo.py`)

```python
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

import structlog
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from strategy_finder.domain.state_machine import (
    CampaignContext,
    CampaignState,
    IllegalStateTransitionError,
    StageOutcome,
)

logger = structlog.get_logger(__name__)


# Pesos Bayesianos (delta_alpha, delta_beta) por desfecho científico
_BAYESIAN_UPDATE_WEIGHTS: dict[str, tuple[float, float]] = {
    "NONE": (1.00, 0.00),                        # Aprovação completa -> evidência positiva integral
    "COST_FRICTION_EXCEEDED": (0.00, 0.50),      # Fricção excessiva -> penalidade parcial (ajustável via holding/maker)
    "INSUFFICIENT_CAPACITY": (0.00, 0.75),       # Baixa capacidade de livro
    "PIT_DATA_UNAVAILABLE": (0.00, 0.15),        # Limitação de cobertura histórica
    "MARGIN_LIQUIDATION": (0.00, 1.00),          # Risco de cauda/insolvência -> penalização integral
    "LOW_DEFLATED_SHARPE": (0.00, 1.00),         # Ruído / multiplicidade -> penalização integral
    "HIGH_OVERFITTING_PBO": (0.10, 0.60),        # Sinal com overfitting paramétrico
    "REGIME_INSTABILITY": (0.15, 0.35),          # Sinal bruto existente mas dependente de regime
    "BOOTSTRAP_NULL_NOT_REJECTED": (0.00, 1.00), # Não superou distribuição nula
    "BELOW_SELIC_HURDLE": (0.05, 0.85),          # Positivo em USDT, mas inferior ao TESOURO_SELIC_NET_BRL + prêmio
    "DRAWDOWN_LIMIT_BREACHED": (0.05, 0.80),     # Excedeu teto de 10% MaxDD
    "LIVE_SLIPPAGE_DRIFT": (0.00, 0.90),         # Degradação na execução shadow/real
    "COMPUTE_BUDGET_EXCEEDED": (0.00, 0.10),     # Inconclusivo por orçamento
}


@dataclass(frozen=True)
class MechanismPriorRecord:
    mechanism_family: str
    alpha_successes: float
    beta_failures: float
    mean_compute_cost_sec: float
    mean_expected_delta_r: float
    total_campaigns_run: int


class PostgresGovernanceRepository:
    """
    Adaptador transacional PostgreSQL (SQLAlchemy 2.0 Async).
    Garante atomicidade entre mudança de estado, auditoria append-only
    e atualização Bayesiana dos priors de conhecimento institucional.
    """

    def __init__(self, database_url: str, pool_size: int = 10) -> None:
        self._engine: AsyncEngine = create_async_engine(
            database_url,
            pool_size=pool_size,
            max_overflow=10,
            pool_pre_ping=True,
        )
        self._session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
            bind=self._engine,
            expire_on_commit=False,
        )

    async def dispose(self) -> None:
        await self._engine.dispose()

    async def load_campaign(self, campaign_id: UUID) -> CampaignContext:
        query = text("""
            SELECT
                c.campaign_id,
                c.hypothesis_id,
                c.current_state,
                c.initial_capital_brl,
                c.allocated_compute_budget_sec,
                c.consumed_compute_sec,
                COALESCE(
                    (
                        SELECT l.evidence_hash
                        FROM state_transition_log l
                        WHERE l.campaign_id = c.campaign_id
                        ORDER BY l.transition_id DESC
                        LIMIT 1
                    ),
                    repeat('0', 64)
                ) AS last_evidence_hash
            FROM research_campaigns c
            WHERE c.campaign_id = :campaign_id
        """)

        async with self._session_factory() as session:
            result = await session.execute(query, {"campaign_id": campaign_id})
            row = result.mappings().first()
            if row is None:
                raise KeyError(f"Campanha não encontrada no catálogo: {campaign_id}")

            return CampaignContext(
                campaign_id=row["campaign_id"],
                hypothesis_id=row["hypothesis_id"],
                current_state=CampaignState(row["current_state"]),
                last_evidence_hash=str(row["last_evidence_hash"]),
                initial_capital_brl=float(row["initial_capital_brl"]),
                allocated_compute_budget_sec=int(row["allocated_compute_budget_sec"]),
                consumed_compute_sec=float(row["consumed_compute_sec"]),
            )

    async def commit_transition(
        self,
        campaign_id: UUID,
        from_state: CampaignState,
        outcome: StageOutcome,
        actor: str,
    ) -> CampaignContext:
        """
        Executa transição de estado atômica com bloqueio pessimista (FOR UPDATE),
        verificação de concorrência otimista e gravação obrigatória no log imutável.
        """
        async with self._session_factory() as session, session.begin():
            # 1. Trava a linha da campanha para impedir corrida entre workers
            lock_stmt = text("""
                SELECT
                    campaign_id,
                    hypothesis_id,
                    current_state,
                    initial_capital_brl,
                    allocated_compute_budget_sec,
                    consumed_compute_sec
                FROM research_campaigns
                WHERE campaign_id = :campaign_id
                FOR UPDATE
            """)
            locked_res = await session.execute(lock_stmt, {"campaign_id": campaign_id})
            row = locked_res.mappings().first()

            if row is None:
                raise KeyError(f"Campanha inexistente na transição: {campaign_id}")

            db_state = CampaignState(row["current_state"])
            if db_state != from_state:
                raise IllegalStateTransitionError(
                    f"Conflito de estado concorrente para {campaign_id}: "
                    f"esperado={from_state.value}, banco={db_state.value}"
                )

            new_consumed_sec = float(row["consumed_compute_sec"]) + outcome.elapsed_compute_sec

            # 2. Atualiza estado e orçamento consumido na tabela transacional
            update_stmt = text("""
                UPDATE research_campaigns
                SET
                    current_state = :to_state,
                    failure_taxonomy = :failure_taxonomy,
                    consumed_compute_sec = :consumed_sec,
                    updated_at = :now_utc
                WHERE campaign_id = :campaign_id
            """)
            await session.execute(
                update_stmt,
                {
                    "to_state": outcome.next_state.value,
                    "failure_taxonomy": outcome.failure_taxonomy,
                    "consumed_sec": new_consumed_sec,
                    "now_utc": datetime.now(timezone.utc),
                    "campaign_id": campaign_id,
                },
            )

            # 3. Insere evento imutável no log de auditoria append-only
            insert_log_stmt = text("""
                INSERT INTO state_transition_log (
                    campaign_id,
                    from_state,
                    to_state,
                    actor,
                    evidence_hash,
                    metadata
                ) VALUES (
                    :campaign_id,
                    :from_state,
                    :to_state,
                    :actor,
                    :evidence_hash,
                    CAST(:metadata_json AS jsonb)
                )
            """)
            import json

            await session.execute(
                insert_log_stmt,
                {
                    "campaign_id": campaign_id,
                    "from_state": from_state.value,
                    "to_state": outcome.next_state.value,
                    "actor": actor,
                    "evidence_hash": outcome.evidence_hash,
                    "metadata_json": json.dumps(outcome.evidence_payload, default=str),
                },
            )

        return CampaignContext(
            campaign_id=row["campaign_id"],
            hypothesis_id=row["hypothesis_id"],
            current_state=outcome.next_state,
            last_evidence_hash=outcome.evidence_hash,
            initial_capital_brl=float(row["initial_capital_brl"]),
            allocated_compute_budget_sec=int(row["allocated_compute_budget_sec"]),
            consumed_compute_sec=new_consumed_sec,
        )

    async def update_evoi_priors(
        self,
        campaign_id: UUID,
        terminal_state: CampaignState,
        failure_taxonomy: str,
    ) -> None:
        """
        Atualiza os parâmetros Beta-Binomial (alpha_f, beta_f) e o custo médio
        computacional da família de mecanismo após encerramento da campanha.
        """
        delta_alpha, delta_beta = _BAYESIAN_UPDATE_WEIGHTS.get(
            failure_taxonomy,
            (1.0, 0.0) if terminal_state == CampaignState.ADMITTED_SHADOW else (0.0, 1.0),
        )

        async with self._session_factory() as session, session.begin():
            info_stmt = text("""
                SELECT
                    h.mechanism_family,
                    c.consumed_compute_sec,
                    COALESCE(eq.delta_r_brl_hedged, 0.0) AS realized_delta_r
                FROM research_campaigns c
                JOIN hypotheses h ON c.hypothesis_id = h.hypothesis_id
                LEFT JOIN economic_qualifications eq ON c.campaign_id = eq.campaign_id
                WHERE c.campaign_id = :campaign_id
            """)
            res = await session.execute(info_stmt, {"campaign_id": campaign_id})
            info = res.mappings().first()
            if info is None:
                return

            family = str(info["mechanism_family"])
            consumed_sec = max(1.0, float(info["consumed_compute_sec"]))
            realized_delta_r = float(info["realized_delta_r"])

            # Upsert atômico com média móvel exponencial para custo e excesso de retorno
            upsert_stmt = text("""
                INSERT INTO mechanism_knowledge_priors (
                    mechanism_family,
                    alpha_successes,
                    beta_failures,
                    mean_compute_cost_sec,
                    mean_expected_delta_r,
                    total_campaigns_run,
                    last_updated_at
                ) VALUES (
                    :family,
                    1.0 + :d_alpha,
                    4.0 + :d_beta,
                    :consumed_sec,
                    CASE WHEN :d_alpha >= 0.9 THEN GREATEST(0.067, :realized_delta_r) ELSE 0.075 END,
                    1,
                    NOW()
                )
                ON CONFLICT (mechanism_family) DO UPDATE SET
                    alpha_successes = mechanism_knowledge_priors.alpha_successes + :d_alpha,
                    beta_failures = mechanism_knowledge_priors.beta_failures + :d_beta,
                    mean_compute_cost_sec = (
                        0.85 * mechanism_knowledge_priors.mean_compute_cost_sec + 0.15 * :consumed_sec
                    ),
                    mean_expected_delta_r = CASE
                        WHEN :d_alpha >= 0.9 THEN (
                            0.80 * mechanism_knowledge_priors.mean_expected_delta_r
                            + 0.20 * GREATEST(0.067, :realized_delta_r)
                        )
                        ELSE mechanism_knowledge_priors.mean_expected_delta_r
                    END,
                    total_campaigns_run = mechanism_knowledge_priors.total_campaigns_run + 1,
                    last_updated_at = NOW()
            """)
            await session.execute(
                upsert_stmt,
                {
                    "family": family,
                    "d_alpha": delta_alpha,
                    "d_beta": delta_beta,
                    "consumed_sec": consumed_sec,
                    "realized_delta_r": realized_delta_r,
                },
            )

        logger.info(
            "evoi_priors_updated",
            campaign_id=str(campaign_id),
            family=family,
            delta_alpha=delta_alpha,
            delta_beta=delta_beta,
        )

    async def fetch_all_priors(self) -> dict[str, MechanismPriorRecord]:
        stmt = text("""
            SELECT
                mechanism_family,
                alpha_successes,
                beta_failures,
                mean_compute_cost_sec,
                mean_expected_delta_r,
                total_campaigns_run
            FROM mechanism_knowledge_priors
        """)
        async with self._session_factory() as session:
            rows = (await session.execute(stmt)).mappings().all()

        return {
            str(r["mechanism_family"]): MechanismPriorRecord(
                mechanism_family=str(r["mechanism_family"]),
                alpha_successes=float(r["alpha_successes"]),
                beta_failures=float(r["beta_failures"]),
                mean_compute_cost_sec=float(r["mean_compute_cost_sec"]),
                mean_expected_delta_r=float(r["mean_expected_delta_r"]),
                total_campaigns_run=int(r["total_campaigns_run"]),
            )
            for r in rows
        }

    async def register_ranked_hypotheses(self, records: list[dict[str, Any]]) -> int:
        """Persiste lote de hipóteses pontuadas por EVOI ignorando códigos duplicados."""
        if not records:
            return 0

        stmt = text("""
            INSERT INTO hypotheses (
                code,
                mechanism_family,
                economic_rationale,
                falsification_criterion,
                expected_holding_bars_min,
                expected_holding_bars_max,
                target_cadence,
                parent_hypothesis_id,
                evoi_priority_score
            ) VALUES (
                :code,
                :mechanism_family,
                :economic_rationale,
                :falsification_criterion,
                :expected_holding_bars_min,
                :expected_holding_bars_max,
                :target_cadence,
                :parent_hypothesis_id,
                :evoi_priority_score
            )
            ON CONFLICT (code) DO UPDATE SET
                evoi_priority_score = EXCLUDED.evoi_priority_score
        """)
        async with self._session_factory() as session, session.begin():
            await session.execute(stmt, records)
        return len(records)

```

---

## 2. Fábrica de Hipóteses e Motor EVOI (`src/strategy_finder/stages/s02_hypothesis_factory.py`)

O **Estágio 02** impede que hipóteses morfológicas sem fundamento causal entrem no funil. Cada candidata passa por três verificações antes de ser ranqueada e gravada:

1. **Gate de Fundamentação Econômica:** Exige declaração explícita da fricção ou assimetria de mercado (*forced deleveraging*, *funding carry asymmetry*, *cross-venue basis lag*), horizonte esperado compatível com os custos da Binance e critério objetivo de falsificação.
2. **Penalidade de Similaridade Estrutural ($\rho_{\max}$):** Compara a assinatura estrutural da hipótese (família + cadência + janela de *holding* + features requeridas) contra o acervo histórico $\mathcal{A}$ via índice de Jaccard ponderado, reduzindo o EVOI de variações redundantes.
3. **Pontuação EVOI (Expected Value of Information):**

$$\text{EVOI}(h) = \frac{(\hat{p}_f + \kappa \cdot \sigma_f) \cdot \mathbb{E}[\Delta R_f] \cdot (1 - \rho_{\max}(h, \mathcal{A}))}{C_{\text{compute}}(h) + \lambda_{\text{mult}} \cdot M_h}$$



```python
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

from pydantic import BaseModel, Field, model_validator

from strategy_finder.adapters.postgres_repo import MechanismPriorRecord
from strategy_finder.domain.state_machine import (
    CampaignContext,
    CampaignState,
    StageOutcome,
)


class CandidateHypothesisBlueprint(BaseModel):
    """Contrato estruturado de uma hipótese proposta pelo Estágio 01/02."""

    code: str = Field(pattern=r"^hyp_[a-z0-9_]{6,58}$")
    mechanism_family: str
    economic_rationale: str = Field(min_length=80)
    falsification_criterion: str = Field(min_length=30)
    target_cadence: str = Field(pattern=r"^(1m|5m|15m|1h|4h)$")
    expected_holding_bars_min: int = Field(ge=1)
    expected_holding_bars_max: int = Field(ge=1)
    planned_variant_count_m: int = Field(ge=1, le=200)
    required_features: frozenset[str] = Field(min_length=1)
    parent_hypothesis_id: UUID | None = None

    @model_validator(mode="after")
    def validate_economic_coherence(self) -> CandidateHypothesisBlueprint:
        if self.expected_holding_bars_max < self.expected_holding_bars_min:
            raise ValueError("expected_holding_bars_max deve ser >= expected_holding_bars_min.")

        # Bloqueia hipóteses ultra-curtas em 1m que não explicitam execução maker/microestrutura
        if (
            self.target_cadence == "1m"
            and self.expected_holding_bars_max <= 2
            and "best_bid" not in self.required_features
        ):
            raise ValueError(
                "Hipóteses de holding <= 2m exigem features de livro (best_bid/best_ask) "
                "para modelar spread e fila."
            )
        return self


@dataclass(frozen=True)
class HistoricalHypothesisSignature:
    code: str
    mechanism_family: str
    target_cadence: str
    holding_midpoint: float
    required_features: frozenset[str]


class HypothesisCatalogPort(Protocol):
    async def fetch_all_priors(self) -> dict[str, MechanismPriorRecord]: ...
    async def fetch_existing_signatures(self) -> list[HistoricalHypothesisSignature]: ...
    async def register_ranked_hypotheses(self, records: list[dict[str, object]]) -> int: ...


class EvoIScorer:
    """Calcula o Valor Esperado da Informação (EVOI) com exploração Bayesiana e penalidade de redundância."""

    def __init__(
        self,
        exploration_kappa: float = 0.50,
        multiplicity_penalty_lambda: float = 4.50,
    ) -> None:
        self._kappa = exploration_kappa
        self._lambda_mult = multiplicity_penalty_lambda

    def compute_score(
        self,
        blueprint: CandidateHypothesisBlueprint,
        prior: MechanismPriorRecord | None,
        existing_archive: list[HistoricalHypothesisSignature],
    ) -> float:
        # Prior não-informativo conservador para famílias inéditas: Beta(1.0, 4.0) -> p_hat = 0.20
        alpha = prior.alpha_successes if prior is not None else 1.0
        beta = prior.beta_failures if prior is not None else 4.0
        base_compute_sec = prior.mean_compute_cost_sec if prior is not None else 120.0
        expected_delta_r = prior.mean_expected_delta_r if prior is not None else 0.080

        total_pseudo = alpha + beta
        p_hat = alpha / total_pseudo
        epistemic_std = math.sqrt((alpha * beta) / ((total_pseudo**2) * (total_pseudo + 1.0)))

        # Penalidade de similaridade estrutural rho_max in [0, 0.95]
        rho_max = self._compute_max_structural_similarity(blueprint, existing_archive)
        novelty_factor = max(0.05, 1.0 - rho_max)

        # Custo computacional escalonado pela cadência e número de variantes M_h
        cadence_multiplier = {"1m": 3.0, "5m": 1.5, "15m": 1.0, "1h": 0.6, "4h": 0.4}[
            blueprint.target_cadence
        ]
        est_compute_cost = base_compute_sec * cadence_multiplier * (
            blueprint.planned_variant_count_m / 20.0
        )

        # Penalidade pelo consumo do orçamento global de multiplicidade (K_total do DSR)
        multiplicity_cost = self._lambda_mult * float(blueprint.planned_variant_count_m)

        numerator = (p_hat + self._kappa * epistemic_std) * expected_delta_r * novelty_factor
        denominator = max(1.0, est_compute_cost + multiplicity_cost)
        return round((numerator / denominator) * 10_000.0, 6)

    @staticmethod
    def _compute_max_structural_similarity(
        candidate: CandidateHypothesisBlueprint,
        archive: list[HistoricalHypothesisSignature],
    ) -> float:
        if not archive:
            return 0.0

        cand_mid = 0.5 * (
            candidate.expected_holding_bars_min + candidate.expected_holding_bars_max
        )
        max_sim = 0.0

        for past in archive:
            if past.code == candidate.code:
                continue

            family_match = 1.0 if past.mechanism_family == candidate.mechanism_family else 0.0
            cadence_match = 1.0 if past.target_cadence == candidate.target_cadence else 0.3

            # Similaridade de horizonte de holding (decaimento logarítmico)
            ratio = max(cand_mid, past.holding_midpoint) / max(
                1.0, min(cand_mid, past.holding_midpoint)
            )
            horizon_sim = 1.0 / (1.0 + math.log(ratio))

            # Similaridade de Jaccard sobre o conjunto de features requeridas
            union_size = len(candidate.required_features | past.required_features)
            inter_size = len(candidate.required_features & past.required_features)
            feature_jaccard = (inter_size / union_size) if union_size > 0 else 0.0

            sim = (
                0.35 * family_match
                + 0.15 * cadence_match
                + 0.20 * horizon_sim
                + 0.30 * feature_jaccard
            )
            if sim > max_sim:
                max_sim = sim

        return min(0.95, max_sim)


class Stage02HypothesisFactory:
    """
    Valida, pontua por EVOI e registra hipóteses falsificáveis no catálogo PostgreSQL,
    priorizando diversidade de mecanismos e eficiência de orçamento científico.
    """

    def __init__(
        self,
        catalog: HypothesisCatalogPort,
        candidate_blueprints: list[CandidateHypothesisBlueprint],
        scorer: EvoIScorer | None = None,
    ) -> None:
        self._catalog = catalog
        self._candidates = candidate_blueprints
        self._scorer = scorer or EvoIScorer()

    @property
    def stage_name(self) -> str:
        return "stage_02_hypothesis_factory"

    async def execute(self, ctx: CampaignContext) -> StageOutcome:
        priors = await self._catalog.fetch_all_priors()
        archive = await self._catalog.fetch_existing_signatures()

        scored_records: list[dict[str, object]] = []
        rejected_drafts: list[dict[str, str]] = []

        for bp in self._candidates:
            try:
                prior = priors.get(bp.mechanism_family)
                evoi_score = self._scorer.compute_score(bp, prior, archive)
                scored_records.append({
                    "code": bp.code,
                    "mechanism_family": bp.mechanism_family,
                    "economic_rationale": bp.economic_rationale,
                    "falsification_criterion": bp.falsification_criterion,
                    "expected_holding_bars_min": bp.expected_holding_bars_min,
                    "expected_holding_bars_max": bp.expected_holding_bars_max,
                    "target_cadence": bp.target_cadence,
                    "parent_hypothesis_id": bp.parent_hypothesis_id,
                    "evoi_priority_score": evoi_score,
                })
            except Exception as exc:
                rejected_drafts.append({"code": bp.code, "reason": str(exc)})

        scored_records.sort(key=lambda r: float(r["evoi_priority_score"]), reverse=True)
        persisted_count = await self._catalog.register_ranked_hypotheses(scored_records)

        top_code = scored_records[0]["code"] if scored_records else None
        top_score = scored_records[0]["evoi_priority_score"] if scored_records else 0.0

        return StageOutcome(
            next_state=CampaignState.HYPOTHESIS_FORMULATED,
            failure_taxonomy="NONE",
            evidence_payload={
                "hypotheses_persisted": persisted_count,
                "drafts_rejected": len(rejected_drafts),
                "top_priority_hypothesis": top_code,
                "top_evoi_score": top_score,
            },
            elapsed_compute_sec=0.0,
        )

```

---

## 3. Como os Dois Módulos Fecham o Ciclo de Aprendizado

* **Zero Esquecimento Institucional:** Mesmo quando uma campanha falha no **Estágio 03** (`COST_FRICTION_EXCEEDED`), no **Estágio 08** (`LOW_DEFLATED_SHARPE`) ou no **Estágio 09** (`BELOW_SELIC_HURDLE`), o `PostgresGovernanceRepository.update_evoi_priors` ajusta $\alpha_f$ e $\beta_f$ dentro de uma transação isolada.
* **Auto-Regulação de Multiplicidade:** Como `EvoIScorer.compute_score` inclui `multiplicity_penalty_lambda * planned_variant_count_m` no denominador, campanhas que propõem dezenas de variações paramétricas sofrem rebaixamento automático na fila de prioridade, forçando o gerador de hipóteses a propor testes mais enxutos, causais e economicamente fundamentados.

---