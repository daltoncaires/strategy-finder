O catálogo de governança em **PostgreSQL** atua como a única fonte de verdade (*Single Source of Truth*) para o ciclo de vida científico do *Strategy Finder*. Para impedir mutações retroativas (*p-hacking* pós-fato ou adulteração de histórico), o esquema combina **tabelas de estado transacional** com **logs de auditoria *append-only*** protegidos por gatilhos e restrições de integridade referencial.

---

## 1. Esquema Relacional Completo (PostgreSQL 16+ DDL)

```sql
-- ============================================================================
-- EXTENSÕES E TIPOS ENUMERADOS (DOMÍNIOS DETERMINÍSTICOS)
-- ============================================================================
CREATE EXTENSION IF NOT EXISTS "pgcrypto";

CREATE TYPE mechanism_family_enum AS ENUM (
    'FUNDING_IMBALANCE',
    'LIQUIDATION_CASCADE',
    'BASIS_CONVERGENCE',
    'OPEN_INTEREST_DIVERGENCE',
    'VOLATILITY_REGIME_SHIFT',
    'CROSS_SECTIONAL_MOMENTUM',
    'ORDERBOOK_IMBALANCE'
);
CREATE TYPE campaign_state_enum AS ENUM (
    '01_INTELLIGENCE_DRAFT',
    '02_HYPOTHESIS_FORMULATED',
    '03_FEASIBILITY_PASSED',
    '04_CAMPAIGN_DESIGNED',
    '05_PIT_DATA_LOCKED',
    '06_COMPILED_DAG',
    '07_SIMULATION_COMPLETED',
    '08_STATISTICALLY_VALIDATED',
    '09_ECONOMICALLY_QUALIFIED',
    '10_ADMITTED_SHADOW',
    '10_ADMITTED_PRODUCTION',
    'REJECTED_FEASIBILITY',
    'REJECTED_DATA_INADMISSIBLE',
    'REJECTED_INSOLVENCY',
    'REJECTED_STATISTICAL',
    'REJECTED_ECONOMIC_HURDLE',
    'INCONCLUSIVE_POWER_DEFICIT',
    'RETIRED_DRIFT_HALTED'
);

CREATE TYPE failure_taxonomy_enum AS ENUM (
    'NONE',
    'COST_FRICTION_EXCEEDED',
    'INSUFFICIENT_CAPACITY',
    'PIT_DATA_UNAVAILABLE',
    'MARGIN_LIQUIDATION',
    'LOW_DEFLATED_SHARPE',
    'HIGH_OVERFITTING_PBO',
    'REGIME_INSTABILITY',
    'BOOTSTRAP_NULL_NOT_REJECTED',
    'BELOW_SELIC_HURDLE',
    'DRAWDOWN_LIMIT_BREACHED',
    'LIVE_SLIPPAGE_DRIFT',
    'COMPUTE_BUDGET_EXCEEDED',
    'PARITY_VERIFICATION_FAILED',
    'EXECUTION_FRAGILITY'
);

-- ============================================================================
-- 1. ESTÁGIO 01 & 02: INTELIGÊNCIA ECONÔMICA E FÁBRICA DE HIPÓTESES
-- ============================================================================
CREATE TABLE hypotheses (
    hypothesis_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    code VARCHAR(64) NOT NULL UNIQUE,
    mechanism_family mechanism_family_enum NOT NULL,
    economic_rationale TEXT NOT NULL CHECK (char_length(economic_rationale) >= 80),
    falsification_criterion TEXT NOT NULL,
    expected_holding_bars_min INTEGER NOT NULL CHECK (expected_holding_bars_min >= 1),
    expected_holding_bars_max INTEGER NOT NULL CHECK (expected_holding_bars_max >= expected_holding_bars_min),
    target_cadence VARCHAR(10) NOT NULL CHECK (target_cadence IN ('1m', '5m', '15m', '1h', '4h')),
    parent_hypothesis_id UUID REFERENCES hypotheses(hypothesis_id),
    evoi_priority_score NUMERIC(10, 6) NOT NULL DEFAULT 0.0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_hypotheses_family ON hypotheses(mechanism_family);
CREATE INDEX idx_hypotheses_evoi ON hypotheses(evoi_priority_score DESC);

-- ============================================================================
-- 2. ESTÁGIO 05: REGISTRO IMUTÁVEL DE SNAPSHOTS POINT-IN-TIME (PARQUET)
-- ============================================================================
CREATE TABLE pit_dataset_snapshots (
    snapshot_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    exchange VARCHAR(32) NOT NULL DEFAULT 'BINANCE_USDM',
    cadence VARCHAR(10) NOT NULL,
    window_start_utc TIMESTAMPTZ NOT NULL,
    window_end_utc TIMESTAMPTZ NOT NULL,
    universe_symbols TEXT[] NOT NULL CHECK (cardinality(universe_symbols) >= 1),
    parquet_merkle_root CHAR(64) NOT NULL UNIQUE,
    selic_benchmark_hash CHAR(64) NOT NULL,
    spike_recovery_calib_hash CHAR(64) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT chk_window_order CHECK (window_end_utc > window_start_utc)
);

-- ============================================================================
-- 3. ESTÁGIO 03, 04 & 06: CAMPANHAS CIENTÍFICAS E ORÇAMENTO
-- ============================================================================
CREATE TABLE research_campaigns (
    campaign_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    hypothesis_id UUID NOT NULL REFERENCES hypotheses(hypothesis_id),
    snapshot_id UUID REFERENCES pit_dataset_snapshots(snapshot_id),
    current_state campaign_state_enum NOT NULL DEFAULT '02_HYPOTHESIS_FORMULATED',
    failure_taxonomy failure_taxonomy_enum NOT NULL DEFAULT 'NONE',
    initial_capital_brl NUMERIC(18, 2) NOT NULL CHECK (initial_capital_brl >= 5000.00),
    allocated_compute_budget_sec INTEGER NOT NULL CHECK (allocated_compute_budget_sec > 0),
    consumed_compute_sec NUMERIC(12, 3) NOT NULL DEFAULT 0.0,
    variant_count_m INTEGER NOT NULL CHECK (variant_count_m BETWEEN 1 AND 500),
    declarative_dag_yaml TEXT,
    declarative_dag_sha256 CHAR(64),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT chk_dag_integrity CHECK (
        (declarative_dag_yaml IS NULL AND declarative_dag_sha256 IS NULL) OR
        (declarative_dag_yaml IS NOT NULL AND declarative_dag_sha256 IS NOT NULL)
    )
);

CREATE INDEX idx_campaigns_state ON research_campaigns(current_state);
CREATE INDEX idx_campaigns_hypothesis ON research_campaigns(hypothesis_id);

-- ============================================================================
-- 4. ESTÁGIO 07: RESULTADOS DA SIMULAÇÃO CONTÁBIL (USDT)
-- ============================================================================
CREATE TABLE simulation_runs (
    sim_run_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    campaign_id UUID NOT NULL REFERENCES research_campaigns(campaign_id),
    variant_index INTEGER NOT NULL CHECK (variant_index >= 0),
    variant_params JSONB NOT NULL,
    total_trades INTEGER NOT NULL CHECK (total_trades >= 0),
    gross_pnl_usdt NUMERIC(18, 6) NOT NULL,
    total_fees_usdt NUMERIC(18, 6) NOT NULL CHECK (total_fees_usdt >= 0),
    net_funding_usdt NUMERIC(18, 6) NOT NULL,
    net_pnl_usdt NUMERIC(18, 6) NOT NULL,
    liquidation_occurred BOOLEAN NOT NULL DEFAULT FALSE,
    max_margin_utilization NUMERIC(6, 4) NOT NULL,
    sharpe_raw_is NUMERIC(8, 4) NOT NULL,
    returns_parquet_uri TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (campaign_id, variant_index)
);

-- ============================================================================
-- 5. ESTÁGIO 08: AUDITORIA DE VALIDAÇÃO ESTATÍSTICA
-- ============================================================================
CREATE TABLE statistical_validations (
    validation_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    campaign_id UUID NOT NULL UNIQUE REFERENCES research_campaigns(campaign_id),
    selected_variant_index INTEGER NOT NULL,
    k_effective_trials NUMERIC(10, 4) NOT NULL CHECK (k_effective_trials >= 1.0),
    k_historical_trials INTEGER NOT NULL CHECK (k_historical_trials >= 0),
    deflated_sharpe_ratio NUMERIC(6, 5) NOT NULL CHECK (deflated_sharpe_ratio BETWEEN 0.0 AND 1.0),
    pbo_probability NUMERIC(6, 5) NOT NULL CHECK (pbo_probability BETWEEN 0.0 AND 1.0),
    median_oos_sharpe NUMERIC(8, 4) NOT NULL,
    bootstrap_pvalue NUMERIC(8, 6) NOT NULL CHECK (bootstrap_pvalue BETWEEN 0.0 AND 1.0),
    skewness NUMERIC(8, 4) NOT NULL,
    kurtosis NUMERIC(8, 4) NOT NULL,
    passed_gate_08 BOOLEAN NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT chk_gate_08_invariants CHECK (
        NOT passed_gate_08 OR (
            deflated_sharpe_ratio >= 0.95 AND
            pbo_probability <= 0.20 AND
            median_oos_sharpe >= 0.80 AND
            bootstrap_pvalue < 0.01
        )
    )
);

-- ============================================================================
-- 6. ESTÁGIO 09: QUALIFICAÇÃO ECONÔMICA EM BRL vs. TESOURO SELIC
-- ============================================================================
CREATE TABLE economic_qualifications (
    qualification_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    campaign_id UUID NOT NULL UNIQUE REFERENCES research_campaigns(campaign_id),
    tesouro_selic_net_brl_return NUMERIC(10, 6) NOT NULL,
    selic_effective_brl_return NUMERIC(10, 6) NOT NULL,
    selic_target_brl_rate NUMERIC(10, 6) NOT NULL,
    artifact_brl_unhedged_return NUMERIC(10, 6) NOT NULL,
    artifact_brl_hedged_return NUMERIC(10, 6) NOT NULL,
    delta_r_brl_unhedged NUMERIC(10, 6) NOT NULL,
    delta_r_brl_hedged NUMERIC(10, 6) NOT NULL,
    required_risk_premium_period NUMERIC(10, 6) NOT NULL,
    max_drawdown_oos NUMERIC(6, 5) NOT NULL CHECK (max_drawdown_oos >= 0.0),
    passed_gate_09 BOOLEAN NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT chk_gate_09_invariants CHECK (
        NOT passed_gate_09 OR (
            delta_r_brl_hedged >= required_risk_premium_period AND
            max_drawdown_oos <= 0.10
        )
    )
);

-- ============================================================================
-- 7. ESTÁGIO 10: ARTEFATOS ADMITIDOS (MANIFESTO PARA O TRADER BOT)
-- ============================================================================
CREATE TABLE admitted_strategies (
    artifact_id VARCHAR(80) PRIMARY KEY,
    campaign_id UUID NOT NULL UNIQUE REFERENCES research_campaigns(campaign_id),
    manifest_yaml TEXT NOT NULL,
    manifest_sha256 CHAR(64) NOT NULL UNIQUE,
    ssh_signature_blob TEXT NOT NULL,
    deployment_stage VARCHAR(24) NOT NULL CHECK (deployment_stage IN ('SHADOW_INCUBATION', 'PRODUCTION', 'RETIRED')),
    allocated_capital_brl NUMERIC(18, 2) NOT NULL DEFAULT 0.0,
    promoted_to_prod_at TIMESTAMPTZ,
    retired_at TIMESTAMPTZ,
    retirement_reason TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- ============================================================================
-- 8. LOG IMUTÁVEL DE TRANSIÇÕES DA MÁQUINA DE ESTADOS (APPEND-ONLY)
-- ============================================================================
CREATE TABLE state_transition_log (
    transition_id BIGSERIAL PRIMARY KEY,
    campaign_id UUID NOT NULL REFERENCES research_campaigns(campaign_id),
    from_state campaign_state_enum NOT NULL,
    to_state campaign_state_enum NOT NULL,
    actor VARCHAR(64) NOT NULL,
    evidence_hash CHAR(64) NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    transitioned_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_transition_log_campaign ON state_transition_log(campaign_id, transitioned_at);

-- Proteção contra UPDATE ou DELETE no log de auditoria
CREATE OR REPLACE FUNCTION forbid_audit_mutation() RETURNS TRIGGER AS $$
BEGIN
    RAISE EXCEPTION 'Audit logs are strictly append-only; UPDATE and DELETE are forbidden.';
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trg_immutable_state_log
BEFORE UPDATE OR DELETE ON state_transition_log
FOR EACH ROW EXECUTE FUNCTION forbid_audit_mutation();

-- ============================================================================
-- 9. CONHECIMENTO INSTITUCIONAL E PARÂMETROS BAYESIANOS (EVOI)
-- ============================================================================
CREATE TABLE mechanism_knowledge_priors (
    mechanism_family mechanism_family_enum PRIMARY KEY,
    alpha_successes NUMERIC(10, 4) NOT NULL DEFAULT 1.0,
    beta_failures NUMERIC(10, 4) NOT NULL DEFAULT 4.0,
    mean_compute_cost_sec NUMERIC(12, 3) NOT NULL DEFAULT 120.0,
    mean_expected_delta_r NUMERIC(10, 6) NOT NULL DEFAULT 0.075,
    total_campaigns_run INTEGER NOT NULL DEFAULT 0,
    last_updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

```

---

## 2. Máquina de Estados Determinística (Orquestração dos 10 Estágios)

A máquina de estados opera sob o princípio **Fail-Closed e Idempotente**: nenhuma campanha avança sem persistir o hash da evidência do estágio anterior, e qualquer falha ou violação de invariante transiciona imediatamente para um estado terminal de rejeição taxonómica.

### A. Diagrama de Transições e Estados Terminais

```text
[01_INTELLIGENCE_DRAFT]
       │ (Gate 02: Tese econômica + critério falsificável válidos)
       ▼
[02_HYPOTHESIS_FORMULATED] ──► (Falha custo/capacidade) ──► [REJECTED_FEASIBILITY]
       │ (Gate 03: Break-even > 2x fricção + minNotional OK)
       ▼
[03_FEASIBILITY_PASSED]
       │ (Gate 04: Estimando, orçamento e M variantes definidos)
       ▼
[04_CAMPAIGN_DESIGNED] ──────► (Dados PiT ausentes) ─────► [REJECTED_DATA_INADMISSIBLE]
       │ (Gate 05: Snapshot Parquet selado com Merkle Root)
       ▼
[05_PIT_DATA_LOCKED]
       │ (Gate 06: DAG acíclico compilado + Golden Vectors)
       ▼
[06_COMPILED_DAG] ───────────► (Margin <= MM_t) ──────────► [REJECTED_INSOLVENCY]
       │ (Gate 07: Simulação USDT sem liquidação)
       ▼
[07_SIMULATION_COMPLETED] ───► (DSR/PBO/Bootstrap falham) ► [REJECTED_STATISTICAL]
       │ (Gate 08: DSR >= 0.95, PBO <= 0.20, p < 0.01)
       ▼
[08_STATISTICALLY_VALIDATED] ► (ΔR_Hedged < Hurdle ou DD>10%)► [REJECTED_ECONOMIC_HURDLE]
       │ (Gate 09: Supera TESOURO_SELIC_NET_BRL + 6.70 p.p.)
       ▼
[09_ECONOMICALLY_QUALIFIED]
       │ (Gate 10: Assinatura SSH + emissão do Manifesto)
       ▼
[10_ADMITTED_SHADOW] ────────► (Divergência slippage > 2.5 bps) ► [RETIRED_DRIFT_HALTED]
       │ (Incubação live OK + ratificação de capital)
       ▼
[10_ADMITTED_PRODUCTION] ────► (Disparo CUSUM / MaxDD) ────► [RETIRED_DRIFT_HALTED]

```

### B. Regras de Execução e Idempotência do Orquestrador

1. **Transição Atômica Única:** Toda mudança de estado ocorre dentro de uma única transação PostgreSQL (`BEGIN ... COMMIT`) que atualiza `research_campaigns.current_state` e insere uma linha correspondente em `state_transition_log`. Se a gravação do log falhar, a transição sofre *rollback* completo.
2. **Chave de Idempotência Determinística:** Cada estágio recebe como entrada o `campaign_id` e o `evidence_hash` do estado anterior. Se um *worker* reiniciar após queda de energia, ele consulta `current_state` e retoma exatamente do estágio pendente sem duplicar simulações nem inflacionar o contador de tentativas $K_{\text{histórico}}$.
3. **Separação de Autoridade (Autonomia vs. Ratificação Humana):**
* Transições de `01` até `10_ADMITTED_SHADOW` e todas as transições para `REJECTED_*` ou `RETIRED_DRIFT_HALTED` são executadas **100% autonomamente** pelo *Strategy Finder*.
* Apenas a promoção `10_ADMITTED_SHADOW` $\rightarrow$ `10_ADMITTED_PRODUCTION` exige assinatura criptográfica humana (`ssh-keygen -Y sign`) vinculando o `manifest_sha256` ao limite de capital `allocated_capital_brl`.



---

## 3. Ciclo de Retroalimentação e Priorização por Valor Esperado da Informação (EVOI)

Em vez de explorar hipóteses em fila FIFO ou força bruta, o Estágio 10 alimenta uma fila de prioridade orientada por **EVOI (Expected Value of Information)**, equilibrando **exploração** (*exploitation* de mecanismos promissores) e **investigação** (*exploration* de mecanismos pouco testados) enquanto penaliza redundância.

### A. Formulação Matemática do Índice de Prioridade ($\text{EVOI}_h$)

Para cada hipótese candidata $h$ pertencente à família de mecanismo $f$, o motor estima a probabilidade posterior de aprovação completa (chegar ao Estágio 10) usando um modelo conjugado **Beta-Binomial** armazenado em `mechanism_knowledge_priors`:

$$\hat{p}_f = \frac{\alpha_f}{\alpha_f + \beta_f}$$

Para incorporar a **incerteza epistêmica** (bônus de exploração para famílias pouco investigadas, análogo ao *Upper Confidence Bound*), calcula-se o desvio-padrão posterior da distribuição Beta:

$$\sigma_f = \sqrt{\frac{\alpha_f \beta_f}{(\alpha_f + \beta_f)^2 (\alpha_f + \beta_f + 1)}}$$

A utilidade esperada líquida de investigar a hipótese $h$ antes de gastar orçamento computacional e orçamento de multiplicidade estatística ($K_{\text{total}}$) é:

$$\text{EVOI}(h) = \frac{\left(\hat{p}_f + \kappa \cdot \sigma_f\right) \cdot \mathbb{E}[\Delta R_f] \cdot \left(1 - \rho_{\max}(h, \mathcal{A})\right)}{C_{\text{compute}}(h) + \lambda_{\text{mult}} \cdot M_h}$$

Onde:

* $\kappa \approx 0{,}5$: peso de exploração para famílias com poucas amostras.
* $\mathbb{E}[\Delta R_f]$: excesso de retorno anualizado médio esperado sobre o `TESOURO_SELIC_NET_BRL` para aquela família.
* $\rho_{\max}(h, \mathcal{A}) \in [0, 1]$: máxima similaridade estrutural (distância de grafo no DAG ou correlação esperada de sinais) entre a hipótese $h$ e estratégias já admitidas ou recentemente rejeitadas no conjunto $\mathcal{A}$ (evita testar 20 variações quase idênticas do mesmo indicador).
* $C_{\text{compute}}(h)$: custo computacional estimado (em segundos-núcleo normalizados) com base em `variant_count_m` e na cadência dos dados.
* $\lambda_{\text{mult}} \cdot M_h$: **custo de oportunidade estatística** — penaliza campanhas com excesso de variantes ($M_h$), pois cada variante adicional aumenta $\text{SR}_0$ e torna o *Deflated Sharpe Ratio* mais difícil de atingir para todas as hipóteses futuras.

### B. Regra de Atualização Bayesiana Pós-Campanha (Estágio 10)

Ao término de cada campanha (seja por aprovação no Estágio 10 ou por rejeição em qualquer gate), o orquestrador atualiza a tabela `mechanism_knowledge_priors` com pesos diferenciados conforme a **taxonomia da falha**:

| Desfecho da Campanha | Atualização em $\alpha_f$ (Evidência Positiva) | Atualização em $\beta_f$ (Evidência Negativa) | Ação Geradora no Estágio 02 (*Hypothesis Factory*) |
| --- | --- | --- | --- |
| **Aprovada (`10_ADMITTED_SHADOW`)** | $+1{,}00$ | $+0{,}00$ | Gera hipóteses derivadas testando portabilidade em ativos Tier 2 ou cadências adjacentes. |
| **Rejeitada por Viabilidade (`COST_FRICTION_EXCEEDED`)** | $+0{,}00$ | $+0{,}50$ | Penaliza parcialmente; instrui o gerador a propor variantes com *holding* mais longo ou ordens estritamente *maker*. |
| **Rejeitada por Regime (`REGIME_INSTABILITY` / `HIGH_OVERFITTING_PBO` com `DSR > 0.85`)** | $+0{,}15$ | $+0{,}35$ | Reconhece presença de sinal bruto instável; gera hipótese filha adicionando filtro de regime (ex.: *ATR regime* ou *liquidity depth gate*). |
| **Rejeitada por Ruído (`LOW_DEFLATED_SHARPE` / `BOOTSTRAP_NULL`)** | $+0{,}00$ | $+1{,}00$ | Penalização integral; reduz prioridade da família e bloqueia variações paramétricas próximas. |
| **Inconclusiva (`INCONCLUSIVE_POWER_DEFICIT`)** | $+0{,}00$ | $+0{,}10$ | Coloca em espera até que o histórico *Point-in-Time* acumule mais amostras ou o universo líquido expanda. |

Essa atualização fecha o ciclo científico: o sistema aprende continuamente quais mecanismos econômicos sobrevivem aos custos reais da Binance e ao *hurdle* do Tesouro Selic, reduzindo o custo por conclusão válida a cada iteração.

---
## 4. Bootstrap Operacional: do Zero à Primeira Campanha

A ordem de execução não é arbitrária: `research_campaigns.hypothesis_id` é `NOT NULL`, mas a hipótese só nasce no Estágio 02. A solução adotada é rodar o Estágio 02 **antes** de criar a campanha, e então pinar a campanha na hipótese já persistida.

```text
init-db → calibrate --register → discover-hypotheses → create-campaign → run-campaign
```

1. **`calibrate --register`** executa a suíte Spike-and-Recovery e grava `calibration_registry(calibration_hash, overall_passed, report)`. Sem esse registro, o Estágio 05 falha fechado.
2. **`discover-hypotheses`** roda `Stage01EconomicIntelligence` → `Stage02HypothesisFactory.run_and_persist`, que grava as hipóteses ranqueadas por EVOI em `hypotheses` (`hypothesis_code`, `mechanism_family`, `economic_rationale`, `falsification_criterion`, `evoi_priority_score`).
3. **`create-campaign --hypothesis-code ...`** resolve o `hypothesis_id` pelo código e insere a linha em `research_campaigns` em `02_HYPOTHESIS_FORMULATED`, com `initial_capital_brl` (≥ 5000) e `allocated_compute_budget_sec` (> 0). Código inexistente levanta `KeyError` — não há campanha órfã.
4. **`run-campaign`** retoma a campanha pelo UUID e executa os estágios a partir do estado atual. `run-queue` percorre `list_runnable_campaigns(limit)`, que exclui estados terminais, para retomar várias campanhas em sequência.

### A. Registro de calibração (migração `0002_calibration_registry`)

```sql
CREATE TABLE calibration_registry (
    calibration_hash CHAR(64) PRIMARY KEY,
    overall_passed BOOLEAN NOT NULL,
    report JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX idx_calibration_passed ON calibration_registry(overall_passed);
```

O Estágio 05 não confia no `calibration_passed` do YAML quando há repositório: ele chama `is_calibration_passed(calibration_hash)` e, se o hash não existir, trata como **não aprovado** (fail-closed). O campo `calibration_passed` do arquivo de campanha é apenas o fallback usado em execução sem banco.

### B. Snapshot PIT (`pit_dataset_snapshots`)

`PostgresGovernanceRepository._persist_stage_artifacts` grava o snapshot quando a campanha entra em `05_PIT_DATA_LOCKED` ou `07_REJECTED_DATA_INADMISSIBLE`, com *upsert* por `parquet_merkle_root` (o Merkle root é único). Em seguida atualiza `research_campaigns.snapshot_id`, fechando o vínculo entre a campanha e o conjunto exato de partições Parquet que a alimentou. Como o root é determinístico, reprocessar o mesmo painel não duplica snapshots.
