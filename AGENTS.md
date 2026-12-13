# AGENTS.md — Strategy Finder

Metadata and working rules for humans and coding agents operating this repository.

Strategy Finder is a fail-closed research pipeline for Binance USD-M futures: it
discovers an economic mechanism, proves feasibility, locks Point-in-Time data,
compiles a declarative strategy, simulates it, validates it statistically and
economically, and emits a signed `StrategyManifest v1`. It never sends live
orders; the Trader Bot is an external runtime.

## 1. Non-negotiable invariants

1. **Fail-closed.** Any missing calibration, PIT snapshot, returns matrix or
   evidence hash aborts the campaign; never add a permissive fallback that lets a
   campaign advance without its gate.
2. **Point-in-Time.** Every panel row satisfies `available_at_us <= decision_time_us`.
   Do not introduce look-ahead to make a test pass.
3. **Single taxonomy.** `strategy_finder.domain.taxonomy` is the only source for
   `FailureTaxonomy`, `MechanismFamily` and `FAILURE_UPDATE_WEIGHTS`. The Python
   enum, the Alembic DDL and `docs/05` must agree.
4. **Determinism.** `StageOutcome.evidence_hash` is a SHA-256 over the payload;
   avoid unordered structures in evidence.
5. **Validation is local.** There is no CI in this repository: do not add
   `.github/workflows`, status badges or required checks. Run `ruff`, `pytest`
   and coverage locally before committing.
6. **No external metrics backend.** Observability is structured logs plus the
   in-process `RunMetrics` counters; do not add a Prometheus dependency.

## 2. Pipeline agent registry

Machine-readable metadata for the ten research agents, in execution order.

```yaml
agents:
  - id: stage_01_economic_intelligence
    module: stages/s01_economic_intelligence.py
    entry_state: 01_INTELLIGENCE_DRAFT
    exit_state: 02_HYPOTHESIS_FORMULATED
    gate: literature catalog or explicit brief must yield >= 1 candidate
    evidence: mechanism_family, market_friction, literature_ref, required_features
  - id: stage_02_hypothesis_factory
    module: stages/s02_hypothesis_factory.py
    entry_state: 01_INTELLIGENCE_DRAFT  # runs inside the Stage 01 executor
    exit_state: 02_HYPOTHESIS_FORMULATED | REJECTED_FEASIBILITY
    gate: economic_rationale >= 80 chars, falsification_criterion >= 30 chars
    evidence: hypotheses_persisted, top_priority_hypothesis, top_evoi_score
  - id: stage_03_economic_feasibility
    module: stages/s03_feasibility.py
    entry_state: 02_HYPOTHESIS_FORMULATED
    exit_state: 03_FEASIBILITY_PASSED | REJECTED_FEASIBILITY
    gate: capital, capacity, leverage and cost friction vs. the SELIC hurdle
  - id: stage_04_campaign_designer
    module: stages/s04_campaign_designer.py
    entry_state: 03_FEASIBILITY_PASSED
    exit_state: 04_CAMPAIGN_DESIGNED | INCONCLUSIVE_POWER_DEFICIT
    gate: planned_bars >= required bars for statistical power
  - id: stage_05_pit_data_lock
    module: stages/s05_pit_data.py
    entry_state: 04_CAMPAIGN_DESIGNED
    exit_state: 05_PIT_DATA_LOCKED | REJECTED_DATA_INADMISSIBLE
    gate: Merkle root matches and calibration hash is registered and passed
  - id: stage_06_declarative_compiler
    module: stages/s06_declarative_compiler.py
    entry_state: 05_PIT_DATA_LOCKED
    exit_state: 06_COMPILED_DAG | REJECTED_DATA_INADMISSIBLE
    gate: acyclic feature DAG, PiT-aligned inputs, cached compiled panel
  - id: stage_07_universal_research_engine
    module: stages/s07_research_engine.py
    entry_state: 06_COMPILED_DAG
    exit_state: 07_SIMULATION_COMPLETED | REJECTED_INSOLVENCY
    gate: at least one variant survives intrabar solvency
    evidence: variants[], best_variant_index, best_sharpe_raw_is, winner sidecar
  - id: stage_08_scientific_validation
    module: stages/s08_scientific_validation.py
    entry_state: 07_SIMULATION_COMPLETED
    exit_state: 08_STATISTICALLY_VALIDATED | REJECTED_STATISTICAL
    gate: DSR >= 0.95, PBO <= 0.20, bootstrap p < 0.01, perturbation Sharpe >= 0.50
  - id: stage_09_economic_qualification
    module: stages/s09_economic_qualification.py
    entry_state: 08_STATISTICALLY_VALIDATED
    exit_state: 09_ECONOMICALLY_QUALIFIED | REJECTED_ECONOMIC_HURDLE
    gate: BRL dual-ledger return above TESOURO_SELIC_NET_BRL after costs and IR
  - id: stage_10_decision_knowledge
    module: stages/s10_decision_knowledge.py
    entry_state: 09_ECONOMICALLY_QUALIFIED
    exit_state: 10_ADMITTED_SHADOW
    gate: manifest built and signed by the compiler; a bad signature raises and fails closed
    note: human ratification (ratify-prod) promotes to 10_ADMITTED_PRODUCTION
```

Operational agents (not part of the state machine):

| Agent | Module / command | Responsibility |
| --- | --- | --- |
| ETL Binance | `etl/binance_usdm_etl.py`, `etl-binance`, `etl-binance-backfill` | klines, mark/index, funding, book, metrics, liquidations |
| ETL BRL macro | `etl/brl_macro_etl.py`, `etl-brl-macro` | SGS 11/432 and Tesouro Selic |
| ETL FX | `etl/fx_rates_etl.py`, `etl-fx` | PTAX USD/BRL and SOFR |
| Universe snapshot | `ingest-exchange-info` | `onboard_date_us` per symbol |
| Calibrator | `calibrate --register` | Spike-and-Recovery certification hash |
| Hypothesis discovery | `discover-hypotheses` | Stage 01 -> Stage 02, EVOI ranking |
| Campaign bootstrap | `create-campaign` | pins a campaign to a persisted hypothesis |
| Runner | `orchestration/runner.py`, `run-campaign` | one campaign to terminal/SHADOW |
| Worker | `run-queue --until-empty`, `deploy/*.service` | drains the campaign queue |
| Ratifier | `ratify-prod` | verifies the human SSH signature and promotes |
| Doctor | `doctor` | read-only readiness probe (config, DB, lakehouse, signer keys) |
| Reporter | `report` | full audit evidence chain for one campaign as JSON |

## 3. Repository map

```
src/strategy_finder/
  domain/         taxonomy, state machine, StageOutcome (no I/O)
  stages/         s01..s10 research agents
  orchestration/  pipeline wiring, runner, CLI, config, logging, metrics
  adapters/       PostgreSQL repository, DuckDB lakehouse, SSH signer
  etl/            Binance, BRL macro, FX, liquidations, Merkle, writer
  calibration/    Spike-and-Recovery suite
  runtime/        live drift controller (depends on the external bot)
migrations/       Alembic (0001 governance schema, 0002 calibration registry)
examples/         campaign.example.yaml and production_manifest.example.yaml
deploy/           systemd units for the worker and periodic drain
docs/             00..15 specifications (source of truth for design)
tests/unit/       fast, no external services
tests/integration/ PostgreSQL-backed, skipped without STRATEGY_FINDER_TEST_DB_URL
```

## 4. Commands

```bash
# Bootstrap a real run
strategy-finder init-db
strategy-finder calibrate --panel panel.parquet --manifest manifest.yaml --register
strategy-finder discover-hypotheses --config examples/campaign.example.yaml
strategy-finder create-campaign --hypothesis-code FUNDING_IMBALANCE_5M
strategy-finder run-campaign --campaign-id <uuid> --config examples/campaign.example.yaml

# Data
strategy-finder etl-binance --symbol BTCUSDT --year 2024 --month 1
strategy-finder etl-binance-backfill --start 2024-01 --end 2024-12 --symbols-file symbols.txt
strategy-finder ingest-exchange-info --as-of 2026-12-08
strategy-finder etl-brl-macro --start 2024-01-01 --end 2024-12-31
strategy-finder etl-fx --start 2024-01-01 --end 2024-12-31
strategy-finder depth-coverage

# Operations
strategy-finder doctor --config examples/campaign.example.yaml
strategy-finder run-queue --config examples/campaign.example.yaml --until-empty
strategy-finder report --campaign-id <uuid>
strategy-finder ratify-prod --campaign-id <uuid> --manifest prod.yaml \
  --signature prod.sig --identity <email> --capital-brl 50000

# Validation (local only)
make verify
STRATEGY_FINDER_TEST_DB_URL=postgresql+asyncpg://postgres:postgres@localhost:55432/strategy_finder_test \
  pytest -q --cov=strategy_finder --cov-report=term-missing
```

## 5. External boundaries

- **L2 depth** is optional and external (`--l2-depth-root`). Without it every row
  is `L1_PROXY` and market impact is underestimated; report `depth-coverage`
  before approving microstructure campaigns.
- **Liquidations** are external (`--liquidations-root`); Binance Vision has no
  historical liquidation dataset.
- **Trader Bot runtime** is out of scope. `LiveArtifactGuardController` depends on
  `BotRuntimeEnginePort` (`evaluate_golden_case`,
  `flatten_all_positions_reduce_only`); this repository stops at
  `10_ADMITTED_PRODUCTION` in the governance catalog. See `docs/14` §4.

## 6. Working rules for coding agents

- Read the relevant `docs/NN` before changing a stage; the specs are canonical.
- Keep `StageOutcome` payloads JSON-serializable and deterministic.
- New config keys go through `orchestration/config.py` (`extra="forbid"`) and into
  `examples/campaign.example.yaml`.
- New metrics go through `orchestration/metrics.py`; new alerts need a threshold
  in `CampaignConfig.alert_*` and a rule in `RunMetrics.alerts`.
- Every behavioural change needs a unit test; repository/DB changes also need an
  integration test. Do not weaken assertions to make a test pass.
- Do not add CI workflows, badges or required checks.
- Commit messages describe the gate or data path affected, not the file list.
