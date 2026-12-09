# Complemento 13 — Especificação de Fechamento: Stage 08 (`s08_scientific_validation.py`), Gate 8.4 e CLI (`orchestration/cli.py`)

Este documento fecha as lacunas identificadas na auditoria inicial dos documentos `01` a `15`:

## 1. Resolução de Inconsistências entre Documentos

1. **Tabela de Validação Estatística:** O nome canônico no PostgreSQL é `statistical_validations` (conforme `05-postgres-governance-schema-and-evoi.md`), substituindo qualquer referência a `validation_audit_log` em `04-stage08-scientific-validation-spec.md`.
2. **Threshold de Instabilidade de Regime (Feedback Loop):** Adota-se `DSR > 0.85` e `PBO > 0.20` (conforme `05-postgres-governance-schema-and-evoi.md` e `11-postgres-repo-and-stage02-evoi.md`).

## 2. Gate 8.4 — Stress de Perturbação e Degradação

O Gate 8.4 complementa os Gates 8.1 (DSR $\ge 0.95$), 8.2 (CPCV/PBO $\le 0.20$, Median OOS Sharpe $\ge 0.80$, $\beta_{\text{OOS}\sim\text{IS}} > 0$) e 8.3 (Circular Block-Bootstrap $p_{\text{emp}} < 0.01$):

- **Perturbação 1 (Atraso de Execução):** Reavaliar a série de retornos sob atraso adicional de $+1$ barra na execução do sinal.
- **Perturbação 2 (Degradação de Custos):** Multiplicar custos de transação e slippage por $1.5\times$.
- **Critério de Aprovação (Fail-Closed):** Sob ambas as perturbações, o Sharpe OOS resultante deve permanecer $\ge 0.50$. Caso contrário, a campanha é encerrada com `REJECTED_EXECUTION_FRAGILITY` (`EXECUTION_FRAGILITY`).

## 3. CLI (`src/strategy_finder/orchestration/cli.py`)

Interface `typer` para operação determinística. Todos os comandos aceitam `--log-level` e `--log-json` no nível raiz.

Bootstrap:
- `strategy-finder init-db`: Executa migrations Alembic até `head` (inclui `0002_calibration_registry`).
- `strategy-finder calibrate --register`: Executa a suíte Spike-and-Recovery e grava `calibration_registry`.
- `strategy-finder discover-hypotheses`: Roda Estágio 01 → Estágio 02 e persiste as hipóteses ranqueadas por EVOI.
- `strategy-finder create-campaign --hypothesis-code`: Insere a campanha em `02_HYPOTHESIS_FORMULATED` pinada na hipótese existente.
- `strategy-finder run-campaign`: Executa o `ScientificPipelineRunner` até estado terminal ou `10_ADMITTED_SHADOW`; o JSON final traz `metrics` e `alerts`.
- `strategy-finder run-queue`: Percorre `list_runnable_campaigns` por `--iterations`, retomando cada campanha não terminal. Com `--until-empty`, funciona como worker: continua consultando a fila até não restar campanha executável. A saída é `{campaigns, metrics, alerts}`.

Dados:
- `strategy-finder etl-binance`: Ingestão PiT de um símbolo-mês (`klines_1m`, `mark_index_1m`, `index_1m`, `funding`, `book_ticker`, `metrics`, liquidações opcionais).
- `strategy-finder etl-binance-backfill`: Itera `--start/--end` (YYYY-MM) e `--symbols`/`--symbols-file`, com retry exponencial, `--skip-existing` e relatório `missing` de partições incompletas.
- `strategy-finder ingest-exchange-info`: Snapshot de `exchangeInfo` para `onboard_date_us`.
- `strategy-finder etl-brl-macro`: Ingestão PiT de SGS 11, SGS 432 e Tesouro Selic.
- `strategy-finder etl-fx`: Ingestão PTAX (BCB) e SOFR (FRED) para o duplo ledger.
- `strategy-finder depth-coverage`: Relata `l2_share` de `depth_source`.

Governança:
- `strategy-finder ratify-prod`: Verifica assinatura SSH humana (`strategy-finder.prod-ratification.v1`) e promove `10_ADMITTED_SHADOW` $\to$ `10_ADMITTED_PRODUCTION`.

## 4. Observabilidade

`configure_logging(level, json_output)` configura `structlog` com `merge_contextvars`, nível, timestamp ISO UTC e renderer JSON ou console. O runner emite eventos estruturados por transição (`stage_transition_committed` com `campaign_id`, `stage`, `new_state`, `evidence_hash`, `elapsed_sec`), que funcionam como métricas de linha de base:

- **Taxa de conclusão por estágio** — conte `stage_transition_committed` por `new_state`.
- **Custo computacional** — soma de `elapsed_sec` por campanha; compare com `allocated_compute_budget_sec`.
- **Falhas** — eventos `campaign_reached_terminal_state` com `state` terminal e `stage_execution_failed_closed` (nível `exception`).

Com `--log-json`, o destino é o `stderr` do processo e o coletor (journald, Loki, CloudWatch) indexa os campos diretamente.

**Métricas e alertas internos (sem Prometheus):** `orchestration/metrics.py` mantém `RunMetrics` em memória — tentativas, transições, falhas, segundos por estágio, exaustões de orçamento e estados terminais. `run-campaign` e `run-queue` incluem `metrics` e `alerts` no JSON final, e cada alerta é emitido como evento `run_alert`:

| Alerta | Regra | Limiar na config |
| --- | --- | --- |
| `STAGE_SLOW` | maior duração de uma transição do estágio > limiar | `alert_stage_max_seconds` |
| `STAGE_FAILURE_RATE` | falhas/tentativas > limiar | `alert_max_failure_rate` |
| `COMPUTE_BUDGET_EXHAUSTED` | exaustões de orçamento > limiar | `alert_max_budget_exhaustions` |

Para operação contínua use as unidades versionadas em `deploy/`: `strategy-finder-worker.service` (`run-queue --until-empty`, `Restart=always`) ou `strategy-finder-batch.timer` (drain a cada 15 minutos).
