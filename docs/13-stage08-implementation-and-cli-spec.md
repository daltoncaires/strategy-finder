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

Interface `typer` para operação determinística:
- `strategy-finder init-db`: Executa migrations Alembic até `head`.
- `strategy-finder etl-binance`: Ingestão PiT de `klines_1m`, `funding`, `book_ticker` e `metrics`.
- `strategy-finder etl-brl-macro`: Ingestão PiT de SGS 11, SGS 432 e Tesouro Selic.
- `strategy-finder calibrate`: Executa a suíte Spike-and-Recovery e registra o `calibration_hash`.
- `strategy-finder run-campaign`: Executa o `ScientificPipelineRunner` até estado terminal ou `10_ADMITTED_SHADOW`.
- `strategy-finder ratify-prod`: Verifica assinatura SSH humana (`strategy-finder.prod-ratification.v1`) e promove `10_ADMITTED_SHADOW` $\to$ `10_ADMITTED_PRODUCTION`.
