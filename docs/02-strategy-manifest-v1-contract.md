O elo entre o **Declarative Compiler (Estágio 06)** e o **Trader Bot** deve ser um contrato imutável, determinístico e livre de código executável arbitrário: o **Strategy Artifact Manifest (`StrategyManifest v1`)**.

O Trader Bot não interpreta scripts Python dinâmicos; ele carrega um arquivo YAML/JSON assinado, valida sua integridade criptográfica, executa vetores de teste embutidos (*golden vectors*) para provar paridade numérica com a simulação e instancia o grafo de execução em memória.

---

## 1. Anatomia do Contrato (`StrategyManifest v1`)

O manifesto divide-se em **seis blocos ortogonais**, garantindo que lógica de sinal, dimensionamento de posição, microestrutura de execução e *kill-switches* estatísticos evoluam e sejam auditados independentemente.

```yaml
schema_version: "strategy_manifest.v1"

# 1. PROVENIÊNCIA, GOVERNANÇA E INTEGRIDADE CRIPTOGRÁFICA
metadata:
  artifact_id: "art_20261208_funding_cascade_042"
  hypothesis_id: "hyp_019_perp_funding_imbalance"
  campaign_id: "cmp_2026_q4_usdm_07"
  lifecycle_state: "SHADOW_INCUBATION" # CANDIDATE | SHADOW_INCUBATION | PRODUCTION | RETIRED
  created_at_utc: "2026-12-08T18:30:00Z"
  validation_proofs:
    oos_sharpe: 1.42
    deflated_sharpe_ratio: 0.96
    pbo_probability: 0.08
    delta_r_brl_annualized: 0.094      # +9.40 p.p. acima do TESOURO_SELIC_NET_BRL
    max_drawdown_oos: 0.068
    dataset_merkle_root: "sha256:9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"
  signature:
    algorithm: "ssh-ed25519"
    signer: "strategy-finder-compiler@local"
    payload_sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    sig_blob: "-----BEGIN SSH SIGNATURE-----..."

# 2. UNIVERSO E RELÓGIO POINT-IN-TIME (PiT)
universe_and_clock:
  exchange: "BINANCE_USDM"
  margin_asset: "USDT"
  base_cadence: "5m"
  decision_offset_ms: 150              # Aguarda 150ms após fechamento da barra para ingestão PiT
  max_data_staleness_ms: 1200          # Fail-closed se o dado mais recente atrasar > 1.2s
  universe_selector:
    mode: "ROLLING_FILTER"             # ROLLING_FILTER | STATIC_LIST
    rebalance_cadence: "30d"
    constraints:
      min_adv_30d_usdt: 150000000
      max_spread_bps: 2.0
      min_depth_10bps_usdt: 100000
      min_listing_age_days: 180
      max_assets: 25

# 3. GRAFO ACÍCLICO DIRIGIDO (DAG) DE FEATURES CAUSAIS
feature_dag:
  warmup_bars: 288                     # Mínimo de barras históricas antes de emitir sinal válido
  nodes:
    - id: "ret_1b"
      op: "LOG_RETURN"
      inputs: ["close"]
      params: { lag: 1 }
      dtype: "float32"

    - id: "realized_vol_24h"
      op: "ROLLING_STD"
      inputs: ["ret_1b"]
      params: { window: 288, min_periods: 288, annualize_factor: 105120 }
      dtype: "float32"

    - id: "funding_zscore"
      op: "ROLLING_ZSCORE"
      inputs: ["last_funding_rate"]
      params: { window: 90 }           # 90 ciclos de 8h = 30 dias
      dtype: "float32"

    - id: "oi_delta_1h"
      op: "PCT_CHANGE"
      inputs: ["open_interest_usdt"]
      params: { lag: 12 }
      dtype: "float32"

    - id: "spread_bps"
      op: "BOOK_SPREAD_BPS"
      inputs: ["best_bid", "best_ask"]
      params: {}
      dtype: "float32"

# 4. REGRAS DE SINAL E DIMENSIONAMENTO DE POSIÇÃO
signal_and_sizing:
  entry:
    long_expr: "funding_zscore < -2.2 AND oi_delta_1h < -0.03 AND spread_bps <= 1.8"
    short_expr: "funding_zscore > 2.2 AND oi_delta_1h > 0.03 AND spread_bps <= 1.8"
  exit:
    long_exit_expr: "funding_zscore >= -0.3 OR holding_bars >= 36"
    short_exit_expr: "funding_zscore <= 0.3 OR holding_bars >= 36"
  sizing:
    method: "INVERSE_VOLATILITY_TARGET"
    target_annual_vol: 0.12            # Alvo de 12% a.a. de volatilidade do portfólio
    vol_input_node: "realized_vol_24h"
    max_weight_per_asset: 0.15         # Máximo 15% do equity alocado por contrato
    max_gross_leverage: 2.0            # Alavancagem bruta máxima agregada
    min_notional_buffer_mult: 1.25     # Ignora ordens < 1.25x minNotional da Binance

# 5. POLÍTICA DE EXECUÇÃO NA MICROESTRUTURA
execution_policy:
  order_style: "ADAPTIVE_MAKER_FIRST"
  maker_offset_bps: 0.5                # Posiciona ordem limitada 0.5 bps dentro do spread
  maker_timeout_ms: 4000               # Se não executar em 4s, cancela e reavalia
  fallback_action: "IOC_LIMIT"         # IOC_LIMIT | ABORT
  max_slippage_bps: 4.0                # Limite rígido contra o mid-price no momento do sinal
  max_book_participation: 0.05         # Não consome mais que 5% da liquidez visível nos 3 primeiros níveis
  reduce_only_on_exit: true

> **Escopo de enforcement (waiver explícito):** `max_slippage_bps` (abort IOC),
> `max_book_participation`, `min_notional_buffer_mult`, `fallback_action`
> (`IOC_LIMIT`/`MAKER_ONLY`) e `reduce_only_on_exit` são enforced no Stage 07.
> `maker_timeout_ms` é enforcement do bot live (cancelamento após timeout real):
> o simulador assume fills instantâneos estocásticos via `maker_fill_prob`, sem
> relógio de timeout — campo parseado e validado, sem efeito no backtest.

# 6. GOVERNANÇA AO VIVO, RISCO E KILL-SWITCH ESTATÍSTICO
risk_and_killswitch:
  hard_limits:
    stop_loss_atr_mult: 3.0
    max_strategy_drawdown_pct: 0.085   # Pausa em 8.5% (margem de segurança antes do limite de 10%)
    max_daily_loss_pct: 0.025
    max_concurrent_positions: 8
  statistical_drift_monitors:
    - metric: "SLIPPAGE_DELTA_BPS"
      method: "EWMA_THRESHOLD"
      expected_mean: 0.8
      halt_above: 2.5                  # Aborta se slippage real superar simulação em > 2.5 bps
      window_trades: 30
    - metric: "NET_TRADE_RETURN"
      method: "PAGE_HINKLEY_CUSUM"
      expected_mean: 0.0014
      expected_std: 0.0095
      delta: 0.0005
      threshold_h: 4.5                 # Dispara HALT automático se houver quebra estrutural de alpha
  on_trigger_action: "FLATTEN_AND_LOCK_ARTIFACT"

# 7. VETORES DE PARIDADE NUMÉRICA (GOLDEN VECTORS)
parity_verification:
  tolerance_atol: 1.0e-6
  test_cases:
    - timestamp_utc: "2026-10-15T08:00:00Z"
      symbol: "BTCUSDT"
      expected_nodes:
        funding_zscore: -2.418902
        oi_delta_1h: -0.041205
      expected_signal: "LONG"
      expected_target_weight: 0.114200

```

---

## 2. Invariantes de Compilação e Regras *Fail-Closed*

Antes de emitir o manifesto no Estágio 06 e antes de aceitá-lo no Trader Bot, ambos executam um **Validador de Contrato (Pydantic v2 + Verificador Topológico)** que rejeita o arquivo se qualquer invariante falhar:

1. **Aciclicidade e Ordenação Topológica (`feature_dag`):**
* O compilador ordena os nós em ordem topológica estrita e rejeita referências circulares ou nós órfãos não consumidos por `signal_and_sizing`.
* Nenhum operador pode aceitar parâmetros negativos de deslocamento (*look-ahead* impossível por construção da gramática).
* **`holding_bars` (teto de permanência):** não é uma coluna do painel vetorizado — é o contador sequencial de barras desde a abertura da posição, mantido pela máquina de estados do compilador. Por isso só é aceito como cláusula *OR-ed* de teto (`... OR holding_bars >= N`), que o compilador extrai como limite inteiro exato; qualquer outro uso (em expressão de entrada, dentro de `AND`, ou comparado a uma coluna) é rejeitado.


2. **Alinhamento de Disponibilidade Temporal (*Point-in-Time*):**
* Cada nó declara implicitamente a fonte de dados (`klines`, `funding`, `open_interest`, `book_ticker`). O bot só avalia a expressão de entrada quando **todos** os nós folha tiverem `available_at_us <= bar_close_us + decision_offset_ms`. Caso contrário, o ciclo é marcado como `SKIPPED_STALE_DATA` sem envio de ordem.


3. **Paridade Bitwise na Inicialização (*Golden Vector Self-Test*):**
* Ao carregar o manifesto, o Trader Bot injeta o trecho histórico referente a `parity_verification.test_cases` no seu motor de execução ao vivo e compara os valores calculados dos nós, sinais e pesos com `expected_nodes` e `expected_target_weight`.
* Qualquer divergência superior a `tolerance_atol` ($10^{-6}$) bloqueia a ativação da estratégia, eliminando o risco clássico de discrepância entre código de pesquisa (Polars vetorizado) e código de produção (streaming incremental).


4. **Acoplamento ao Modo *Shadow* Obrigatório:**
* O Trader Bot recusa transicionar um manifesto de `CANDIDATE` diretamente para `PRODUCTION`. O estado `SHADOW_INCUBATION` instrui o bot a rodar o grafo em tempo real, registrar ordens simuladas contra o livro real (*L1/L2 live*) e alimentar o monitor `SLIPPAGE_DELTA_BPS` por no mínimo $N$ eventos antes de liberar capital real.



---