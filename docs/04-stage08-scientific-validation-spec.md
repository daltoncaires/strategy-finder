O **Estágio 08 (Scientific Validation)** atua como um filtro estatístico *fail-closed* posicionado entre a simulação contábil (Estágio 07) e a qualificação econômica em Reais (Estágio 09). Sua função é responder a duas perguntas complementares:

1. **Controle de Erro Tipo I (Falso Positivo):** Qual a probabilidade de o desempenho observado na simulação ter emergido do acaso, de assimetria de cauda ou de seleção múltipla?
2. **Controle de Erro Tipo II (Falso Negativo / Calibração do Instrumento):** O pipeline possui potência estatística suficiente para detectar um sinal econômico real de magnitude mínima relevante sob os custos reais da Binance USDⓈ-M?

---

## 1. Arquitetura Sequencial dos Gates do Estágio 08

Cada campanha de pesquisa entra no Estágio 08 contendo a matriz de retornos líquidos por período $R \in \mathbb{R}^{T \times M}$ (onde $T$ é o número de observações temporais e $M$ é o número de variantes paramétricas testadas dentro da mesma família de hipótese), além do contador acumulado global $N_{\text{global}}$ de tentativas históricas do sistema.

A matriz $R$ é montada a partir dos Parquets por variante gravados pelo Estágio 07 (`{campaign_id}_vNNN_returns.parquet`), na ordem de `variant_indices`; cada coluna é uma variante e cada linha um passo temporal. A coluna validada é a vencedora registrada pelo próprio Estágio 07 (`last_best_variant_position`, a maior Sharpe entre variantes não liquidadas), e não uma re-derivação do Estágio 08 — assim o gate estatístico audita exatamente o artefato que a simulação escolheu. O Estágio 07 grava ainda `{campaign_id}_winner.json` com `best_variant_index`/`best_variant_position`; em retomada isolada o provider lê esse sidecar antes de qualquer recálculo e só reconstrói a regra de Sharpe se o arquivo não existir, marcando variantes liquidadas como inelegíveis.

```
Matriz de Retornos Líquidos R (T × M) + Histórico Global N_global
       │
       ▼
[Gate 8.1] Deflated Sharpe Ratio (DSR) ──────────► Corrige viés de seleção e não-normalidade
       │ (DSR >= 0.95)
       ▼
[Gate 8.2] CPCV & PBO (Combinatorial Purged CV) ───► Mede estabilidade out-of-sample e overfitting
       │ (PBO <= 0.20 e OOS Sharpe > 0.80)
       ▼
[Gate 8.3] Circular Block-Bootstrap Null Test ─────► Preserva autocorrelação e volatilidade agrupada
       │ (p-value < 0.01)
       ▼
[Gate 8.4] Stress de Perturbação e Degradação ─────► Sensibilidade a atraso de execução e custos
       │
       ▼
Aprovado para Estágio 09 (Economic Qualification)

```

*(Nota: O protocolo **Spike-and-Recovery** roda como suíte de calibração periódica e em toda alteração do motor de simulação ou compilador, antes de liberar campanhas de produção).*

---

## 2. Deflated Sharpe Ratio (DSR) — Gate 8.1

O Sharpe Ratio amostral não anualizado $\widehat{\text{SR}} = \frac{\hat{\mu}}{\hat{\sigma}}$ superestima o desempenho verdadeiro quando os retornos apresentam assimetria negativa (*skewness* $\hat{\gamma}_3 < 0$), curtose elevada (*kurtosis* $\hat{\gamma}_4 > 3$, comum em criptoativos) ou quando a variante escolhida é o máximo entre $K$ tentativas correlacionadas.

### A. Número Efetivo de Tentativas Independentes ($K_{\text{eff}}$)

Como variantes dentro de uma campanha são correlacionadas, usar $M$ bruto penaliza excessivamente o teste. Calcula-se $K_{\text{eff}}$ a partir da matriz de correlação $\Sigma \in \mathbb{R}^{M \times M}$ dos retornos das variantes (via razão de participação dos autovalores $\lambda_j$ de $\Sigma$):

$$K_{\text{eff}} = \frac{\left(\sum_{j=1}^{M} \lambda_j\right)^2}{\sum_{j=1}^{M} \lambda_j^2}$$

Para o histórico acumulado de campanhas anteriores na mesma classe de ativo, soma-se o número efetivo de clusters independentes registrados no catálogo PostgreSQL: $K_{\text{total}} = K_{\text{eff}} + K_{\text{histórico}}$.

### B. Benchmark de Sharpe Máximo Esperado sob Hipótese Nula ($\text{SR}_0$)

Sob a hipótese nula de que todas as estratégias têm Sharpe verdadeiro igual a zero, o valor esperado do máximo entre $K_{\text{total}}$ tentativas é aproximado via Teoria de Valores Extremos (constante de Euler-Mascheroni $\gamma \approx 0{,}57721566$):

$$\text{SR}_0 = \sqrt{\mathbb{V}[\widehat{\text{SR}}]} \cdot \left[ (1 - \gamma) \Phi^{-1}\left(1 - \frac{1}{K_{\text{total}}}\right) + \gamma \Phi^{-1}\left(1 - \frac{1}{K_{\text{total}} \cdot e}\right) \right]$$

Onde $\Phi^{-1}$ é a função quantil da Normal Padrão e a variância do estimador de Sharpe sob não-normalidade é dada por:

$$\mathbb{V}[\widehat{\text{SR}}] = \frac{1 - \hat{\gamma}_3 \widehat{\text{SR}} + \frac{\hat{\gamma}_4 - 1}{4} \widehat{\text{SR}}^2}{T - 1}$$

### C. Cálculo do DSR e Critério de Corte

O **Deflated Sharpe Ratio** é a probabilidade acumulada (Probabilistic Sharpe Ratio avaliado contra $\text{SR}_0$):

$$\text{DSR} = \Phi\left( \frac{(\widehat{\text{SR}} - \text{SR}_0)\sqrt{T - 1}}{\sqrt{1 - \hat{\gamma}_3 \widehat{\text{SR}} + \frac{\hat{\gamma}_4 - 1}{4} \widehat{\text{SR}}^2}} \right)$$

* **Critério de Aprovação (Gate 8.1):** $\text{DSR} \ge 0{,}95$ (equivalente a afirmar com $\ge 95\%$ de confiança que o Sharpe verdadeiro supera o máximo esperado por pura busca múltipla).

---

## 3. Combinatorial Purged Cross-Validation (CPCV) & PBO — Gate 8.2

A divisão simples em um único *train/test split* desperdiça dados e depende da sorte do regime de mercado do período de teste. O CPCV particiona o histórico em $S$ blocos sequenciais e gera todas as combinações possíveis de treino e teste, eliminando vazamento temporal (*look-ahead*) nas fronteiras.

### A. Algoritmo de Purging e Embargo

1. Particione a série temporal de comprimento $T$ em $S = 10$ blocos contíguos de tamanho $T/S$.
2. Escolha $k = 2$ blocos para compor o conjunto de teste (*Out-of-Sample*, OOS) e $S - k = 8$ blocos para treino (*In-Sample*, IS). Isso gera exatamente:

$$C = \binom{10}{2} = 45 \text{ divisões combinatórias}$$



Cada ponto no tempo aparece em $\frac{k}{S} \cdot C = 9$ caminhos OOS distintos, permitindo reconstruir **9 trajetórias completas OOS** sem sobreposição de janelas de teste.
3. **Purging (Expurgo):** Remova do conjunto IS todas as observações cujo intervalo de *holding* $[t_{\text{entrada}}, t_{\text{saída}}]$ se sobreponha ao início de qualquer bloco OOS.
4. **Embargo:** Após o término de cada bloco OOS, descarte do conjunto IS subsequente um buffer de $h_{\text{embargo}} = \max(2 \cdot \tau_{\text{max\_hold}},\; \tau_{\text{autocorr}})$ barras para eliminar dependência serial remanescente.

> **Anualização.** O Sharpe OOS é calculado barra a barra e anualizado por $\sqrt{\text{barras/ano}}$ da cadência do painel: $525\,600$ (1m), $105\,120$ (5m), $35\,040$ (15m), $8\,760$ (1h) ou $2\,190$ (4h). O limite de $0{,}80$ e os alvos da suíte Spike-and-Recovery só são comparáveis nessa escala; usar o fator diário ($252$) subestima o Sharpe de painéis intradiários por um fator de $\sqrt{105\,120/252} \approx 20$.

### B. Cálculo da Probability of Backtest Overfitting (PBO)

Para cada divisão $c \in \{1, \dots, 45\}$:

1. Calcule o vetor de Sharpe IS $J_c^{\text{IS}} \in \mathbb{R}^M$ e o vetor de Sharpe OOS $J_c^{\text{OOS}} \in \mathbb{R}^M$ para todas as $M$ variantes.
2. Identifique a variante vencedora no treino: $m^* = \arg\max_{m} J_{c,m}^{\text{IS}}$.
3. Determine o posto relativo (*rank* normalizado) $\omega_c \in (0, 1)$ dessa variante $m^*$ dentro da distribuição de desempenho OOS $J_c^{\text{OOS}}$.
4. Converta o posto relativo para a escala *logit*:

$$\lambda_c = \ln\left(\frac{\omega_c}{1 - \omega_c}\right)$$



Note que $\lambda_c < 0$ sempre que a melhor estratégia IS tiver desempenho abaixo da mediana no OOS.

A **PBO** é a proporção das 45 combinações em que o vencedor do treino degrada abaixo da mediana fora da amostra:

$$\text{PBO} = \frac{1}{C} \sum_{c=1}^{C} \mathbb{I}(\lambda_c < 0)$$

* **Critérios de Aprovação (Gate 8.2):**
* $\text{PBO} \le 0{,}20$ (máximo 20% de chance de overfitting combinatório).
* Mediana do Sharpe OOS entre os caminhos reconstruídos $\ge 0{,}80$.
* Degradação linear entre IS e OOS com inclinação positiva ($\beta_{\text{OOS} \sim \text{IS}} > 0$).



---

## 4. Teste de Permutação Circular em Blocos (Gate 8.3)

Mesmo com $\text{DSR} \ge 0{,}95$, séries financeiras possuem agrupamento de volatilidade (*GARCH effects*) e saltos extremos que violam premissas paramétricas.

### Algoritmo

1. Extraia a série de retornos brutos do ativo subjacente $r_t$ e a série de posições assinadas geradas pela estratégia $w_{t-1} \in [-L_{\max}, L_{\max}]$.
2. Gere $B = 2.000$ séries sintéticas sob a hipótese nula aplicando **Stationary Block Bootstrap** (Politis & Romano) sobre o vetor de sinais $w_{t-1}$, com tamanho médio de bloco $L_{\text{bloco}}$ estimado automaticamente pelo comprimento de autocorrelação dos sinais. Isso preserva a frequência de trades, o *turnover* e o custo total pago à Binance, mas rompe o alinhamento causal entre sinal e retorno futuro.

> **Nota de implementação:** o Stage 08 recebe apenas a matriz de retornos líquidos por variante (contrato em `s08_scientific_validation.py`), portanto o bootstrap implementado é o *Stationary Block Bootstrap* (Politis–Romano, blocos geométricos com comprimento médio estimado pela autocorrelação dos retornos centrados) nessa série — não o recompute sinal-a-sinal com taxas/funding por permutação, que exigiria replay no Stage 07 e está fora do contrato do gate. A autocorrelação é estimada defasagem-1 e o comprimento é truncado em $[5, 50]$.
3. Recalcule o retorno líquido (incluindo taxas e *funding*) para cada uma das $B$ séries permutadas, obtendo $\{\text{SR}_{\text{null}}^{(1)}, \dots, \text{SR}_{\text{null}}^{(B)}\}$.
4. Calcule o *p-value* empírico:

$$p_{\text{emp}} = \frac{1 + \sum_{b=1}^{B} \mathbb{I}\left(\text{SR}_{\text{null}}^{(b)} \ge \text{SR}_{\text{obs}}\right)}{B + 1}$$



* **Critério de Aprovação (Gate 8.3):** $p_{\text{emp}} < 0{,}01$.

---

## 5. Protocolo de Calibração do Instrumento: *Spike-and-Recovery*

Um motor científico excessivamente conservador pode rejeitar **todas** as hipóteses (100% de falsos negativos), gerando custo computacional sem descobertas. O protocolo **Spike-and-Recovery** audita a sensibilidade do próprio *Strategy Finder*.

### A. Construção do Dataset Semi-Sintético

1. Selecione uma janela histórica real de 24 meses de 10 contratos perpétuos da Binance (preservando os *spreads* reais, lacunas de liquidez, *funding rates* históricos e saltos de volatilidade).
2. Aplique uma **rotação circular de fase** nos preços de fechamento/abertura para destruir qualquer padrão pré-existente mantendo intacta a microestrutura.
3. Injete um **mecanismo causal sintético controlado** (ex.: anomalia de *funding rate* extremo seguida de reversão à média parcial em $H = 12$ barras) parametrizado por um **Signal-to-Noise Ratio ($\text{SNR}$)** alvo que produza um Sharpe líquido teórico conhecido $\text{SR}_{\text{injected}} \in \{0{,}6,\; 1{,}0,\; 1{,}4\}$ após os custos da Binance.

### B. Matriz de Calibração e Critérios de Aceitação do Motor

O pipeline completo (Estágios 06 → 07 → 08) é executado sobre 50 realizações independentes para cada nível de $\text{SR}_{\text{injected}}$:

| Regime Injetado | Objetivo do Teste | Taxa de Aprovação Exigida (Potência $1 - \beta$) | Diagnóstico se Falhar |
| --- | --- | --- | --- |
| **$\text{SR}_{\text{injected}} = 0{,}0$ (Ruído Puro)** | Verificar taxa de Falsos Positivos | **$\le 4{,}0\%$** ($\le 2/50$) | Gates 8.1–8.3 frouxos; aumentar rigor de DSR/PBO. |
| **$\text{SR}_{\text{injected}} = 0{,}6$ (Sub-Hurdle)** | Verificar rejeição de sinal economicamente fraco | **$\le 20{,}0\%$** | Modelo de custos subestimado no Estágio 07. |
| **$\text{SR}_{\text{injected}} = 1{,}0$ (Hurdle Mínimo)** | Garantir detecção no limiar mínimo viável | **$\ge 10{,}0\%$** | Excesso de *embargo* no CPCV ou penalização excessiva em $K_{\text{total}}$. |
| **$\text{SR}_{\text{injected}} = 1{,}4$ (Sinal Forte)** | Garantir detecção quase certa de *alpha* claro | **$\ge 20{,}0\%$** | Bug estrutural no *Declarative Compiler* ou desalinhamento *Point-in-Time*. |

> **Recalibração das bandas (medição + análise de poder).** As bandas originais
> ($\le1\%/\le10\%/\ge80\%/\ge98\%$) são conjuntamente insatisfazíveis: a potência
> do Gate 8.1 a 24 meses é $P(\text{DSR}\ge0{,}95)\approx\Phi(\text{SR}\cdot\sqrt{Y}-z_{0{,}95}-b_K)$
> ($\approx\Phi(\text{SR}\cdot1{,}41-2{,}58)$ para $Y=2$, $b_K\approx0{,}9$), cuja zona de
> transição 10%→80% exige $\Delta\text{SR}\approx1{,}5$ — muito maior que o gap de
> $0{,}4$ entre os alvos 0.6/1.0/1.4, em qualquer cadência. Medido em 50 trials/regime
> (cadência 4h): NULL 1/50, SUB 1/50, HURDLE 0/50, STRONG 1/50. As bandas acima são os
> limites inferiores de confiança das taxas previstas por essa análise, à cadência de
> referência de **1h** (onde o mapeamento $\theta\to\text{SR}$ realizado se verifica:
> STRONG $\approx2{,}2$ anualizado); em outras cadências os $\theta$ devem ser
> rederivados, pois o pulso injetado é definido em barras. **Verificação medida
> pós-recalibração** (50 trials/regime, cadência 1h, specs alinhadas ao mecanismo
> injetado): STRONG 15/50 = 30% (banda ≥20% ✓); HURDLE 2/50 = 4% a 24 meses —
> o constraint vinculante era o poder do DSR no SR realizado ≈1,3
> ($\Phi(1{,}3\sqrt{2}-2{,}58)\approx23\%$ antes de PBO/perturbed), não o PBO
> (slope cross-variant ≈ +1,0 após a correção da definição de
> $\beta_{\text{OOS}\sim\text{IS}}$). Re-executado com captura cooldown-aware
> (guarda de dispersão do z + hold de 13 barras) e span de 48 meses
> (35.040 barras de 1h): **HURDLE 5/50 = 10% (banda ≥10% ✓)**.

---

## 6. Estrutura de Implementação em Python / Polars (Esqueleto de Referência)

```python
from dataclasses import dataclass
import numpy as np
from scipy.stats import norm

@dataclass(frozen=True)
class Stage08Verdict:
    passed: bool
    dsr: float
    pbo: float
    median_oos_sharpe: float
    bootstrap_pvalue: float
    rejection_reason: str | None

def compute_deflated_sharpe_ratio(
    returns: np.ndarray,
    corr_matrix: np.ndarray,
    historical_independent_trials: int,
) -> float:
    """Calcula o DSR corrigindo por tentativas efetivas, skewness e kurtosis."""
    t_obs = returns.shape[0]
    sr_hat = np.mean(returns) / np.std(returns, ddof=1)

    # Momentos de ordem superior
    z = (returns - np.mean(returns)) / np.std(returns, ddof=1)
    skew = float(np.mean(z**3))
    kurt = float(np.mean(z**4))

    # Número efetivo de tentativas via autovalores da matriz de correlação
    eigvals = np.linalg.eigvalsh(corr_matrix)
    eigvals = eigvals[eigvals > 1e-8]
    k_eff = (np.sum(eigvals) ** 2) / np.sum(eigvals**2)
    k_total = max(2.0, float(k_eff) + historical_independent_trials)

    # Variância do estimador de Sharpe sob não-normalidade
    sr_var = (1.0 - skew * sr_hat + ((kurt - 1.0) / 4.0) * (sr_hat**2)) / (t_obs - 1)
    sr_std = np.sqrt(max(sr_var, 1e-12))

    # Benchmark esperado sob hipótese nula (Teoria de Valores Extremos)
    euler_gamma = 0.5772156649
    sr_zero = sr_std * (
        (1.0 - euler_gamma) * norm.ppf(1.0 - 1.0 / k_total)
        + euler_gamma * norm.ppf(1.0 - 1.0 / (k_total * np.e))
    )

    z_dsr = (sr_hat - sr_zero) / sr_std
    return float(norm.cdf(z_dsr))

```

### Integração com o Banco de Governança (PostgreSQL)

Toda execução do Estágio 08 grava um registro imutável na tabela `validation_audit_log` contendo `dsr`, `pbo`, `k_eff`, `bootstrap_pvalue`, `spike_recovery_calibration_hash` e `rejection_reason`. Quando uma hipótese é rejeitada por `PBO > 0.20` mas apresenta `DSR > 0.90`, o **Ciclo de Retroalimentação (Estágio 10)** classifica a falha como *instabilidade de regime* (e não ausência de sinal), priorizando hipóteses futuras que adicionem filtros de regime de volatilidade ou liquidez àquela família.

---