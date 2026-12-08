O motor de simulação do **Estágio 07 (Universal Research Engine)** e o avaliador econômico do **Estágio 09 (Economic Qualification)** operam em dois domínios contábeis acoplados: o **livro razão operacional em USDT** (onde ocorrem trades, funding e margem) e o **livro razão patrimonial em BRL** (onde o excesso de retorno $\Delta R$ é apurado contra o `TESOURO_SELIC_NET_BRL`).

---

## 1. Modelo de Execução, Custos e Impacto no Livro (Estágio 07)

Para uma ordem no ativo $i$ e instante $t$ com quantidade assinada $\Delta q_{i,t}$ (em contratos/moeda base, $\Delta q_{i,t} > 0$ para compra e $\Delta q_{i,t} < 0$ para venda):

### A. Preço Efetivo de Execução ($P_{i,t}^{\text{exec}}$)

O preço realizado não é o *close* da barra, mas uma função do *mid-price* $M_{i,t} = \frac{P_{i,t}^{\text{bid}} + P_{i,t}^{\text{ask}}}{2}$, do *half-spread* $s_{i,t} = \frac{P_{i,t}^{\text{ask}} - P_{i,t}^{\text{bid}}}{2}$, e do impacto de mercado não linear (*square-root law* calibrada na profundidade do livro):

$$P_{i,t}^{\text{exec}} = M_{i,t} + \operatorname{sgn}(\Delta q_{i,t}) \cdot \left[ (1 - \alpha_{\text{maker}}) \cdot s_{i,t} + \eta_i \cdot \sigma_{i,t} \cdot M_{i,t} \sqrt{\frac{\vert{}\Delta q_{i,t}\vert{} \cdot M_{i,t}}{V_{i,t}^{\text{10bps}}}} \right]$$

Onde:

* $\alpha_{\text{maker}} \in [0, 1]$ é a probabilidade estimada de preenchimento passivo (*maker*), penalizada pela volatilidade local e pelo `maker_timeout_ms` do manifesto ($\alpha_{\text{maker}} = 0$ para ordens *taker* / IOC).
* $\sigma_{i,t}$ é a volatilidade realizada por barra.
* $V_{i,t}^{\text{10bps}}$ é o volume nocional acumulado nos primeiros 10 bps do livro naquele lado.
* $\eta_i$ é o coeficiente empírico de impacto do ativo (calibrado contra dados históricos de *aggTrades* e *bookTicker*).

### B. Taxas de Corretagem ($C_{i,t}^{\text{fee}}$)

O custo transacional em USDT reflete o *tier* real da conta na Binance USDⓈ-M (ex.: VIP 0 com desconto BNB desabilitado para conservadorismo: $\phi_{\text{maker}} = 0{,}0002$, $\phi_{\text{taker}} = 0{,}0005$):

$$C_{i,t}^{\text{fee}} = \vert{}\Delta q_{i,t}\vert{} \cdot P_{i,t}^{\text{exec}} \cdot \left[ \alpha_{\text{maker}} \cdot \phi_{\text{maker}} + (1 - \alpha_{\text{maker}}) \cdot \phi_{\text{taker}} \right]$$

---

## 2. Mecânica Contábil do Funding Rate de 8h

Na Binance USDⓈ-M Futures, os pagamentos de *funding* ocorrem nos instantes $t \in \mathcal{T}_{\text{fund}}$ (`00:00`, `08:00` e `16:00 UTC`). O modelo deve respeitar o intervalo específico do contrato (alguns contratos voláteis migram para ciclos de 4h ou 2h; o campo `funding_interval_hours` deve estar no dado *Point-in-Time*).

Para cada timestamp de liquidação $t_f \in \mathcal{T}_{\text{fund}}$, o fluxo de caixa creditado ou debitado na carteira USDT é:

$$F_{i,t_f} = - q_{i,t_f^-} \cdot P_{i,t_f}^{\text{mark}} \cdot r_{i,t_f}^{\text{fund}}$$

Onde:

* $q_{i,t_f^-}$ é a posição líquida mantida no milissegundo imediatamente anterior ao corte $t_f$ (com sinal: $+q$ para *long*, $-q$ para *short*).
* $P_{i,t_f}^{\text{mark}}$ é o **Mark Price** oficial no momento da liquidação (nunca o *Last Price*).
* $r_{i,t_f}^{\text{fund}}$ é a taxa de *funding* efetiva aplicada no ciclo.
* **Regra de Sinal:** Quando $r_{i,t_f}^{\text{fund}} > 0$ e $q_{i,t_f^-} > 0$ (*long*), $F_{i,t_f} < 0$ (o *long* paga ao *short*).

---

## 3. Equação de Patrimônio e Margem de Manutenção (Cross-Margin)

A evolução do saldo de carteira (*Wallet Balance*, $W_t^{\text{USDT}}$) e do patrimônio líquido (*Margin Balance* / *Equity*, $E_t^{\text{USDT}}$) a cada passo discreto $\Delta t$ é:

$$W_t^{\text{USDT}} = W_{t-1}^{\text{USDT}} + \sum_{i} \text{PnL}_{i,t}^{\text{realizado}} + \sum_{i} F_{i,t} \cdot \mathbb{I}(t \in \mathcal{T}_{\text{fund}}) - \sum_{i} C_{i,t}^{\text{fee}}$$

$$E_t^{\text{USDT}} = W_t^{\text{USDT}} + \sum_{i} q_{i,t} \cdot \left( P_{i,t}^{\text{mark}} - \bar{P}_{i,t}^{\text{entry}} \right)$$

### Restrição de Margem de Manutenção e Liquidação

A Binance utiliza tabelas escalonadas (*Notional Brackets*) onde a taxa de margem de manutenção $\text{MMR}_i(N_{i,t})$ e o montante de dedução $\text{MA}_i(N_{i,t})$ dependem do valor nocional $N_{i,t} = \vert{}q_{i,t}\vert{} \cdot P_{i,t}^{\text{mark}}$:

$$\text{MM}_t^{\text{USDT}} = \sum_{i} \left[ N_{i,t} \cdot \text{MMR}_i(N_{i,t}) - \text{MA}_i(N_{i,t}) \right]$$

O motor de simulação aplica dois **gates rígidos de solvência** a cada barra:

1. **Gate de Alocação (Pré-Ordem):** Impede abertura ou aumento de posição se a margem inicial requerida exceder o saldo disponível:

$$\sum_{i} \frac{N_{i,t}}{L_i^{\max}} \le 0{,}85 \cdot E_t^{\text{USDT}}$$



(mantém 15% de colchão livre contra oscilações intrabarra).
2. **Gate de Liquidação (Invariante de Falência):** Se em qualquer barra (avaliando *High/Low* do *Mark Price* no pior caso intrabarra) ocorrer:

$$E_t^{\text{USDT}} \le \text{MM}_t^{\text{USDT}}$$



a simulação dispara liquidação forçada, aplica a taxa de liquidação da Binance (*Insurance Clearance Fee*), zera o portfólio e marca a campanha como **`INSOLVENCY_DISQUALIFIED`**.

---

## 4. Conversão Cambial BRL/USDT e Tributação (Estágio 09)

Para comparar um capital inicial $C_0^{\text{BRL}}$ investido na data $t_0$ até $t_1$ em igualdade de condições com o `TESOURO_SELIC_NET_BRL`, o Estágio 09 modela os custos de entrada/saída de moeda e decompõe o efeito cambial.

### A. Fluxo de Entrada ($t_0$) e Saída ($t_1$)

Na data $t_0$, o capital $C_0^{\text{BRL}}$ é transferido via PIX (custo zero) e convertido para USDT no livro spot `USDTBRL` da Binance:

$$E_{t_0}^{\text{USDT}} = \frac{C_0^{\text{BRL}}}{S_{t_0}^{\text{ask}} \cdot (1 + \phi_{\text{spot}})} - \kappa_{\text{transfer}}$$

Onde $S_{t_0}^{\text{ask}}$ é o preço *ask* efetivo (incluindo impacto de livro caso $C_0^{\text{BRL}}$ seja elevado) e $\phi_{\text{spot}} = 0{,}001$ (taxa spot padrão de 0,10%).

Ao final da janela $t_1$, o patrimônio final bruto em BRL antes de impostos é:

$$C_{t_1}^{\text{BRL, bruto}} = E_{t_1}^{\text{USDT}} \cdot S_{t_1}^{\text{bid}} \cdot (1 - \phi_{\text{spot}})$$

### B. Tributação Brasileira sobre Ganhos Líquidos

Aplicando a tributação sobre rendimentos/ganhos de capital no exterior e criptoativos (alíquota $\tau_{\text{IR}} = 15\%$ sobre o ganho líquido positivo apurado em BRL na liquidação/período fiscal, sem compensação de prejuízo fora das regras vigentes):

$$G^{\text{BRL}} = \max\left(0,\; C_{t_1}^{\text{BRL, bruto}} - C_0^{\text{BRL}}\right)$$

$$C_{t_1}^{\text{BRL, líq}} = C_{t_1}^{\text{BRL, bruto}} - \tau_{\text{IR}} \cdot G^{\text{BRL}}$$

O retorno líquido realizado total em BRL (**Unhedged**) é:

$$R_{\text{Artifact, Unhedged}}^{\text{BRL}} = \frac{C_{t_1}^{\text{BRL, líq}}}{C_0^{\text{BRL}}} - 1$$

---

## 5. Decomposição Hedged vs. Unhedged ($\Delta R$ Puro vs. Exposto)

Para evitar que a valorização do dólar mascare uma estratégia medíocre (ou que a queda do dólar esconda uma boa estratégia durante a pesquisa), o Estágio 09 calcula **dois excessos de retorno simultâneos**.

### A. Métrica 1: Excesso de Retorno Realizado ($\Delta R_{\text{Unhedged}}^{\text{BRL}}$)

Mede o resultado efetivo no bolso do investidor brasileiro caso ele deixe o capital em USDT sem trava cambial:

$$\Delta R_{\text{Unhedged}}^{\text{BRL}} = R_{\text{Artifact, Unhedged}}^{\text{BRL}} - R_{\text{TESOURO\_SELIC\_NET\_BRL}}(t_0, t_1)$$

### B. Métrica 2: Excesso de Retorno com Hedge Cambial ($\Delta R_{\text{Hedged}}^{\text{BRL}}$)

Simula o travamento da exposição USD/BRL via contrato futuro de Dólar (WDO/DOL na B3) ou *NDF* sintético, onde o custo ou ganho do *hedge* é determinado pela **paridade coberta da taxa de juros** (diferencial entre a taxa doméstica `SELIC_EFFECTIVE_BRL` e a taxa livre de risco em dólar $r^{\text{USD}}$, como *SOFR* ou *Treasury Bill* de curto prazo):

$$1 + R_{\text{Carry}}^{\text{BRL/USD}}(t_0, t_1) \approx \frac{1 + R_{\text{SELIC\_EFFECTIVE}}(t_0, t_1)}{1 + R_{\text{SOFR}}(t_0, t_1)}$$

Matematicamente, ao cobrir o principal em dólar, o retorno bruto em BRL converge para o retorno operacional em USDT somado ao diferencial de juros (cupom cambial) e subtraído do custo de rolagem do *hedge* ($\psi_{\text{hedge}} \approx 0{,}30\%$ a $0{,}60\%$ a.a. de custos operacionais/margem na B3):

$$R_{\text{Artifact, Hedged}}^{\text{BRL, bruto}} = \left(1 + R_{\text{Strategy}}^{\text{USDT}}\right) \cdot \left(1 + R_{\text{Carry}}^{\text{BRL/USD}}\right) \cdot (1 - \psi_{\text{hedge}}) - 1$$

Após aplicar a mesma alíquota de IR ($\tau_{\text{IR}} = 15\%$) sobre o ganho líquido em BRL, obtém-se $R_{\text{Artifact, Hedged}}^{\text{BRL, líq}}$ e:

$$\Delta R_{\text{Hedged}}^{\text{BRL}} = R_{\text{Artifact, Hedged}}^{\text{BRL, líq}} - R_{\text{TESOURO\_SELIC\_NET\_BRL}}(t_0, t_1)$$

### Regra de Decisão no Gate do Estágio 09

* **Para Aprovação Científica do Alpha:** Exige-se $\Delta R_{\text{Hedged}}^{\text{BRL}} \ge \pi_{\text{risco}}(t_0, t_1)$ (equivalente aos **6,70 p.p. a.a.** sobre o Tesouro Selic líquido). Isso prova que a estratégia gera valor real acima do custo de oportunidade do capital em Reais **sem depender de apostas direcionais no câmbio**.
* **Para Gestão de Tesouraria na Execução:** O relatório de qualificação exibe $\Delta R_{\text{Unhedged}}^{\text{BRL}}$ e $\Delta R_{\text{Hedged}}^{\text{BRL}}$ lado a lado, permitindo decidir se o capital alocado no Trader Bot operará com caixa em USDT puro ou com *hedge* proporcional em WDO na B3.

---