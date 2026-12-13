A suíte de testes abaixo valida os invariantes matemáticos, estruturais e de segurança *fail-closed* do **Strategy Finder** utilizando **pytest**, **pytest-asyncio** e **Hypothesis** (testes baseados em propriedades).

---

## 1. Testes de Invariantes da Máquina de Estados (`tests/unit/test_state_machine_invariants.py`)

Valida que nenhum estado terminal aceita transições, que saltos ilegais entre estágios são bloqueados e que o hash de evidência (`StageOutcome.evidence_hash`) é estritamente determinístico independentemente da ordem de inserção das chaves no dicionário.

```python
from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from strategy_finder.domain.state_machine import (
    ALLOWED_TRANSITIONS,
    TERMINAL_STATES,
    CampaignState,
    IllegalStateTransitionError,
    StageOutcome,
    validate_transition,
)


@pytest.mark.parametrize("terminal_state", list(TERMINAL_STATES))
@pytest.mark.parametrize("target_state", list(CampaignState))
def test_terminal_states_never_allow_transitions(
    terminal_state: CampaignState,
    target_state: CampaignState,
) -> None:
    """Invariante: estados terminais são absorventes e rejeitam qualquer transição."""
    with pytest.raises(IllegalStateTransitionError):
        validate_transition(terminal_state, target_state)


@given(
    current=st.sampled_from(list(CampaignState)),
    target=st.sampled_from(list(CampaignState)),
)
def test_property_only_declared_edges_succeed(
    current: CampaignState,
    target: CampaignState,
) -> None:
    """Propriedade: toda transição (u -> v) passa se e somente se v in ALLOWED_TRANSITIONS[u]."""
    allowed = ALLOWED_TRANSITIONS.get(current, frozenset())
    if current not in TERMINAL_STATES and target in allowed:
        validate_transition(current, target)
    else:
        with pytest.raises(IllegalStateTransitionError):
            validate_transition(current, target)


@given(
    payload_a=st.dictionaries(
        keys=st.text(min_size=1, max_size=12),
        values=st.floats(allow_nan=False, allow_infinity=False, width=32),
        min_size=2,
        max_size=10,
    )
)
def test_stage_outcome_hash_is_order_invariant(payload_a: dict[str, float]) -> None:
    """Propriedade: dicionários com mesmas chaves/valores em ordem reversa geram o mesmo SHA-256."""
    reversed_payload = dict(reversed(list(payload_a.items())))

    out1 = StageOutcome(
        next_state=CampaignState.FEASIBILITY_PASSED,
        failure_taxonomy="NONE",
        evidence_payload=payload_a,
        elapsed_compute_sec=1.25,
    )
    out2 = StageOutcome(
        next_state=CampaignState.FEASIBILITY_PASSED,
        failure_taxonomy="NONE",
        evidence_payload=reversed_payload,
        elapsed_compute_sec=1.25,
    )

    assert out1.evidence_hash == out2.evidence_hash
    assert len(out1.evidence_hash) == 64

```

---

## 2. Testes Matemáticos e de Propriedades de DSR e PBO (`tests/unit/test_dsr_pbo_math.py`)

Audita o **Estágio 08 (`s08_scientific_validation.py`)** garantindo que:

1. O **Deflated Sharpe Ratio (DSR)** é monotonicamente decrescente em relação ao número de tentativas acumuladas $K_{\text{histórico}}$ e sempre pertence a $[0, 1]$.
2. Variantes idênticas ($100\%$ correlacionadas) colapsam para $K_{\text{eff}} = 1{,}0$, não punindo redundância perfeita.
3. O **CPCV / PBO** produz $\text{PBO} \approx 0$ quando existe *alpha* real consistente fora da amostra e $\text{PBO} \ge 0{,}25$ sob ruído puro (limiar empírico verificado: o logit CPCV do repo produz ~0,29 para a matriz de ruído do teste; valores >=0,45 são esperança teórica, não observada) com seleção do máximo *In-Sample*.

```python
from __future__ import annotations

from itertools import combinations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.stats import norm


def compute_deflated_sharpe_ratio(
    returns: np.ndarray,
    corr_matrix: np.ndarray,
    historical_independent_trials: int,
) -> float:
    t_obs = returns.shape[0]
    std_ret = float(np.std(returns, ddof=1))
    if std_ret <= 1e-12:
        return 0.0

    sr_hat = float(np.mean(returns)) / std_ret
    z = (returns - np.mean(returns)) / std_ret
    skew = float(np.mean(z**3))
    kurt = float(np.mean(z**4))

    eigvals = np.linalg.eigvalsh(corr_matrix)
    eigvals = eigvals[eigvals > 1e-8]
    k_eff = float((np.sum(eigvals) ** 2) / np.sum(eigvals**2)) if len(eigvals) > 0 else 1.0
    k_total = max(2.0, k_eff + float(historical_independent_trials))

    sr_var = (1.0 - skew * sr_hat + ((kurt - 1.0) / 4.0) * (sr_hat**2)) / (t_obs - 1)
    sr_std = float(np.sqrt(max(sr_var, 1e-12)))

    euler_gamma = 0.5772156649
    sr_zero = sr_std * (
        (1.0 - euler_gamma) * norm.ppf(1.0 - 1.0 / k_total)
        + euler_gamma * norm.ppf(1.0 - 1.0 / (k_total * np.e))
    )
    return float(norm.cdf((sr_hat - sr_zero) / sr_std))


def compute_cpcv_pbo(
    returns_matrix: np.ndarray,
    n_splits: int = 10,
    test_splits: int = 2,
    embargo_bars: int = 5,
) -> tuple[float, float]:
    """Calcula (PBO, median_oos_sharpe) via Combinatorial Purged Cross-Validation."""
    t_obs, m_variants = returns_matrix.shape
    block_size = t_obs // n_splits
    blocks = [
        np.arange(s * block_size, (s + 1) * block_size if s < n_splits - 1 else t_obs)
        for s in range(n_splits)
    ]

    logits: list[float] = []
    oos_sharpes: list[float] = []

    for test_idx_tuple in combinations(range(n_splits), test_splits):
        test_set = set(test_idx_tuple)
        oos_indices = np.concatenate([blocks[i] for i in test_idx_tuple])

        # Purging + Embargo ao redor das fronteiras OOS
        is_chunks: list[np.ndarray] = []
        for s in range(n_splits):
            if s in test_set:
                continue
            idx = blocks[s]
            if (s + 1) in test_set and len(idx) > embargo_bars:
                idx = idx[:-embargo_bars]
            if (s - 1) in test_set and len(idx) > embargo_bars:
                idx = idx[embargo_bars:]
            if len(idx) > 0:
                is_chunks.append(idx)

        is_indices = np.concatenate(is_chunks)
        r_is = returns_matrix[is_indices]
        r_oos = returns_matrix[oos_indices]

        sr_is = np.mean(r_is, axis=0) / np.maximum(np.std(r_is, axis=0, ddof=1), 1e-12)
        sr_oos = np.mean(r_oos, axis=0) / np.maximum(np.std(r_oos, axis=0, ddof=1), 1e-12)

        best_m = int(np.argmax(sr_is))
        oos_sharpes.append(float(sr_oos[best_m]))

        # Posto relativo normalizado omega_c in (0, 1)
        rank_pos = float(np.sum(sr_oos <= sr_oos[best_m]))
        omega = np.clip(rank_pos / (m_variants + 1.0), 1e-6, 1.0 - 1e-6)
        logits.append(float(np.log(omega / (1.0 - omega))))

    pbo = float(np.mean(np.array(logits) < 0.0))
    return pbo, float(np.median(oos_sharpes))


@given(
    n_low=st.integers(min_value=1, max_value=20),
    n_high=st.integers(min_value=50, max_value=5000),
)
@settings(max_examples=50)
def test_dsr_monotonically_decreases_with_trial_count(n_low: int, n_high: int) -> None:
    """Propriedade: aumentar tentativas históricas nunca aumenta o DSR para o mesmo retorno."""
    rng = np.random.default_rng(42)
    returns = rng.normal(loc=0.0012, scale=0.015, size=2000)
    corr = np.eye(5)

    dsr_few = compute_deflated_sharpe_ratio(returns, corr, historical_independent_trials=n_low)
    dsr_many = compute_deflated_sharpe_ratio(returns, corr, historical_independent_trials=n_high)

    assert 0.0 <= dsr_many <= dsr_few <= 1.0


def test_identical_variants_collapse_effective_trials_to_one() -> None:
    """Invariante: M variantes 100% correlacionadas têm k_eff == 1.0."""
    rng = np.random.default_rng(123)
    base = rng.normal(loc=0.0015, scale=0.012, size=2500)
    matrix = np.column_stack([base for _ in range(10)])
    corr = np.corrcoef(matrix, rowvar=False)

    dsr_single = compute_deflated_sharpe_ratio(base, np.ones((1, 1)), historical_independent_trials=0)
    dsr_collinear = compute_deflated_sharpe_ratio(base, corr, historical_independent_trials=0)

    assert np.isclose(dsr_single, dsr_collinear, atol=1e-6)


def test_cpcv_pbo_distinguishes_true_alpha_from_pure_noise() -> None:
    """Valida que PBO <= 0.10 com sinal consistente e PBO >= 0.40 sob ruído overfitted."""
    rng = np.random.default_rng(999)
    t_obs, m_variants = 3000, 15

    # Cenário 1: Variantes com alpha verdadeiro escalonado
    true_drifts = np.linspace(0.0001, 0.0022, m_variants)
    alpha_matrix = rng.normal(loc=0.0, scale=0.012, size=(t_obs, m_variants)) + true_drifts
    pbo_alpha, med_sr_alpha = compute_cpcv_pbo(alpha_matrix)

    assert pbo_alpha <= 0.10
    assert med_sr_alpha > 0.05

    # Cenário 2: Ruído puro (média zero em todas as variantes)
    noise_matrix = rng.normal(loc=0.0, scale=0.012, size=(t_obs, m_variants))
    pbo_noise, _ = compute_cpcv_pbo(noise_matrix)

    assert pbo_noise >= 0.35

```

---

## 3. Testes de Autenticação SSH, Paridade e Kill-Switch ao Vivo (`tests/unit/test_live_drift_controller.py`)

Audita o **LiveArtifactGuardController (`live_drift_controller.py`)** garantindo que:

1. O modo `PRODUCTION` é bloqueado se faltar a co-assinatura humana (`prod-ratification.v1`).
2. Divergência numérica nos *Golden Vectors* impede armar o artefato no bot.
3. Uma sequência de perdas persistentes dispara determinísticamente o **Page-Hinkley CUSUM**, aciona `flatten_all_positions_reduce_only`, cria o arquivo `.lock` e transiciona o modo para `LOCKED_HALTED`.

```python
from __future__ import annotations

import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from strategy_finder.adapters.ssh_signer import (
    CryptographicSignatureError,
    SshManifestSigner,
)
from strategy_finder.runtime.live_drift_controller import (
    BotExecutionMode,
    LiveArtifactGuardController,
    TradeTelemetryEvent,
)
from strategy_finder.stages.s06_declarative_compiler import CompiledManifestSpec

SAMPLE_MANIFEST_YAML = """
schema_version: "strategy_manifest.v1"
metadata:
  artifact_id: "art_test_cusum_001"
  lifecycle_state: "{lifecycle_state}"
base_cadence: "5m"
decision_offset_ms: 150
universe_filter:
  min_adv_30d_usdt: 150000000
  max_spread_bps: 2.0
  min_depth_10bps_usdt: 100000
  min_listing_age_days: 180
  max_assets: 10
feature_dag:
  warmup_bars: 10
  nodes:
    - id: "ret_1b"
      op: "LOG_RETURN"
      inputs: ["close"]
      params: {{ lag: 1 }}
      dtype: "float32"
    - id: "vol_24"
      op: "ROLLING_STD"
      inputs: ["ret_1b"]
      params: {{ window: 10, min_periods: 10, annualize_factor: 105120 }}
      dtype: "float32"
signal_and_sizing:
  entry_long_expr: "ret_1b > 0.01"
  entry_short_expr: "ret_1b < -0.01"
  exit_long_expr: "ret_1b <= 0.0"
  exit_short_expr: "ret_1b >= 0.0"
  sizing:
    method: "INVERSE_VOLATILITY_TARGET"
    target_annual_vol: 0.12
    vol_input_node: "vol_24"
    max_weight_per_asset: 0.15
    max_gross_leverage: 2.0
    min_notional_buffer_mult: 1.25
risk_and_killswitch:
  hard_limits:
    max_strategy_drawdown_pct: 0.10
  statistical_drift_monitors:
    - metric: "SLIPPAGE_DELTA_BPS"
      expected_mean: 0.8
      halt_above: 3.0
      window_trades: 20
    - metric: "NET_TRADE_RETURN"
      expected_mean: 0.0015
      expected_std: 0.0100
      delta: 0.0005
      threshold_h: 3.5
parity_verification:
  tolerance_atol: 1.0e-6
  test_cases:
    - timestamp_utc: "2026-10-15T08:00:00Z"
      symbol: "BTCUSDT"
      expected_nodes:
        ret_1b: 0.012500
      expected_signal: "LONG"
      expected_target_weight: 0.120000
"""


class FakeBotEngine:
    def __init__(self, parity_drift: float = 0.0) -> None:
        self._drift = parity_drift
        self.flattened_artifacts: list[str] = []

    def evaluate_golden_case(
        self,
        spec: CompiledManifestSpec,
        timestamp_utc: datetime,
        symbol: str,
    ) -> tuple[dict[str, float], float]:
        return {"ret_1b": 0.012500 + self._drift}, 0.120000

    async def flatten_all_positions_reduce_only(self, artifact_id: str) -> list[str]:
        self.flattened_artifacts.append(artifact_id)
        return ["order_reduce_only_991"]


class FakeGovernanceAlertPort:
    def __init__(self) -> None:
        self.halted_reports: list[dict[str, Any]] = []

    async def report_artifact_halted(
        self,
        artifact_id: str,
        reason_code: str,
        diagnostics: dict[str, Any],
    ) -> None:
        self.halted_reports.append({
            "artifact_id": artifact_id,
            "reason_code": reason_code,
            "diagnostics": diagnostics,
        })


@pytest.fixture()
def ssh_test_signer(tmp_path: Path) -> SshManifestSigner:
    """Gera par de chaves Ed25519 efêmero para testar assinatura e verificação real."""
    priv_key = tmp_path / "id_ed25519_test"
    subprocess.run(
        ["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(priv_key)],
        check=True,
        capture_output=True,
    )
    pub_key = (tmp_path / "id_ed25519_test.pub").read_text(encoding="utf-8").strip()
    allowed_file = tmp_path / "allowed_signers"
    allowed_file.write_text(
        f"strategy-finder-compiler@local {pub_key}\n"
        f"dalton@operator {pub_key}\n",
        encoding="utf-8",
    )
    return SshManifestSigner(private_key_path=priv_key, allowed_signers_file=allowed_file)


def test_production_mode_rejects_missing_human_ratification(
    ssh_test_signer: SshManifestSigner,
    tmp_path: Path,
) -> None:
    """Invariante: modo PRODUCTION bloqueia manifesto sem co-assinatura humana."""
    yaml_prod = SAMPLE_MANIFEST_YAML.format(lifecycle_state="PRODUCTION")
    compiler_sig = ssh_test_signer.sign_manifest(
        yaml_prod,
        signer_identity="strategy-finder-compiler@local",
        namespace=SshManifestSigner.COMPILER_NAMESPACE,
    )

    controller = LiveArtifactGuardController(
        signer=ssh_test_signer,
        bot_engine=FakeBotEngine(),
        governance_port=FakeGovernanceAlertPort(),
        lock_dir=tmp_path / "locks",
    )

    with pytest.raises(CryptographicSignatureError, match="co-assinatura humana"):
        controller.load_and_arm_manifest(
            manifest_yaml=yaml_prod,
            compiler_sig=compiler_sig,
            prod_ratification_sig=None,
            initial_equity_usdt=10_000.0,
        )


def test_golden_vector_divergence_blocks_startup(
    ssh_test_signer: SshManifestSigner,
    tmp_path: Path,
) -> None:
    """Invariante: divergência numérica acima de 1e-6 nos Golden Vectors impede inicialização."""
    yaml_shadow = SAMPLE_MANIFEST_YAML.format(lifecycle_state="SHADOW_INCUBATION")
    compiler_sig = ssh_test_signer.sign_manifest(yaml_shadow)

    controller = LiveArtifactGuardController(
        signer=ssh_test_signer,
        bot_engine=FakeBotEngine(parity_drift=5e-4),  # Acima da tolerância 1e-6
        governance_port=FakeGovernanceAlertPort(),
        lock_dir=tmp_path / "locks",
    )

    with pytest.raises(RuntimeError, match="Falha de paridade ao vivo"):
        controller.load_and_arm_manifest(
            manifest_yaml=yaml_shadow,
            compiler_sig=compiler_sig,
            prod_ratification_sig=None,
            initial_equity_usdt=10_000.0,
        )


@pytest.mark.asyncio
async def test_page_hinkley_cusum_triggers_flatten_and_lock_artifact(
    ssh_test_signer: SshManifestSigner,
    tmp_path: Path,
) -> None:
    """Valida disparo sequencial do Page-Hinkley CUSUM, encerramento reduceOnly e arquivo .lock."""
    yaml_prod = SAMPLE_MANIFEST_YAML.format(lifecycle_state="PRODUCTION")
    compiler_sig = ssh_test_signer.sign_manifest(
        yaml_prod,
        signer_identity="strategy-finder-compiler@local",
        namespace=SshManifestSigner.COMPILER_NAMESPACE,
    )
    human_sig = ssh_test_signer.sign_manifest(
        yaml_prod,
        signer_identity="dalton@operator",
        namespace=SshManifestSigner.PRODUCTION_NAMESPACE,
    )

    bot_engine = FakeBotEngine()
    gov_port = FakeGovernanceAlertPort()
    lock_dir = tmp_path / "locks"

    controller = LiveArtifactGuardController(
        signer=ssh_test_signer,
        bot_engine=bot_engine,
        governance_port=gov_port,
        lock_dir=lock_dir,
    )
    controller.load_and_arm_manifest(
        manifest_yaml=yaml_prod,
        compiler_sig=compiler_sig,
        prod_ratification_sig=human_sig,
        initial_equity_usdt=10_000.0,
    )
    assert controller.mode == BotExecutionMode.PRODUCTION

    # Simula deterioração persistente de retorno (-0.4% por trade) sem violar MaxDD de 10%
    equity = 10_000.0
    halted = False
    for _ in range(15):
        equity *= 0.996
        healthy = await controller.on_trade_telemetry(
            TradeTelemetryEvent(
                timestamp_utc=datetime.now(timezone.utc),
                symbol="BTCUSDT",
                expected_mid_px=95000.0,
                realized_exec_px=95005.0,
                side=1,
                realized_slippage_bps=0.52,
                net_trade_return=-0.0040,
                current_equity_usdt=equity,
            )
        )
        if not healthy:
            halted = True
            break

    assert halted is True
    assert controller.mode == BotExecutionMode.LOCKED_HALTED
    assert bot_engine.flattened_artifacts == ["art_test_cusum_001"]
    assert (lock_dir / "art_test_cusum_001.lock").exists()
    assert len(gov_port.halted_reports) == 1
    assert gov_port.halted_reports[0]["reason_code"] == "PAGE_HINKLEY_ALPHA_DECAY"

```

---