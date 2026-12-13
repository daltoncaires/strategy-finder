"""Live drift controller: authentication, golden-vector parity and kill-switch."""

from __future__ import annotations

import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from strategy_finder.adapters.ssh_signer import (
    CryptographicSignatureError,
    SshManifestSigner,
)
from strategy_finder.domain.state_machine import CampaignContext, CampaignState
from strategy_finder.runtime.live_drift_controller import (
    BotExecutionMode,
    LiveArtifactGuardController,
    TradeTelemetryEvent,
)
from strategy_finder.stages.s06_declarative_compiler import CompiledManifestSpec
from strategy_finder.stages.s10_decision_knowledge import Stage10DecisionKnowledge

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
        self, spec: CompiledManifestSpec, timestamp_utc: datetime, symbol: str
    ) -> tuple[dict[str, float], float, str]:
        return {"ret_1b": 0.012500 + self._drift}, 0.120000, "LONG"

    async def flatten_all_positions_reduce_only(self, artifact_id: str) -> list[str]:
        self.flattened_artifacts.append(artifact_id)
        return ["order_reduce_only_991"]


class FakeGovernanceAlertPort:
    def __init__(self) -> None:
        self.halted_reports: list[dict[str, Any]] = []

    async def report_artifact_halted(
        self, artifact_id: str, reason_code: str, diagnostics: dict[str, Any]
    ) -> None:
        self.halted_reports.append(
            {
                "artifact_id": artifact_id,
                "reason_code": reason_code,
                "diagnostics": diagnostics,
            }
        )


@pytest.fixture()
def ssh_test_signer(tmp_path: Path) -> SshManifestSigner:
    priv_key = tmp_path / "id_ed25519_test"
    subprocess.run(
        ["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(priv_key)],
        check=True,
        capture_output=True,
    )
    pub_key = (tmp_path / "id_ed25519_test.pub").read_text(encoding="utf-8").strip()
    allowed = tmp_path / "allowed_signers"
    allowed.write_text(
        f"strategy-finder-compiler@local {pub_key}\ndalton@operator {pub_key}\n",
        encoding="utf-8",
    )
    return SshManifestSigner(private_key_path=priv_key, allowed_signers_file=allowed)


def test_production_mode_rejects_missing_human_ratification(
    ssh_test_signer: SshManifestSigner, tmp_path: Path
) -> None:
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
    with pytest.raises(CryptographicSignatureError, match="co-signature"):
        controller.load_and_arm_manifest(
            manifest_yaml=yaml_prod,
            compiler_sig=compiler_sig,
            prod_ratification_sig=None,
            initial_equity_usdt=10_000.0,
        )


def test_golden_vector_divergence_blocks_startup(
    ssh_test_signer: SshManifestSigner, tmp_path: Path
) -> None:
    yaml_shadow = SAMPLE_MANIFEST_YAML.format(lifecycle_state="SHADOW_INCUBATION")
    compiler_sig = ssh_test_signer.sign_manifest(yaml_shadow)
    controller = LiveArtifactGuardController(
        signer=ssh_test_signer,
        bot_engine=FakeBotEngine(parity_drift=5e-4),
        governance_port=FakeGovernanceAlertPort(),
        lock_dir=tmp_path / "locks",
    )
    with pytest.raises(RuntimeError, match="parity failure"):
        controller.load_and_arm_manifest(
            manifest_yaml=yaml_shadow,
            compiler_sig=compiler_sig,
            prod_ratification_sig=None,
            initial_equity_usdt=10_000.0,
        )


@pytest.mark.asyncio
async def test_page_hinkley_cusum_triggers_flatten_and_lock(
    ssh_test_signer: SshManifestSigner, tmp_path: Path
) -> None:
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

    equity = 10_000.0
    halted = False
    for _ in range(15):
        equity *= 0.996
        healthy = await controller.on_trade_telemetry(
            TradeTelemetryEvent(
                timestamp_utc=datetime.now(UTC),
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


class _FakeManifestBuilder:
    async def build_manifest_yaml(self, ctx: CampaignContext) -> str:
        return SAMPLE_MANIFEST_YAML.format(lifecycle_state="SHADOW_INCUBATION")


@pytest.mark.asyncio
async def test_stage10_signs_manifest_and_admits_to_shadow(
    ssh_test_signer: SshManifestSigner,
) -> None:
    stage = Stage10DecisionKnowledge(
        manifest_builder=_FakeManifestBuilder(), signer=ssh_test_signer
    )
    ctx = CampaignContext(
        campaign_id=uuid4(),
        hypothesis_id=uuid4(),
        current_state=CampaignState.ECONOMICALLY_QUALIFIED,
        last_evidence_hash="0" * 64,
        initial_capital_brl=50_000.0,
        allocated_compute_budget_sec=3600,
        consumed_compute_sec=0.0,
    )
    outcome = await stage.execute(ctx)
    assert outcome.next_state == CampaignState.ADMITTED_SHADOW
    assert len(outcome.evidence_payload["manifest_sha256"]) == 64
    assert outcome.evidence_payload["deployment_stage"] == "SHADOW_INCUBATION"
