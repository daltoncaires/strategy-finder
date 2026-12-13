"""Live drift controller: authentication, golden-vector parity and kill-switch."""

from __future__ import annotations

import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
import yaml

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


def _make_controller(
    signer: SshManifestSigner, tmp_path: Path, bot_engine: FakeBotEngine | None = None
) -> tuple[LiveArtifactGuardController, FakeGovernanceAlertPort]:
    gov = FakeGovernanceAlertPort()
    controller = LiveArtifactGuardController(
        signer=signer,
        bot_engine=bot_engine or FakeBotEngine(),
        governance_port=gov,
        lock_dir=tmp_path / "locks",
    )
    return controller, gov


def _shadow_yaml() -> str:
    return SAMPLE_MANIFEST_YAML.format(lifecycle_state="SHADOW_INCUBATION")


def _event(**overrides: object) -> TradeTelemetryEvent:
    base: dict[str, object] = {
        "timestamp_utc": datetime.now(UTC),
        "symbol": "BTCUSDT",
        "expected_mid_px": 95000.0,
        "realized_exec_px": 95005.0,
        "side": 1,
        "realized_slippage_bps": 0.52,
        "net_trade_return": 0.0,
        "current_equity_usdt": 10_000.0,
    }
    base.update(overrides)
    return TradeTelemetryEvent(**base)  # type: ignore[arg-type]


def test_controller_starts_locked_with_no_artifact(
    ssh_test_signer: SshManifestSigner, tmp_path: Path
) -> None:
    controller, _gov = _make_controller(ssh_test_signer, tmp_path)
    assert controller.mode == BotExecutionMode.LOCKED_HALTED
    assert controller.artifact_id == ""


def test_load_and_arm_rejects_active_safety_lock(
    ssh_test_signer: SshManifestSigner, tmp_path: Path
) -> None:
    lock_dir = tmp_path / "locks"
    lock_dir.mkdir(parents=True)
    (lock_dir / "art_test_cusum_001.lock").write_text("", encoding="utf-8")
    controller, _gov = _make_controller(ssh_test_signer, tmp_path)
    yaml_shadow = _shadow_yaml()
    sig = ssh_test_signer.sign_manifest(yaml_shadow)
    with pytest.raises(RuntimeError, match="active safety lock"):
        controller.load_and_arm_manifest(yaml_shadow, sig, None, 10_000.0)


def test_load_and_arm_rejects_wrong_compiler_namespace(
    ssh_test_signer: SshManifestSigner, tmp_path: Path
) -> None:
    controller, _gov = _make_controller(ssh_test_signer, tmp_path)
    yaml_shadow = _shadow_yaml()
    sig = ssh_test_signer.sign_manifest(
        yaml_shadow, namespace=SshManifestSigner.PRODUCTION_NAMESPACE
    )
    with pytest.raises(CryptographicSignatureError, match="Invalid compiler signature namespace"):
        controller.load_and_arm_manifest(yaml_shadow, sig, None, 10_000.0)


def test_load_and_arm_rejects_invalid_compiler_signature(
    ssh_test_signer: SshManifestSigner, tmp_path: Path
) -> None:
    controller, _gov = _make_controller(ssh_test_signer, tmp_path)
    yaml_shadow = _shadow_yaml()
    other_sig = ssh_test_signer.sign_manifest(
        yaml_shadow.replace("art_test_cusum_001", "art_other_001")
    )
    with pytest.raises(CryptographicSignatureError, match="Invalid compiler signature"):
        controller.load_and_arm_manifest(yaml_shadow, other_sig, None, 10_000.0)


def test_load_and_arm_rejects_wrong_ratification_namespace(
    ssh_test_signer: SshManifestSigner, tmp_path: Path
) -> None:
    controller, _gov = _make_controller(ssh_test_signer, tmp_path)
    yaml_prod = SAMPLE_MANIFEST_YAML.format(lifecycle_state="PRODUCTION")
    compiler_sig = ssh_test_signer.sign_manifest(
        yaml_prod, namespace=SshManifestSigner.COMPILER_NAMESPACE
    )
    human_sig = ssh_test_signer.sign_manifest(
        yaml_prod,
        signer_identity="dalton@operator",
        namespace=SshManifestSigner.COMPILER_NAMESPACE,
    )
    with pytest.raises(CryptographicSignatureError, match="Invalid human ratification namespace"):
        controller.load_and_arm_manifest(yaml_prod, compiler_sig, human_sig, 10_000.0)


def test_load_and_arm_rejects_non_executable_lifecycle(
    ssh_test_signer: SshManifestSigner, tmp_path: Path
) -> None:
    controller, _gov = _make_controller(ssh_test_signer, tmp_path)
    yaml_candidate = SAMPLE_MANIFEST_YAML.format(lifecycle_state="CANDIDATE")
    sig = ssh_test_signer.sign_manifest(yaml_candidate)
    with pytest.raises(ValueError, match="not executable"):
        controller.load_and_arm_manifest(yaml_candidate, sig, None, 10_000.0)


def test_load_and_arm_requires_both_monitors(
    ssh_test_signer: SshManifestSigner, tmp_path: Path
) -> None:
    controller, _gov = _make_controller(ssh_test_signer, tmp_path)
    broken = _shadow_yaml().replace('metric: "SLIPPAGE_DELTA_BPS"', 'metric: "UNKNOWN_METRIC"')
    sig = ssh_test_signer.sign_manifest(broken)
    with pytest.raises(ValueError, match="Incomplete manifest"):
        controller.load_and_arm_manifest(broken, sig, None, 10_000.0)


def test_parity_signal_mismatch_blocks_startup(
    ssh_test_signer: SshManifestSigner, tmp_path: Path
) -> None:
    class _WrongSignalEngine(FakeBotEngine):
        def evaluate_golden_case(
            self, spec: CompiledManifestSpec, timestamp_utc: datetime, symbol: str
        ) -> tuple[dict[str, float], float, str]:
            return {"ret_1b": 0.012500}, 0.120000, "SHORT"

    controller, _gov = _make_controller(ssh_test_signer, tmp_path, _WrongSignalEngine())
    yaml_shadow = _shadow_yaml()
    sig = ssh_test_signer.sign_manifest(yaml_shadow)
    with pytest.raises(RuntimeError, match="at signal"):
        controller.load_and_arm_manifest(yaml_shadow, sig, None, 10_000.0)


def test_parity_weight_mismatch_blocks_startup(
    ssh_test_signer: SshManifestSigner, tmp_path: Path
) -> None:
    class _WrongWeightEngine(FakeBotEngine):
        def evaluate_golden_case(
            self, spec: CompiledManifestSpec, timestamp_utc: datetime, symbol: str
        ) -> tuple[dict[str, float], float, str]:
            return {"ret_1b": 0.012500}, 0.500000, "LONG"

    controller, _gov = _make_controller(ssh_test_signer, tmp_path, _WrongWeightEngine())
    yaml_shadow = _shadow_yaml()
    sig = ssh_test_signer.sign_manifest(yaml_shadow)
    with pytest.raises(RuntimeError, match="at target_weight"):
        controller.load_and_arm_manifest(yaml_shadow, sig, None, 10_000.0)


@pytest.mark.asyncio
async def test_telemetry_on_locked_controller_is_ignored(
    ssh_test_signer: SshManifestSigner, tmp_path: Path
) -> None:
    controller, gov = _make_controller(ssh_test_signer, tmp_path)
    assert await controller.on_trade_telemetry(_event()) is False
    assert gov.halted_reports == []


@pytest.mark.asyncio
async def test_drawdown_breach_locks_and_reports(
    ssh_test_signer: SshManifestSigner, tmp_path: Path
) -> None:
    controller, gov = _make_controller(ssh_test_signer, tmp_path)
    yaml_shadow = _shadow_yaml()
    sig = ssh_test_signer.sign_manifest(yaml_shadow)
    controller.load_and_arm_manifest(yaml_shadow, sig, None, 10_000.0)

    assert await controller.on_trade_telemetry(_event(current_equity_usdt=10_000.0)) is True
    assert await controller.on_trade_telemetry(_event(current_equity_usdt=8_000.0)) is False
    assert controller.mode == BotExecutionMode.LOCKED_HALTED
    assert gov.halted_reports[0]["reason_code"] == "DRAWDOWN_LIMIT_BREACHED"
    assert (tmp_path / "locks" / "art_test_cusum_001.lock").exists()


@pytest.mark.asyncio
async def test_telemetry_requires_armed_monitors(
    ssh_test_signer: SshManifestSigner, tmp_path: Path
) -> None:
    # Unreachable through the public arm path (arming sets mode and monitors
    # atomically and a fresh controller is LOCKED_HALTED, which returns
    # early); pin the defensive guard against a half-armed state.
    controller, _gov = _make_controller(ssh_test_signer, tmp_path)
    controller._mode = BotExecutionMode.SHADOW_INCUBATION
    with pytest.raises(RuntimeError, match="not armed"):
        await controller.on_trade_telemetry(_event())


@pytest.mark.asyncio
async def test_slippage_drift_locks_and_reports(
    ssh_test_signer: SshManifestSigner, tmp_path: Path
) -> None:
    controller, gov = _make_controller(ssh_test_signer, tmp_path)
    yaml_shadow = _shadow_yaml()
    sig = ssh_test_signer.sign_manifest(yaml_shadow)
    controller.load_and_arm_manifest(yaml_shadow, sig, None, 10_000.0)

    healthy = True
    for _ in range(15):
        healthy = await controller.on_trade_telemetry(_event(realized_slippage_bps=5.0))
        if not healthy:
            break

    assert healthy is False
    assert controller.mode == BotExecutionMode.LOCKED_HALTED
    assert gov.halted_reports[0]["reason_code"] == "LIVE_SLIPPAGE_DRIFT"


def test_load_and_arm_rejects_invalid_human_signature(
    ssh_test_signer: SshManifestSigner, tmp_path: Path
) -> None:
    controller, _gov = _make_controller(ssh_test_signer, tmp_path)
    yaml_prod = SAMPLE_MANIFEST_YAML.format(lifecycle_state="PRODUCTION")
    compiler_sig = ssh_test_signer.sign_manifest(
        yaml_prod, namespace=SshManifestSigner.COMPILER_NAMESPACE
    )
    human_sig = ssh_test_signer.sign_manifest(
        yaml_prod.replace("art_test_cusum_001", "art_other_001"),
        signer_identity="dalton@operator",
        namespace=SshManifestSigner.PRODUCTION_NAMESPACE,
    )
    with pytest.raises(CryptographicSignatureError, match="Invalid human signature"):
        controller.load_and_arm_manifest(yaml_prod, compiler_sig, human_sig, 10_000.0)


def test_load_and_arm_requires_golden_parity_cases(
    ssh_test_signer: SshManifestSigner, tmp_path: Path
) -> None:
    controller, _gov = _make_controller(ssh_test_signer, tmp_path)
    document = yaml.safe_load(_shadow_yaml())
    document["parity_verification"]["test_cases"] = []
    yaml_no_cases = yaml.safe_dump(document, sort_keys=False)
    sig = ssh_test_signer.sign_manifest(yaml_no_cases)
    with pytest.raises(RuntimeError, match="no golden parity cases"):
        controller.load_and_arm_manifest(yaml_no_cases, sig, None, 10_000.0)


@pytest.mark.asyncio
async def test_drawdown_measured_from_updated_peak(
    ssh_test_signer: SshManifestSigner, tmp_path: Path
) -> None:
    controller, gov = _make_controller(ssh_test_signer, tmp_path)
    yaml_shadow = _shadow_yaml()
    sig = ssh_test_signer.sign_manifest(yaml_shadow)
    controller.load_and_arm_manifest(yaml_shadow, sig, None, 10_000.0)

    assert await controller.on_trade_telemetry(_event(current_equity_usdt=11_000.0)) is True
    # 9500 is only -5% from arm equity but -13.6% from the updated peak.
    assert await controller.on_trade_telemetry(_event(current_equity_usdt=9_500.0)) is False
    assert gov.halted_reports[0]["reason_code"] == "DRAWDOWN_LIMIT_BREACHED"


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
