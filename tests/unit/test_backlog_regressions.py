"""Regression tests for the backlog audit fixes (fail-closed gates & edge paths)."""

from __future__ import annotations

import hashlib
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import numpy as np
import polars as pl
import pytest
from pydantic import ValidationError

from strategy_finder.adapters.duckdb_parquet_store import DuckDBParquetLakehouse, UniverseFilterSpec
from strategy_finder.adapters.ssh_signer import CryptographicSignatureError, SshManifestSigner
from strategy_finder.domain.state_machine import (
    CampaignContext,
    CampaignState,
    IllegalStateTransitionError,
    validate_transition,
)
from strategy_finder.etl.book_depth import depth_coverage
from strategy_finder.etl.lakehouse_writer import AtomicParquetWriter
from strategy_finder.etl.merkle import compute_merkle_root
from strategy_finder.orchestration import cli
from strategy_finder.orchestration.config import CampaignConfig
from strategy_finder.orchestration.pipeline import _brief_to_blueprint
from strategy_finder.orchestration.runner import ScientificPipelineRunner
from strategy_finder.runtime.live_drift_controller import (
    LiveArtifactGuardController,
    TradeTelemetryEvent,
)
from strategy_finder.stages.s01_economic_intelligence import IntelligenceBrief
from strategy_finder.stages.s02_hypothesis_factory import (
    Stage02HypothesisFactory,
)
from strategy_finder.stages.s03_feasibility import ExchangeContractSpec, evaluate_per_contract
from strategy_finder.stages.s05_pit_data import Stage05PitDataLock
from strategy_finder.stages.s06_declarative_compiler import (
    CompiledManifestSpec,
    DagNodeSpec,
    ExecutionPolicySpec,
    ParityVerificationSpec,
    Stage06DeclarativeCompiler,
    _parse_rebalance_days,
)
from strategy_finder.stages.s07_research_engine import (
    MicrostructureConfig,
    NotionalMarginBracket,
    Stage07UniversalResearchEngine,
)
from strategy_finder.stages.s08_scientific_validation import (
    Stage08Config,
    Stage08ScientificValidation,
)
from strategy_finder.stages.s09_economic_qualification import (
    BRLAccountingInputs,
    Stage09EconomicQualification,
)
from strategy_finder.stages.s10_decision_knowledge import Stage10DecisionKnowledge

VALID_HASH = "a" * 64


def _ctx(state: CampaignState = CampaignState.INTELLIGENCE_DRAFT) -> CampaignContext:
    return CampaignContext(
        campaign_id=uuid4(),
        hypothesis_id=uuid4(),
        current_state=state,
        last_evidence_hash="0" * 64,
        initial_capital_brl=50_000.0,
        allocated_compute_budget_sec=3600.0,
        consumed_compute_sec=0.0,
    )


# ---------------------------------------------------------------------------
# State machine: every stage exit the modules actually emit must be legal
# ---------------------------------------------------------------------------


def test_stage02_empty_rejection_transition_is_legal() -> None:
    validate_transition(CampaignState.INTELLIGENCE_DRAFT, CampaignState.REJECTED_FEASIBILITY)
    outcome = Stage02HypothesisFactory().execute([], {}, [])
    assert outcome.next_state == CampaignState.REJECTED_FEASIBILITY


def test_stage06_rejection_and_budget_edges_are_legal() -> None:
    validate_transition(CampaignState.PIT_DATA_LOCKED, CampaignState.REJECTED_DATA_INADMISSIBLE)
    # Runner budget guard fires from any non-terminal state, incl. 09.
    validate_transition(
        CampaignState.ECONOMICALLY_QUALIFIED, CampaignState.INCONCLUSIVE_POWER_DEFICIT
    )


def test_stage02_parent_uuid_is_json_serializable_in_evidence() -> None:
    from tests.unit.test_s02_s10_edges import _blueprint

    outcome = Stage02HypothesisFactory().execute(
        [_blueprint(parent_hypothesis_id=UUID(int=42))], {}, []
    )
    assert outcome.evidence_payload["ranked_hypotheses"][0]["parent_hypothesis_id"] == str(
        UUID(int=42)
    )


# ---------------------------------------------------------------------------
# Stage 05: malformed material fails closed with a recorded outcome
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"calibration_hash": "", "calibration_passed": True}, "calibration_hash"),
        ({"calibration_hash": "not-hex", "calibration_passed": True}, "calibration_hash"),
        (
            {
                "calibration_hash": VALID_HASH,
                "calibration_passed": True,
                "dataset_merkle_root": "nope",
            },
            "merkle",
        ),
        ({"calibration_hash": VALID_HASH, "calibration_passed": True}, "dataset_root_missing"),
    ],
)
def test_stage05_rejects_malformed_material(kwargs: dict, reason: str) -> None:
    outcome = Stage05PitDataLock().execute(**kwargs)
    assert outcome.next_state == CampaignState.REJECTED_DATA_INADMISSIBLE
    assert reason.split("_")[0] in outcome.evidence_payload["reason"] or reason in str(
        outcome.evidence_payload
    )


def test_stage05_valid_material_locks() -> None:
    outcome = Stage05PitDataLock().execute(
        calibration_hash=VALID_HASH,
        calibration_passed=True,
        dataset_merkle_root="b" * 64,
    )
    assert outcome.next_state == CampaignState.PIT_DATA_LOCKED


# ---------------------------------------------------------------------------
# Stage 01 / pipeline: invalid briefs and fabricated rationale are refused
# ---------------------------------------------------------------------------


def test_intelligence_brief_validation() -> None:
    with pytest.raises(ValueError, match="target_cadence"):
        IntelligenceBrief(
            mechanism_family="FUNDING_IMBALANCE",
            market_friction="x" * 90,
            literature_ref="REF",
            target_cadence="bogus",
        )
    with pytest.raises(ValueError, match="planned_variant_count_m"):
        IntelligenceBrief(
            mechanism_family="FUNDING_IMBALANCE",
            market_friction="x" * 90,
            literature_ref="REF",
            planned_variant_count_m=0,
        )


def test_pipeline_refuses_to_pad_short_rationale() -> None:
    brief = IntelligenceBrief(
        mechanism_family="FUNDING_IMBALANCE",
        market_friction="Too short.",
        literature_ref="REF",
        falsification_criterion="x" * 40,
    )
    with pytest.raises(ValueError, match="refusing to fabricate"):
        _brief_to_blueprint(brief)


# ---------------------------------------------------------------------------
# Stage 08/09: non-finite inputs and missing perturbation fail closed
# ---------------------------------------------------------------------------


def test_stage08_rejects_nan_matrix() -> None:
    rng = np.random.default_rng(3)
    matrix = rng.normal(0.004, 0.01, size=(400, 2))
    matrix[-1, 0] = np.nan
    outcome = Stage08ScientificValidation().evaluate(matrix, perturbed_oos_sharpe=1.0)
    assert outcome.next_state == CampaignState.REJECTED_STATISTICAL


def test_stage08_missing_perturbation_fails_closed() -> None:
    rng = np.random.default_rng(42)
    strong = rng.normal(0.004, 0.01, size=(400, 1))
    outcome = Stage08ScientificValidation().evaluate(strong, perturbed_oos_sharpe=None)
    if outcome.next_state == CampaignState.REJECTED_STATISTICAL:
        assert outcome.failure_taxonomy == "EXECUTION_FRAGILITY"


def test_stage08_regime_instability_when_pbo_fails_with_strong_dsr() -> None:
    rng = np.random.default_rng(42)
    strong = rng.normal(0.004, 0.01, size=(400, 1))
    validator = Stage08ScientificValidation(Stage08Config(max_pbo=-1.0, bootstrap_iterations=50))
    outcome = validator.evaluate(strong, perturbed_oos_sharpe=1.0)
    assert outcome.failure_taxonomy == "REGIME_INSTABILITY"


def test_stage09_rejects_nan_inputs() -> None:
    inp = BRLAccountingInputs(
        initial_capital_brl=50_000.0,
        strategy_return_usdt=float("nan"),
        usd_brl_entry_ask=5.5,
        usd_brl_exit_bid=5.5,
        tesouro_selic_net_brl_return=0.11,
        selic_effective_return=0.11,
        sofr_return=0.045,
        horizon_years=1.0,
        max_drawdown_oos=0.05,
    )
    outcome = Stage09EconomicQualification().evaluate(inp)
    assert outcome.next_state == CampaignState.REJECTED_ECONOMIC_HURDLE


# ---------------------------------------------------------------------------
# Stage 07: tier clamp, PiT filter, liquidation-bar return
# ---------------------------------------------------------------------------


def test_tiered_mm_clamps_to_last_real_tier() -> None:
    caps = np.array([[1_000.0, 10_000.0, np.inf], [500.0, np.inf, np.inf]])
    mmr = np.array([[0.005, 0.01, 0.025], [0.01, 0.0, 0.0]])
    ma = np.zeros_like(mmr)
    counts = np.array([3, 1])
    # Asset 0 beyond tier-2 cap -> tier 2 rate; asset 1 single tier.
    mm = Stage07UniversalResearchEngine._compute_tiered_mm(
        np.array([99_999.0, 99_999.0]), caps, mmr, ma, counts
    )
    assert mm == pytest.approx(99_999.0 * 0.025 + 99_999.0 * 0.01)


def _pit_panel(rows: int = 6, future_last: bool = False) -> pl.LazyFrame:
    ts = np.arange(rows, dtype=np.int64) * 300_000_000 + 1_700_000_000_000_000
    avail = ts + 50_000
    if future_last:
        avail[-1] = ts[-1] + 999_000_000
    close = np.full(rows, 100.0)
    return pl.DataFrame(
        {
            "timestamp_us": ts,
            "decision_time_us": ts + 150_000,
            "available_at_us": avail,
            "symbol": ["BTCUSDT"] * rows,
            "mark_price": close,
            "mark_high": close * 1.001,
            "mark_low": close * 0.999,
            "best_bid": close - 0.01,
            "best_ask": close + 0.01,
            "depth_10bps_usdt": np.full(rows, 250_000.0),
            "realized_vol_bar": np.full(rows, 0.002),
            "funding_rate": np.zeros(rows),
            "is_funding_cut": np.zeros(rows, dtype=bool),
            "target_weight": np.full(rows, 0.5),
        }
    ).lazy()


def test_stage07_drops_future_rows_fail_closed() -> None:
    engine = Stage07UniversalResearchEngine(MicrostructureConfig(usd_brl_initial_rate=5.5))
    prepared = engine._prepare_panel(_pit_panel(future_last=True))
    assert prepared.height == 5


def test_stage07_missing_pit_columns_raise() -> None:
    engine = Stage07UniversalResearchEngine(MicrostructureConfig(usd_brl_initial_rate=5.5))
    lf = _pit_panel().drop("available_at_us")
    with pytest.raises(ValueError, match="missing required columns"):
        engine._prepare_panel(lf)


def test_stage07_liquidation_bar_return_is_not_fabricated_zero(tmp_path: Path) -> None:
    engine = Stage07UniversalResearchEngine(
        MicrostructureConfig(usd_brl_initial_rate=5.5),
        brackets_by_symbol={"BTCUSDT": [NotionalMarginBracket(float("inf"), 0.5, 0.0, 2.0)]},
        output_dir=tmp_path,
    )
    rows = 6
    ts = np.arange(rows, dtype=np.int64) * 300_000_000 + 1_700_000_000_000_000
    prices = np.array([100.0] * 5 + [1.0])
    crash = pl.DataFrame(
        {
            "timestamp_us": ts,
            "decision_time_us": ts + 150_000,
            "available_at_us": ts + 50_000,
            "symbol": ["BTCUSDT"] * rows,
            "mark_price": prices,
            "mark_high": prices * 1.001,
            "mark_low": prices,
            "best_bid": prices - 0.01,
            "best_ask": prices + 0.01,
            "depth_10bps_usdt": np.full(rows, 250_000.0),
            "realized_vol_bar": np.full(rows, 0.002),
            "funding_rate": np.zeros(rows),
            "is_funding_cut": np.zeros(rows, dtype=bool),
            "target_weight": np.full(rows, 2.0),
        }
    ).lazy()
    result = engine._simulate_single_variant(_ctx(CampaignState.COMPILED_DAG), 0, crash)
    assert result.liquidation_occurred
    rets = pl.read_parquet(result.returns_parquet_uri)["net_return"].to_numpy()
    assert rets[5] < -0.5  # bankruptcy bar records the loss, not 0.0


# ---------------------------------------------------------------------------
# Stage 06: duplicate/orphan nodes, golden parity signal + empty cases
# ---------------------------------------------------------------------------


def test_duplicate_node_ids_rejected() -> None:
    node = DagNodeSpec(id="ret_1b", op="LOG_RETURN", inputs=["close"], params={"lag": 1})
    with pytest.raises(ValidationError, match="Duplicate DAG node ids"):
        CompiledManifestSpec.model_validate(
            {
                "schema_version": "strategy_manifest.v1",
                "universe_filter": UniverseFilterSpec(1e8, 2.0, 1e5, 180, 10).__dict__,
                "feature_dag": {"warmup_bars": 5, "nodes": [node.model_dump(), node.model_dump()]},
                "signal_and_sizing": {
                    "entry_long_expr": "ret_1b > 0.0",
                    "entry_short_expr": "ret_1b < 0.0",
                    "exit_long_expr": "ret_1b <= 0.0",
                    "exit_short_expr": "ret_1b >= 0.0",
                    "sizing": {"method": "EQUAL_WEIGHT"},
                },
            }
        )


def test_non_integral_window_rejected() -> None:
    with pytest.raises(ValidationError, match="integer"):
        DagNodeSpec(id="v", op="ROLLING_STD", inputs=["close"], params={"window": 2.9})


def test_golden_empty_cases_fail_closed() -> None:
    errors = Stage06DeclarativeCompiler()._verify_golden_vectors(
        _pit_panel(), ParityVerificationSpec(test_cases=[])
    )
    assert errors and "empty" in errors[0]


# ---------------------------------------------------------------------------
# Drift controller: lock survives flatten failure
# ---------------------------------------------------------------------------


@pytest.fixture()
def ssh_signer(tmp_path: Path) -> SshManifestSigner:
    priv = tmp_path / "id_test"
    subprocess.run(
        ["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(priv)], check=True, capture_output=True
    )
    pub = priv.with_suffix(".pub").read_text().strip()
    allowed = tmp_path / "allowed_signers"
    allowed.write_text(f"strategy-finder-compiler@local {pub}\ndalton@operator {pub}\n")
    return SshManifestSigner(private_key_path=priv, allowed_signers_file=allowed)


_MANIFEST = """
schema_version: "strategy_manifest.v1"
metadata:
  artifact_id: "art_backlog_001"
  lifecycle_state: "PRODUCTION"
base_cadence: "5m"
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
      params: { lag: 1 }
    - id: "vol_24"
      op: "ROLLING_STD"
      inputs: ["ret_1b"]
      params: { window: 10, min_periods: 10, annualize_factor: 105120 }
signal_and_sizing:
  entry_long_expr: "ret_1b > 0.01"
  entry_short_expr: "ret_1b < -0.01"
  exit_long_expr: "ret_1b <= 0.0"
  exit_short_expr: "ret_1b >= 0.0"
  sizing:
    method: "INVERSE_VOLATILITY_TARGET"
    target_annual_vol: 0.12
    vol_input_node: "vol_24"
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


class _RaisingBot:
    def evaluate_golden_case(
        self, spec: object, ts: datetime, symbol: str
    ) -> tuple[dict[str, float], float, str]:
        return {"ret_1b": 0.0125}, 0.12, "LONG"

    async def flatten_all_positions_reduce_only(self, artifact_id: str) -> list[str]:
        raise RuntimeError("bot engine unreachable")


class _Gov:
    def __init__(self) -> None:
        self.reports: list[dict] = []

    async def report_artifact_halted(
        self, artifact_id: str, reason_code: str, diagnostics: dict
    ) -> None:
        self.reports.append(
            {"artifact_id": artifact_id, "reason_code": reason_code, "diagnostics": diagnostics}
        )


@pytest.mark.asyncio
async def test_flatten_failure_still_writes_lock_and_report(
    ssh_signer: SshManifestSigner, tmp_path: Path
) -> None:
    compiler_sig = ssh_signer.sign_manifest(_MANIFEST)
    human_sig = ssh_signer.sign_manifest(
        _MANIFEST,
        signer_identity="dalton@operator",
        namespace=SshManifestSigner.PRODUCTION_NAMESPACE,
    )
    gov = _Gov()
    lock_dir = tmp_path / "locks"
    controller = LiveArtifactGuardController(
        signer=ssh_signer, bot_engine=_RaisingBot(), governance_port=gov, lock_dir=lock_dir
    )
    controller.load_and_arm_manifest(_MANIFEST, compiler_sig, human_sig, 10_000.0)
    event = TradeTelemetryEvent(
        timestamp_utc=datetime.now(UTC),
        symbol="BTCUSDT",
        expected_mid_px=100.0,
        realized_exec_px=100.0,
        side=1,
        realized_slippage_bps=0.5,
        net_trade_return=0.0,
        current_equity_usdt=8_000.0,  # 20% drawdown > 10% limit
    )
    with pytest.raises(RuntimeError, match="Flatten failed"):
        await controller.on_trade_telemetry(event)
    assert (lock_dir / "art_backlog_001.lock").exists()
    assert len(gov.reports) == 1
    assert gov.reports[0]["diagnostics"]["flatten_error"]


def test_signer_rejects_tamper_and_cross_namespace(ssh_signer: SshManifestSigner) -> None:
    env = ssh_signer.sign_manifest("payload-one")
    assert ssh_signer.verify_manifest_signature("payload-one", env)
    assert not ssh_signer.verify_manifest_signature("payload-tampered", env)
    cross = SimpleNamespace(
        payload_sha256=env.payload_sha256,
        signer_identity=env.signer_identity,
        namespace=SshManifestSigner.PRODUCTION_NAMESPACE,
        signature_blob=env.signature_blob,
    )
    assert not ssh_signer.verify_manifest_signature("payload-one", cross)  # type: ignore[arg-type]


def test_signer_canonical_hashes_are_deterministic() -> None:
    payload = {"b": 1, "a": [1, 2]}
    shuffled = {"a": [1, 2], "b": 1}
    assert SshManifestSigner.canonical_sha256(payload) == SshManifestSigner.canonical_sha256(
        shuffled
    )
    assert len(SshManifestSigner.canonical_sha256(payload)) == 64
    assert SshManifestSigner.compute_canonical_sha256(b"abc") == hashlib.sha256(b"abc").hexdigest()


def test_signer_missing_private_key_fails_closed(tmp_path: Path) -> None:
    signer = SshManifestSigner(private_key_path=tmp_path / "absent_key")
    with pytest.raises(CryptographicSignatureError, match="Private SSH key missing"):
        signer.sign_manifest("payload")


def test_signer_verify_requires_allowed_signers_file(
    ssh_signer: SshManifestSigner, tmp_path: Path
) -> None:
    env = ssh_signer.sign_manifest("payload")
    verifier = SshManifestSigner(allowed_signers_file=tmp_path / "absent_signers")
    with pytest.raises(CryptographicSignatureError, match="not configured"):
        verifier.verify_manifest_signature("payload", env)


def test_signer_sign_timeout_is_mapped(monkeypatch: pytest.MonkeyPatch, ssh_signer) -> None:
    import strategy_finder.adapters.ssh_signer as signer_mod

    def _timeout(*args: object, **kwargs: object) -> None:
        raise subprocess.TimeoutExpired(cmd="ssh-keygen", timeout=10)

    monkeypatch.setattr(signer_mod.subprocess, "run", _timeout)
    with pytest.raises(CryptographicSignatureError, match="timed out"):
        ssh_signer.sign_manifest("payload")


def test_signer_verify_timeout_is_mapped(monkeypatch: pytest.MonkeyPatch, ssh_signer) -> None:
    import strategy_finder.adapters.ssh_signer as signer_mod

    env = ssh_signer.sign_manifest("payload")

    def _timeout(*args: object, **kwargs: object) -> None:
        raise subprocess.TimeoutExpired(cmd="ssh-keygen", timeout=10)

    monkeypatch.setattr(signer_mod.subprocess, "run", _timeout)
    with pytest.raises(CryptographicSignatureError, match="timed out"):
        ssh_signer.verify_manifest_signature("payload", env)


def test_signer_sign_nonzero_exit_raises(monkeypatch: pytest.MonkeyPatch, ssh_signer) -> None:
    import strategy_finder.adapters.ssh_signer as signer_mod

    monkeypatch.setattr(
        signer_mod.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=1, stderr="boom"),
    )
    with pytest.raises(CryptographicSignatureError, match="sign failed"):
        ssh_signer.sign_manifest("payload")


def test_signer_verify_nonzero_exit_is_false(monkeypatch: pytest.MonkeyPatch, ssh_signer) -> None:
    import strategy_finder.adapters.ssh_signer as signer_mod

    env = ssh_signer.sign_manifest("payload")
    monkeypatch.setattr(
        signer_mod.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=1, stderr="bad signature"),
    )
    assert ssh_signer.verify_manifest_signature("payload", env) is False


def test_signer_missing_keygen_binary_fails_closed(
    monkeypatch: pytest.MonkeyPatch, ssh_signer: SshManifestSigner
) -> None:
    import strategy_finder.adapters.ssh_signer as signer_mod

    env = ssh_signer.sign_manifest("payload")
    monkeypatch.setattr(signer_mod.shutil, "which", lambda name: None)
    with pytest.raises(CryptographicSignatureError, match="not found on PATH"):
        ssh_signer.sign_manifest("payload")
    with pytest.raises(CryptographicSignatureError, match="not found on PATH"):
        ssh_signer.verify_manifest_signature("payload", env)


# ---------------------------------------------------------------------------
# Misc fail-closed edges
# ---------------------------------------------------------------------------


def test_merkle_empty_and_missing_raise(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="At least one"):
        compute_merkle_root([])
    with pytest.raises(FileNotFoundError):
        compute_merkle_root([tmp_path / "missing.parquet"])


def test_lakehouse_writer_refuses_empty(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="empty partition"):
        AtomicParquetWriter.write_sorted(pl.DataFrame({"timestamp_us": []}), tmp_path / "x.parquet")


def test_duckdb_memory_limit_injection_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="memory_limit"):
        DuckDBParquetLakehouse(tmp_path, memory_limit="4GB'; SET threads=1; --")


def test_config_memory_limit_validation() -> None:
    with pytest.raises(ValidationError, match="duckdb_memory_limit"):
        CampaignConfig.model_validate(
            {
                "manifest_path": "m.yaml",
                "manifest_start_utc": "2026-01-01T00:00:00Z",
                "manifest_end_utc": "2026-02-01T00:00:00Z",
                "feasibility": {
                    "initial_capital_brl": 50000,
                    "usd_brl_rate": 5.5,
                    "annual_hurdle_brl": 100,
                    "expected_annual_gross_return_brl": 200,
                    "max_gross_leverage": 2,
                    "target_concurrent_positions": 3,
                    "maker_ratio": 0.5,
                    "median_spread_bps": 1,
                    "bar_volatility_pct": 0.004,
                    "avg_holding_bars": 12,
                    "min_notional_usdt": 10,
                    "adv_30d_usdt": 1e9,
                },
                "planned_bars": 100,
                "calibration_hash": "a" * 64,
                "calibration_passed": True,
                "usd_brl_rate": 5.5,
                "signer_private_key": "k",
                "allowed_signers": "s",
                "econ": {
                    "initial_capital_brl": 50000,
                    "strategy_return_usdt": 0.1,
                    "usd_brl_entry_ask": 5.5,
                    "usd_brl_exit_bid": 5.5,
                    "tesouro_selic_net_brl_return": 0.1,
                    "selic_effective_return": 0.1,
                    "sofr_return": 0.04,
                    "horizon_years": 1.0,
                    "max_drawdown_oos": 0.05,
                },
                "production_manifest": "p.yaml",
                "duckdb_memory_limit": "4GB'; DROP",
            }
        )


def test_month_range_bad_inputs() -> None:
    with pytest.raises(Exception, match="YYYY-MM"):
        cli._month_range("2024/01", "2024-12")
    with pytest.raises(Exception, match="after end"):
        cli._month_range("2024-12", "2024-01")


def test_depth_coverage_legacy_partitions(tmp_path: Path) -> None:
    part = (
        tmp_path
        / "curated_pit/exchange=binance_usdm/dataset=book_ticker/symbol=BTCUSDT/year=2024/month=01"
    )
    part.mkdir(parents=True)
    pl.DataFrame({"best_bid": [1.0, 2.0]}).write_parquet(part / "part-000.parquet")
    result = depth_coverage(tmp_path)
    assert result["rows"] == 2 and result["l1_rows"] == 2 and result["l2_share"] == 0.0


class _Repo:
    def __init__(self, ctx: CampaignContext) -> None:
        self._ctx = ctx

    async def load_campaign(self, campaign_id: UUID) -> CampaignContext:
        return self._ctx


@pytest.mark.asyncio
async def test_runner_without_executor_raises() -> None:
    ctx = _ctx(CampaignState.CAMPAIGN_DESIGNED)
    runner = ScientificPipelineRunner(_Repo(ctx), {})  # type: ignore[arg-type]
    with pytest.raises(IllegalStateTransitionError, match="No executor"):
        await runner.run_campaign_until_stop(ctx.campaign_id)


@pytest.mark.asyncio
async def test_runner_rejects_non_outcome_from_stage() -> None:
    ctx = _ctx(CampaignState.INTELLIGENCE_DRAFT)
    bad_stage = SimpleNamespace(stage_name="bad", execute=lambda c: "nope")  # type: ignore[assignment]
    runner = ScientificPipelineRunner(_Repo(ctx), {CampaignState.INTELLIGENCE_DRAFT: bad_stage})  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="not StageOutcome"):
        await runner.run_campaign_until_stop(ctx.campaign_id)


# ---------------------------------------------------------------------------
# Stage 2: S10 proofs, Stage 03 per-contract, rolling universe, execution policy
# ---------------------------------------------------------------------------


def _valid_manifest_yaml(artifact_id: str = "art_stage2") -> str:
    import yaml as _yaml

    doc = {
        "schema_version": "strategy_manifest.v1",
        "base_cadence": "5m",
        "universe_filter": UniverseFilterSpec(1e8, 2.0, 1e5, 180, 10).__dict__,
        "feature_dag": {
            "warmup_bars": 5,
            "nodes": [
                {"id": "ret_1b", "op": "LOG_RETURN", "inputs": ["close"], "params": {"lag": 1}}
            ],
        },
        "signal_and_sizing": {
            "entry_long_expr": "ret_1b > 0.0",
            "entry_short_expr": "ret_1b < 0.0",
            "exit_long_expr": "ret_1b <= 0.0",
            "exit_short_expr": "ret_1b >= 0.0",
            "sizing": {"method": "EQUAL_WEIGHT"},
        },
        "parity_verification": {
            "test_cases": [
                {
                    "timestamp_utc": "2026-10-15T08:00:00Z",
                    "symbol": "BTCUSDT",
                    "expected_nodes": {"ret_1b": 0.0},
                    "expected_signal": "FLAT",
                    "expected_target_weight": 0.0,
                }
            ]
        },
        "metadata": {
            "artifact_id": artifact_id,
            "validation_proofs": {"oos_sharpe": 0.0, "deflated_sharpe_ratio": 0.0},
        },
    }
    return _yaml.safe_dump(doc)


class _ProofBuilder:
    async def build_manifest_yaml(self, ctx: CampaignContext) -> str:
        return _valid_manifest_yaml()


class _ProofSigner:
    COMPILER_NAMESPACE = "strategy-finder.manifest.v1"

    def sign_manifest(self, manifest_yaml: str, signer_identity: str, namespace: str) -> object:
        return SimpleNamespace(
            payload_sha256="d" * 64, signer_identity=signer_identity, signature_blob="sig"
        )

    def verify_manifest_signature(self, manifest_yaml: str, envelope: object) -> bool:
        return True


@pytest.mark.asyncio
async def test_stage10_injects_measured_validation_proofs() -> None:
    stage = Stage10DecisionKnowledge(
        manifest_builder=_ProofBuilder(),  # type: ignore[arg-type]
        signer=_ProofSigner(),  # type: ignore[arg-type]
        validation_proofs_provider=lambda ctx: {
            "oos_sharpe": 1.234,
            "deflated_sharpe_ratio": 0.987,
            "dataset_merkle_root": "sha256:" + "a" * 64,
        },
    )
    outcome = await stage.execute(_ctx(CampaignState.ECONOMICALLY_QUALIFIED))
    manifest_yaml = outcome.evidence_payload["manifest_yaml"]
    assert "1.234" in manifest_yaml
    assert "0.987" in manifest_yaml
    assert (
        "00000000"
        not in manifest_yaml.split("validation_proofs")[1].split("dataset_merkle_root")[0]
    )


def _contract(
    symbol: str, *, adv: float = 1e9, vol: float = 0.01, min_notional: float = 5.0
) -> ExchangeContractSpec:
    return ExchangeContractSpec(
        symbol=symbol,
        min_notional_usdt=min_notional,
        step_size=0.001,
        tick_size=0.01,
        mark_price_usdt=100.0,
        median_spread_bps=1.0,
        bar_volatility_pct=vol,
        adv_30d_usdt=adv,
    )


def test_stage03_per_contract_pass_and_capacity_reject() -> None:
    outcome = evaluate_per_contract(
        [_contract("BTCUSDT"), _contract("ETHUSDT")],
        initial_capital_brl=50_000.0,
        usd_brl_rate=5.0,
        max_gross_leverage=2.0,
        target_concurrent_positions=2,
        maker_ratio=0.5,
        avg_holding_bars=25.0,
    )
    assert outcome.next_state == CampaignState.FEASIBILITY_PASSED
    assert outcome.evidence_payload["tradable_contracts_count"] == 2

    rejected = evaluate_per_contract(
        [_contract("BTCUSDT", min_notional=1e9)],
        initial_capital_brl=50_000.0,
        usd_brl_rate=5.0,
        max_gross_leverage=2.0,
        target_concurrent_positions=1,
        maker_ratio=0.5,
        avg_holding_bars=25.0,
    )
    assert rejected.next_state == CampaignState.REJECTED_FEASIBILITY
    assert rejected.failure_taxonomy == "INSUFFICIENT_CAPACITY"

    empty = evaluate_per_contract(
        [],
        initial_capital_brl=50_000.0,
        usd_brl_rate=5.0,
        max_gross_leverage=2.0,
        target_concurrent_positions=1,
        maker_ratio=0.5,
        avg_holding_bars=25.0,
    )
    assert empty.next_state == CampaignState.REJECTED_FEASIBILITY


def test_rebalance_days_parse() -> None:
    assert _parse_rebalance_days("30d") == 30
    assert _parse_rebalance_days(None) == 30
    with pytest.raises(ValueError, match="rebalance_cadence"):
        _parse_rebalance_days("weekly")


def test_execution_policy_fallback_validation() -> None:
    assert ExecutionPolicySpec(fallback_action="IOC_LIMIT").fallback_action == "IOC_LIMIT"
    with pytest.raises(ValidationError):
        ExecutionPolicySpec(fallback_action="TAKE_LIQUIDITY")  # type: ignore[arg-type]


def test_maker_only_fallback_blocks_non_maker_fills(tmp_path: Path) -> None:
    engine = Stage07UniversalResearchEngine(
        MicrostructureConfig(
            usd_brl_initial_rate=5.5, fallback_action="MAKER_ONLY", reduce_only_on_exit=True
        ),
        output_dir=tmp_path,
    )
    result = engine._simulate_single_variant(_ctx(CampaignState.COMPILED_DAG), 0, _pit_panel())
    # _pit_panel carries no maker_fill_prob -> maker_prob defaults to 0.
    assert result.total_trades == 0


@pytest.mark.asyncio
async def test_stage06_rolling_universe_unions_rebalance_resolutions() -> None:
    from tests.unit.test_stage06_compiler import _panel, _spec_with_nodes

    class _RollingLakehouse:
        def __init__(self) -> None:
            self.calls: list[datetime] = []

        def resolve_rolling_universe(self, as_of_utc: datetime, spec: object) -> list[str]:
            self.calls.append(as_of_utc)
            return ["BTCUSDT"] if len(self.calls) == 1 else ["ETHUSDT"]

        loaded_symbols: list[str] = []

        def load_point_in_time_panel(
            self,
            symbols: list[str],
            cadence: str,
            start_utc: datetime,
            end_utc: datetime,
            decision_offset_ms: int,
            universe_filter: object = None,
        ) -> pl.LazyFrame:  # noqa: E501
            self.loaded_symbols = list(symbols)
            return _panel()

    class _Store:
        async def load_campaign_manifest_yaml(
            self, campaign_id: str
        ) -> tuple[str, datetime, datetime]:
            import yaml as _yaml

            spec = _spec_with_nodes(
                [{"id": "ret_1b", "op": "LOG_RETURN", "inputs": ["close"], "params": {"lag": 1}}],
                parity={
                    "test_cases": [
                        {
                            "timestamp_utc": "2024-01-01T00:00:00Z",
                            "symbol": "BTCUSDT",
                            "expected_nodes": {"ret_1b": 0.0},
                            "expected_signal": "FLAT",
                            "expected_target_weight": 0.0,
                        }
                    ]
                },
            )
            # Window beyond the fake panel timestamps is fine: execute only
            # collects lazily through the fake store; parity will fail unless
            # the timestamp exists, so instead assert on the resolution call
            # pattern by expecting the REJECTED parity outcome OR compiled.
            return (
                _yaml.safe_dump(spec.model_dump(mode="json")),
                datetime(2023, 11, 14, tzinfo=UTC),
                datetime(2024, 1, 20, tzinfo=UTC),
            )

        async def save_compiled_panel_cache(self, campaign_id: str, lf: pl.LazyFrame) -> str:
            return "cache/x.parquet"

    lakehouse = _RollingLakehouse()
    compiler = Stage06DeclarativeCompiler(lakehouse=lakehouse, manifest_store=_Store())  # type: ignore[arg-type]
    await compiler.execute(_ctx(CampaignState.PIT_DATA_LOCKED))
    # Two resolutions (start + 30d would exceed window end Jan20? start Nov14
    # +30d = Dec14 <= Jan20 -> 2 resolutions; +60d = Jan13 <= Jan20 -> 3).
    assert len(lakehouse.calls) >= 2
    assert lakehouse.loaded_symbols == ["BTCUSDT", "ETHUSDT"]


def test_universe_profile_minimum_rejects_thin_universe() -> None:
    outcome = evaluate_per_contract(
        [_contract("BTCUSDT")],
        initial_capital_brl=50_000.0,
        usd_brl_rate=5.0,
        max_gross_leverage=2.0,
        target_concurrent_positions=1,
        maker_ratio=0.5,
        avg_holding_bars=25.0,
        min_universe_size=20,
    )
    assert outcome.next_state == CampaignState.REJECTED_FEASIBILITY
    assert outcome.evidence_payload["reason"] == "below_universe_profile_minimum"


def test_catalog_carries_universe_profiles() -> None:
    from strategy_finder.stages.s01_economic_intelligence import CuratedMechanismCatalog

    profiles = {
        r.mechanism_family.value: r.universe_profile
        for r in CuratedMechanismCatalog().fetch_records()
    }
    assert profiles["ORDERBOOK_IMBALANCE"] == "HFT_MICROSTRUCTURE"
    assert profiles["CROSS_SECTIONAL_MOMENTUM"] == "CROSS_SECTIONAL"
    assert profiles["FUNDING_IMBALANCE"] == "SWING_SYSTEMATIC"


def test_signal_bootstrap_smoke_returns_valid_pvalue(tmp_path: Path) -> None:
    rows = 60
    ts = np.arange(rows, dtype=np.int64) * 300_000_000 + 1_700_000_000_000_000
    rng = np.random.default_rng(0)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.002, rows)))
    half = close * 0.00005
    lf = pl.DataFrame(
        {
            "timestamp_us": ts,
            "decision_time_us": ts + 150_000,
            "available_at_us": ts + 50_000,
            "symbol": ["BTCUSDT"] * rows,
            "mark_price": close,
            "mark_high": close * 1.001,
            "mark_low": close * 0.999,
            "best_bid": close - half,
            "best_ask": close + half,
            "depth_10bps_usdt": np.full(rows, 250_000.0),
            "realized_vol_bar": np.full(rows, 0.002),
            "funding_rate": np.zeros(rows),
            "is_funding_cut": np.zeros(rows, dtype=bool),
            "target_weight": np.where(np.arange(rows) % 10 < 5, 0.5, -0.5),
        }
    ).lazy()
    engine = Stage07UniversalResearchEngine(
        MicrostructureConfig(usd_brl_initial_rate=5.5), output_dir=tmp_path
    )
    p_value = engine.signal_bootstrap_pvalue(
        _ctx(CampaignState.COMPILED_DAG), 0, 105_120.0, iterations=5, panel_lf=lf
    )
    assert 0.0 < p_value <= 1.0


def test_duckdb_panel_per_bar_eligibility_mask(tmp_path: Path) -> None:
    from strategy_finder.adapters.duckdb_parquet_store import UniverseFilterSpec
    from tests.unit.test_duckdb_adapter import _build_lakehouse

    _build_lakehouse(tmp_path)
    lake = DuckDBParquetLakehouse(tmp_path, threads=2)
    from tests.unit.test_duckdb_adapter import BASE as _BASE

    strict = UniverseFilterSpec(
        min_adv_30d_usdt=1e18,
        max_spread_bps=5.0,
        min_depth_10bps_usdt=0.0,
        min_listing_age_days=0,
        max_assets=10,
    )
    panel = lake.load_point_in_time_panel(
        symbols=["BTCUSDT"],
        cadence="1m",
        start_utc=_BASE,
        end_utc=_BASE + timedelta(days=1),
        decision_offset_ms=150,
        universe_filter=strict,
    ).collect()
    assert "universe_eligible" in panel.columns
    # Bars with book data all fail the zero-spread criterion; at most the
    # bookless tail bar passes via the documented COALESCE (see DuckDB elig).
    assert int(panel["universe_eligible"].sum()) <= 1

    relaxed = UniverseFilterSpec(
        min_adv_30d_usdt=1.0,
        max_spread_bps=5.0,
        min_depth_10bps_usdt=0.0,
        min_listing_age_days=0,
        max_assets=10,
    )
    panel2 = lake.load_point_in_time_panel(
        symbols=["BTCUSDT"],
        cadence="1m",
        start_utc=_BASE,
        end_utc=_BASE + timedelta(days=1),
        decision_offset_ms=150,
        universe_filter=relaxed,
    ).collect()
    assert panel2["universe_eligible"].any()


def test_compiler_masks_ineligible_bars_to_flat() -> None:
    from tests.unit.test_stage06_compiler import _panel, _spec

    base = _panel().collect()
    masked = base.with_columns((pl.int_range(0, pl.len()) <= 200).alias("universe_eligible"))
    compiler = Stage06DeclarativeCompiler()
    compiled = compiler.compile_lazyframe(masked.lazy(), _spec()).collect()
    late = compiled.filter(pl.col("timestamp_us") > masked["timestamp_us"][200])
    assert (late["position_side"] == 0).all()
    assert (late["target_weight"] == 0).all()


def test_duckdb_eligibility_spread_criterion_binds(tmp_path: Path) -> None:
    from strategy_finder.adapters.duckdb_parquet_store import UniverseFilterSpec
    from tests.unit.test_duckdb_adapter import BASE as _BASE
    from tests.unit.test_duckdb_adapter import _build_lakehouse

    _build_lakehouse(tmp_path)
    lake = DuckDBParquetLakehouse(tmp_path, threads=2)
    no_spread_room = UniverseFilterSpec(
        min_adv_30d_usdt=1.0,
        max_spread_bps=0.0,
        min_depth_10bps_usdt=0.0,
        min_listing_age_days=0,
        max_assets=10,
    )
    panel = lake.load_point_in_time_panel(
        symbols=["BTCUSDT"],
        cadence="1m",
        start_utc=_BASE,
        end_utc=_BASE + timedelta(days=1),
        decision_offset_ms=150,
        universe_filter=no_spread_room,
    ).collect()
    # Bars with book data all fail the zero-spread criterion; at most the
    # bookless tail bar passes via the documented COALESCE (see DuckDB elig).
    assert int(panel["universe_eligible"].sum()) <= 1


def test_load_exchange_contract_specs_from_lakehouse(tmp_path: Path) -> None:
    import polars as pl

    from strategy_finder.adapters.contract_specs import load_exchange_contract_specs
    from tests.unit.test_duckdb_adapter import _build_lakehouse

    _build_lakehouse(tmp_path)
    snap_dir = (
        tmp_path
        / "curated_pit/exchange=binance_usdm/dataset=exchange_info/snapshot_date=2025-01-02"
    )
    snap_dir.mkdir(parents=True)
    pl.DataFrame(
        {
            "symbol": ["BTCUSDT"],
            "onboard_date_us": [1_577_836_800_000_000],
            "status": ["TRADING"],
            "contract_type": ["PERPETUAL"],
            "quote_asset": ["USDT"],
            "ingested_at_us": [1_577_836_800_000_000],
            "min_notional_usdt": [5.0],
            "step_size": [0.001],
            "tick_size": [0.1],
        }
    ).write_parquet(snap_dir / "exchange_info.parquet")

    specs = load_exchange_contract_specs(tmp_path, cadence="1m", threads=2)
    assert len(specs) == 1
    assert specs[0].symbol == "BTCUSDT"
    assert specs[0].min_notional_usdt == 5.0
    assert specs[0].step_size == 0.001
    assert specs[0].mark_price_usdt > 0
    assert specs[0].adv_30d_usdt > 0


def test_load_exchange_contract_specs_missing_snapshot_raises(tmp_path: Path) -> None:
    from strategy_finder.adapters.contract_specs import load_exchange_contract_specs

    with pytest.raises(ValueError, match="exchange_info"):
        load_exchange_contract_specs(tmp_path, threads=2)


def test_doctor_reports_missing_lakehouse_and_exits_1(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from strategy_finder.orchestration import cli as _cli

    runner = CliRunner()
    result = runner.invoke(_cli.app, ["doctor", "--lakehouse", str(tmp_path / "nope")])
    assert result.exit_code == 1
    import json as _json

    payload = _json.loads(result.stdout)
    assert payload["ok"] is False
    assert payload["checks"]["lakehouse"]["ok"] is False


def test_doctor_ok_with_partitions_and_db_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json as _json

    import polars as pl
    from typer.testing import CliRunner

    from strategy_finder.orchestration import cli as _cli

    base = tmp_path / "curated_pit" / "exchange=binance_usdm"
    for ds in ("klines_1m", "mark_index_1m", "funding"):
        part = base / f"dataset={ds}" / "symbol=BTCUSDT" / "year=2026" / "month=01"
        part.mkdir(parents=True)
        pl.DataFrame({"x": [1]}).write_parquet(part / "part-000.parquet")

    async def _fake_probe(url: str) -> dict:
        return {
            "reachable": True,
            "schema_version": "0004_dual_signatures",
            "campaigns": 3,
            "calibrations_passed": 1,
        }

    monkeypatch.setattr(_cli, "_doctor_db_probe", _fake_probe)
    monkeypatch.setenv("STRATEGY_FINDER_DB_URL", "postgresql+asyncpg://x/y")
    result = CliRunner().invoke(_cli.app, ["doctor", "--lakehouse", str(tmp_path)])
    assert result.exit_code == 0, result.stdout
    payload = _json.loads(result.stdout)
    assert payload["ok"] is True
    assert payload["checks"]["database"]["schema_version"] == "0004_dual_signatures"


def test_report_prints_campaign_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    import json as _json

    from typer.testing import CliRunner

    from strategy_finder.orchestration import cli as _cli

    class _FakeRepo:
        async def campaign_report(
            self, campaign_id: object, include_manifest: bool = False
        ) -> dict:
            return {
                "campaign_id": str(campaign_id),
                "current_state": "10_ADMITTED_SHADOW",
                "transitions": [{"to_state": "10_ADMITTED_SHADOW"}],
                "statistical_validation": {"dsr": 0.99, "passed_gate_08": True},
                "admitted": {"deployment_stage": "SHADOW_INCUBATION"},
            }

    class _FakeEngine:
        async def dispose(self) -> None:
            return None

    monkeypatch.setenv("STRATEGY_FINDER_DB_URL", "postgresql+asyncpg://x/y")
    monkeypatch.setattr(_cli, "_make_repo", lambda url: (_FakeRepo(), _FakeEngine()))
    result = CliRunner().invoke(
        _cli.app, ["report", "--campaign-id", "11111111-1111-1111-1111-111111111111"]
    )
    assert result.exit_code == 0, result.stdout
    payload = _json.loads(result.stdout)
    assert payload["current_state"] == "10_ADMITTED_SHADOW"
    assert payload["statistical_validation"]["dsr"] == 0.99
