"""Live safety and statistical drift controller inside the Trader Bot."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import structlog
import yaml

from strategy_finder.adapters.ssh_signer import (
    CryptographicSignatureError,
    SignedManifestEnvelope,
    SshManifestSigner,
)
from strategy_finder.stages.s06_declarative_compiler import CompiledManifestSpec

logger = structlog.get_logger(__name__)


class BotExecutionMode(StrEnum):
    """Execution modes of an armed artifact."""

    SHADOW_INCUBATION = "SHADOW_INCUBATION"
    PRODUCTION = "PRODUCTION"
    LOCKED_HALTED = "LOCKED_HALTED"


@dataclass(frozen=True)
class TradeTelemetryEvent:
    """Telemetry emitted by the Trader Bot on each trade or rebalance cycle."""

    timestamp_utc: datetime
    symbol: str
    expected_mid_px: float
    realized_exec_px: float
    side: int
    realized_slippage_bps: float
    net_trade_return: float
    current_equity_usdt: float


@dataclass
class PageHinkleyCusumState:
    """Page-Hinkley sequential detector for a negative shift in mean returns."""

    expected_mean: float
    expected_std: float
    delta: float
    threshold_h: float
    cumulative_sum: float = 0.0
    running_max: float = 0.0
    observations: int = 0

    def update(self, net_return: float) -> tuple[bool, float]:
        self.observations += 1
        self.cumulative_sum += net_return - (self.expected_mean - self.delta)
        self.running_max = max(self.running_max, self.cumulative_sum)
        ph_stat = self.running_max - self.cumulative_sum
        return ph_stat > (self.threshold_h * self.expected_std), ph_stat


@dataclass
class EwmaSlippageState:
    """EWMA monitor of live slippage versus the simulated distribution."""

    expected_mean_bps: float
    halt_above_bps: float
    window_trades: int
    ewma_value: float = field(init=False)
    alpha: float = field(init=False)
    observations: int = 0
    recent_samples: deque[float] = field(init=False)

    def __post_init__(self) -> None:
        self.ewma_value = self.expected_mean_bps
        self.alpha = 2.0 / (float(self.window_trades) + 1.0)
        self.recent_samples = deque(maxlen=self.window_trades)

    def update(self, slippage_bps: float) -> tuple[bool, float]:
        self.observations += 1
        self.recent_samples.append(slippage_bps)
        self.ewma_value = self.alpha * slippage_bps + (1.0 - self.alpha) * self.ewma_value
        triggered = self.observations >= 5 and self.ewma_value > self.halt_above_bps
        return triggered, self.ewma_value


class BotRuntimeEnginePort(Protocol):
    """Incremental execution engine of the Trader Bot."""

    def evaluate_golden_case(
        self,
        spec: CompiledManifestSpec,
        timestamp_utc: datetime,
        symbol: str,
    ) -> tuple[dict[str, float], float, str]: ...

    async def flatten_all_positions_reduce_only(self, artifact_id: str) -> list[str]: ...


class GovernanceAlertPort(Protocol):
    """Port reporting live halts back to the governance catalog."""

    async def report_artifact_halted(
        self,
        artifact_id: str,
        reason_code: str,
        diagnostics: dict[str, Any],
    ) -> None: ...


class LiveArtifactGuardController:
    """Authenticates artifacts, enforces parity and runs the live kill-switch."""

    def __init__(
        self,
        signer: SshManifestSigner,
        bot_engine: BotRuntimeEnginePort,
        governance_port: GovernanceAlertPort,
        lock_dir: Path,
    ) -> None:
        self._signer = signer
        self._bot = bot_engine
        self._gov = governance_port
        self._lock_dir = lock_dir.resolve()
        self._lock_dir.mkdir(parents=True, exist_ok=True)

        self._active_spec: CompiledManifestSpec | None = None
        self._artifact_id: str = ""
        self._mode: BotExecutionMode = BotExecutionMode.LOCKED_HALTED
        self._peak_equity_usdt: float = 0.0
        self._max_drawdown_limit: float = 0.085
        self._cusum: PageHinkleyCusumState | None = None
        self._slippage_mon: EwmaSlippageState | None = None

    @property
    def mode(self) -> BotExecutionMode:
        return self._mode

    @property
    def artifact_id(self) -> str:
        return self._artifact_id

    def load_and_arm_manifest(
        self,
        manifest_yaml: str,
        compiler_sig: SignedManifestEnvelope,
        prod_ratification_sig: SignedManifestEnvelope | None,
        initial_equity_usdt: float,
    ) -> None:
        raw_doc = yaml.safe_load(manifest_yaml)
        metadata = raw_doc["metadata"]
        artifact_id = str(metadata["artifact_id"])
        requested_state = str(metadata["lifecycle_state"])

        lock_file = self._lock_dir / f"{artifact_id}.lock"
        if lock_file.exists():
            raise RuntimeError(
                f"Artifact '{artifact_id}' has an active safety lock at {lock_file}."
            )

        if compiler_sig.namespace != SshManifestSigner.COMPILER_NAMESPACE:
            raise CryptographicSignatureError("Invalid compiler signature namespace.")
        if not self._signer.verify_manifest_signature(manifest_yaml, compiler_sig):
            raise CryptographicSignatureError(
                f"Invalid compiler signature for artifact '{artifact_id}'."
            )

        if requested_state == BotExecutionMode.PRODUCTION.value:
            if prod_ratification_sig is None:
                raise CryptographicSignatureError(
                    "PRODUCTION mode requires a human co-signature (capital ratification)."
                )
            if prod_ratification_sig.namespace != SshManifestSigner.PRODUCTION_NAMESPACE:
                raise CryptographicSignatureError("Invalid human ratification namespace.")
            if not self._signer.verify_manifest_signature(manifest_yaml, prod_ratification_sig):
                raise CryptographicSignatureError(
                    f"Invalid human signature for production of artifact '{artifact_id}'."
                )
            target_mode = BotExecutionMode.PRODUCTION
        elif requested_state == BotExecutionMode.SHADOW_INCUBATION.value:
            target_mode = BotExecutionMode.SHADOW_INCUBATION
        else:
            raise ValueError(f"Lifecycle state not executable by the bot: '{requested_state}'")

        # Accept both the flattened spec and the signed StrategyManifest v1
        # layout actually emitted by Stage 10 (docs/02).
        spec = CompiledManifestSpec.from_manifest(raw_doc)
        self._run_parity_self_test(spec)

        risk_cfg = raw_doc["risk_and_killswitch"]
        new_max_dd = float(risk_cfg["hard_limits"]["max_strategy_drawdown_pct"])

        new_slippage_mon: EwmaSlippageState | None = None
        new_cusum: PageHinkleyCusumState | None = None
        for mon in risk_cfg["statistical_drift_monitors"]:
            if mon["metric"] == "SLIPPAGE_DELTA_BPS":
                new_slippage_mon = EwmaSlippageState(
                    expected_mean_bps=float(mon["expected_mean"]),
                    halt_above_bps=float(mon["halt_above"]),
                    window_trades=int(mon["window_trades"]),
                )
            elif mon["metric"] == "NET_TRADE_RETURN":
                new_cusum = PageHinkleyCusumState(
                    expected_mean=float(mon["expected_mean"]),
                    expected_std=float(mon["expected_std"]),
                    delta=float(mon["delta"]),
                    threshold_h=float(mon["threshold_h"]),
                )

        if new_cusum is None or new_slippage_mon is None:
            raise ValueError("Incomplete manifest: CUSUM and SLIPPAGE monitors are mandatory.")

        # Atomic arm: only mutate live state once every check has passed, so
        # a failed re-arm cannot leave mixed old/new monitors behind.
        self._max_drawdown_limit = new_max_dd
        self._slippage_mon = new_slippage_mon
        self._cusum = new_cusum
        self._active_spec = spec
        self._artifact_id = artifact_id
        self._peak_equity_usdt = initial_equity_usdt
        self._mode = target_mode
        logger.info(
            "artifact_armed_successfully",
            artifact_id=artifact_id,
            mode=self._mode.value,
            max_dd_limit=self._max_drawdown_limit,
        )

    def _run_parity_self_test(self, spec: CompiledManifestSpec) -> None:
        tol = spec.parity_verification.tolerance_atol
        if not spec.parity_verification.test_cases:
            raise RuntimeError(
                "Manifest has no golden parity cases; refusing to arm (fail-closed)."
            )
        for tc in spec.parity_verification.test_cases:
            calc_nodes, calc_weight, calc_signal = self._bot.evaluate_golden_case(
                spec, tc.timestamp_utc, tc.symbol
            )
            for node_id, expected in tc.expected_nodes.items():
                actual = calc_nodes.get(node_id)
                if actual is None or not np.isclose(actual, expected, atol=tol, rtol=0.0):
                    raise RuntimeError(
                        f"Live parity failure at node '{node_id}' ({tc.symbol}): "
                        f"expected={expected}, bot={actual}"
                    )
            if calc_signal != tc.expected_signal:
                raise RuntimeError(
                    f"Live parity failure at signal ({tc.symbol}): "
                    f"expected={tc.expected_signal}, bot={calc_signal}"
                )
            if not np.isclose(calc_weight, tc.expected_target_weight, atol=tol, rtol=0.0):
                raise RuntimeError(
                    f"Live parity failure at target_weight ({tc.symbol}): "
                    f"expected={tc.expected_target_weight}, bot={calc_weight}"
                )

    async def on_trade_telemetry(self, event: TradeTelemetryEvent) -> bool:
        """Return True if healthy; otherwise trigger FLATTEN_AND_LOCK and return False."""
        if self._mode == BotExecutionMode.LOCKED_HALTED:
            return False

        if self._cusum is None or self._slippage_mon is None:
            raise RuntimeError("LiveArtifactGuardController is not armed (no manifest loaded)")

        if event.current_equity_usdt > self._peak_equity_usdt:
            self._peak_equity_usdt = event.current_equity_usdt
        current_dd = 0.0
        if self._peak_equity_usdt > 0.0:
            current_dd = (
                self._peak_equity_usdt - event.current_equity_usdt
            ) / self._peak_equity_usdt

        if current_dd >= self._max_drawdown_limit:
            await self._trigger_flatten_and_lock(
                reason_code="DRAWDOWN_LIMIT_BREACHED",
                diagnostics={
                    "current_drawdown": round(current_dd, 6),
                    "limit": self._max_drawdown_limit,
                    "equity_usdt": event.current_equity_usdt,
                },
            )
            return False

        slip_triggered, ewma_slip = self._slippage_mon.update(event.realized_slippage_bps)
        if slip_triggered:
            await self._trigger_flatten_and_lock(
                reason_code="LIVE_SLIPPAGE_DRIFT",
                diagnostics={
                    "ewma_slippage_bps": round(ewma_slip, 4),
                    "halt_above_bps": self._slippage_mon.halt_above_bps,
                    "symbol": event.symbol,
                },
            )
            return False

        cusum_triggered, ph_stat = self._cusum.update(event.net_trade_return)
        if cusum_triggered:
            await self._trigger_flatten_and_lock(
                reason_code="PAGE_HINKLEY_ALPHA_DECAY",
                diagnostics={
                    "ph_statistic": round(ph_stat, 6),
                    "threshold_limit": round(self._cusum.threshold_h * self._cusum.expected_std, 6),
                    "observations": self._cusum.observations,
                },
            )
            return False

        return True

    async def _trigger_flatten_and_lock(
        self,
        reason_code: str,
        diagnostics: dict[str, Any],
    ) -> None:
        previous_mode = self._mode
        self._mode = BotExecutionMode.LOCKED_HALTED
        logger.critical(
            "killswitch_flatten_and_lock_triggered",
            artifact_id=self._artifact_id,
            previous_mode=previous_mode.value,
            reason=reason_code,
            diagnostics=diagnostics,
        )

        closed_orders: list[str] = []
        flatten_error: str | None = None
        try:
            if previous_mode == BotExecutionMode.PRODUCTION:
                closed_orders = await self._bot.flatten_all_positions_reduce_only(self._artifact_id)
        except Exception as exc:  # noqa: BLE001 - lock must survive flatten failure
            flatten_error = f"{type(exc).__name__}: {exc}"
            logger.critical(
                "flatten_failed_lock_still_written",
                artifact_id=self._artifact_id,
                error=flatten_error,
            )
        finally:
            # The .lock file is the durable halt record: write it (and the
            # governance report) even when flattening raised, otherwise a
            # restart would re-arm a halted artifact (docs/14 §kill-switch).
            lock_file = self._lock_dir / f"{self._artifact_id}.lock"
            lock_payload = {
                "artifact_id": self._artifact_id,
                "halted_at_utc": datetime.now(UTC).isoformat(),
                "previous_mode": previous_mode.value,
                "reason_code": reason_code,
                "diagnostics": diagnostics,
                "closed_orders": closed_orders,
                "flatten_error": flatten_error,
            }
            lock_file.write_text(json.dumps(lock_payload, indent=2), encoding="utf-8")
            await self._gov.report_artifact_halted(
                artifact_id=self._artifact_id,
                reason_code=reason_code,
                diagnostics=lock_payload,
            )
        if flatten_error is not None:
            raise RuntimeError(
                f"Flatten failed for artifact '{self._artifact_id}': {flatten_error} "
                "(lock + governance report written)"
            )
