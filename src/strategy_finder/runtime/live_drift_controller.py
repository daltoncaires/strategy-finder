"""Live safety & statistical drift controller inside the Trader Bot."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class EwmaSlippageState:
    """EWMA monitor for live execution slippage."""

    window_trades: int
    halt_above_bps: float
    ewma_value: float = 0.0
    observations: int = 0

    def update(self, slippage_bps: float) -> bool:
        alpha = 2.0 / (self.window_trades + 1.0)
        self.ewma_value = (
            slippage_bps
            if self.observations == 0
            else alpha * slippage_bps + (1.0 - alpha) * self.ewma_value
        )
        self.observations += 1
        return self.observations >= 5 and self.ewma_value > self.halt_above_bps


@dataclass
class PageHinkleyCusumState:
    """Page-Hinkley CUSUM monitor for alpha decay."""

    expected_mean: float
    expected_std: float
    delta: float = 0.0005
    threshold_h: float = 4.0
    cumulative_sum: float = 0.0
    max_cumulative_sum: float = 0.0

    def update(self, net_return: float) -> bool:
        # m_k = sum(r_j - (mu_0 - delta)), PH_k = M_k - m_k
        self.cumulative_sum += net_return - (self.expected_mean - self.delta)
        self.max_cumulative_sum = max(self.max_cumulative_sum, self.cumulative_sum)
        ph_stat = self.max_cumulative_sum - self.cumulative_sum
        return ph_stat > (self.threshold_h * self.expected_std)


class LiveArtifactGuardController:
    """Fail-closed live runtime guard with .lock persistence."""

    def __init__(self, lock_dir: Path) -> None:
        self.lock_dir = lock_dir
        self.lock_dir.mkdir(parents=True, exist_ok=True)
        self.mode: str = "DISARMED"
        self.peak_equity_usdt: float = 0.0

    def arm(self, artifact_id: str, initial_equity_usdt: float) -> None:
        lock_file = self.lock_dir / f"{artifact_id}.lock"
        if lock_file.exists():
            raise RuntimeError(f"Artifact {artifact_id} is locked: {lock_file}")
        self.peak_equity_usdt = initial_equity_usdt
        self.mode = "ARMED"

    def trigger_flatten_and_lock(
        self, artifact_id: str, reason: str, telemetry: dict[str, Any]
    ) -> Path:
        self.mode = "LOCKED_HALTED"
        lock_file = self.lock_dir / f"{artifact_id}.lock"
        lock_file.write_text(
            json.dumps({"artifact_id": artifact_id, "reason": reason, "telemetry": telemetry}),
            encoding="utf-8",
        )
        return lock_file
