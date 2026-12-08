"""Domain ports (Protocols) for governance, data lakehouse, and runtime alerts."""

from __future__ import annotations

from typing import Any, Protocol
from uuid import UUID

from strategy_finder.domain.state_machine import CampaignState


class HypothesisCatalogPort(Protocol):
    """Port for querying existing hypothesis signatures and registering ranked hypotheses."""

    async def fetch_existing_signatures(self) -> list[dict[str, Any]]: ...

    async def register_ranked_hypotheses(self, records: list[dict[str, Any]]) -> None: ...


class GovernanceRepoPort(Protocol):
    """Port for atomic campaign state transitions and Bayesian EVOI prior updates."""

    async def commit_transition(
        self,
        campaign_id: UUID,
        from_state: CampaignState,
        to_state: CampaignState,
        failure_taxonomy: str,
        evidence_hash: str,
        elapsed_compute_sec: float,
        metadata: dict[str, Any],
    ) -> None: ...

    async def update_evoi_priors(
        self,
        mechanism_family: str,
        failure_taxonomy: str,
        elapsed_compute_sec: float,
        realized_delta_r: float | None = None,
    ) -> None: ...


class GovernanceAlertPort(Protocol):
    """Port for reporting live runtime kill-switch events back to governance."""

    async def report_artifact_halted(
        self,
        artifact_id: str,
        reason: str,
        telemetry: dict[str, Any],
    ) -> None: ...


class ManifestSourcePort(Protocol):
    """Port for loading compiled StrategyManifest v1 payloads."""

    def load_manifest(self, artifact_id: str) -> dict[str, Any]: ...
