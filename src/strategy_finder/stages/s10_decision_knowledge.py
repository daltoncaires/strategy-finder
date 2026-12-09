"""Stage 10: Decision & Knowledge admission (signed manifest into Shadow Incubation)."""

from __future__ import annotations

from typing import Protocol

import yaml

from strategy_finder.adapters.ssh_signer import SshManifestSigner
from strategy_finder.domain.state_machine import (
    CampaignContext,
    CampaignState,
    StageOutcome,
)
from strategy_finder.domain.taxonomy import FailureTaxonomy


class ManifestBuilderPort(Protocol):
    """Builds the StrategyManifest v1 YAML for a qualified campaign."""

    async def build_manifest_yaml(self, ctx: CampaignContext) -> str: ...


class Stage10DecisionKnowledge:
    """Emits the signed StrategyManifest v1 and admits the strategy to SHADOW.

    Autonomy stops here: promotion to ``10_ADMITTED_PRODUCTION`` requires a
    human co-signature (``strategy-finder.prod-ratification.v1``).
    """

    def __init__(
        self,
        manifest_builder: ManifestBuilderPort | None = None,
        signer: SshManifestSigner | None = None,
        signer_identity: str = "strategy-finder-compiler@local",
    ) -> None:
        self._builder = manifest_builder
        self._signer = signer
        self._identity = signer_identity

    @property
    def stage_name(self) -> str:
        return "stage_10_decision_knowledge"

    async def execute(self, ctx: CampaignContext) -> StageOutcome:
        if self._builder is None or self._signer is None:
            raise RuntimeError("Stage 10 requires a manifest builder and an SSH signer.")

        manifest_yaml = await self._builder.build_manifest_yaml(ctx)
        envelope = self._signer.sign_manifest(
            manifest_yaml,
            signer_identity=self._identity,
            namespace=SshManifestSigner.COMPILER_NAMESPACE,
        )
        if not self._signer.verify_manifest_signature(manifest_yaml, envelope):
            raise PermissionError("Compiler signature could not be verified; refusing admission.")

        return StageOutcome(
            next_state=CampaignState.ADMITTED_SHADOW,
            failure_taxonomy=FailureTaxonomy.NONE,
            evidence_payload={
                "artifact_id": self._artifact_id(manifest_yaml, ctx),
                "manifest_sha256": envelope.payload_sha256,
                "manifest_yaml": manifest_yaml,
                "signer_identity": envelope.signer_identity,
                "signature_blob": envelope.signature_blob,
                "deployment_stage": "SHADOW_INCUBATION",
            },
        )

    @staticmethod
    def _artifact_id(manifest_yaml: str, ctx: CampaignContext) -> str:
        try:
            document = yaml.safe_load(manifest_yaml) or {}
            artifact_id = document.get("metadata", {}).get("artifact_id")
        except (yaml.YAMLError, AttributeError):
            artifact_id = None
        return str(artifact_id) if artifact_id else f"art_{ctx.campaign_id.hex[:32]}"

    def admit(self, manifest_sha256: str, compiler_signature_valid: bool) -> StageOutcome:
        """Pure admission check retained for callers that already signed the manifest."""
        if not compiler_signature_valid:
            raise PermissionError("Compiler SSH signature invalid; cannot admit to SHADOW")
        return StageOutcome(
            next_state=CampaignState.ADMITTED_SHADOW,
            failure_taxonomy=FailureTaxonomy.NONE,
            evidence_payload={"manifest_sha256": manifest_sha256},
        )
