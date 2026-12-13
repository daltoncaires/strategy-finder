"""Stage 10: Decision & Knowledge admission (signed manifest into Shadow Incubation)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import yaml

from strategy_finder.adapters.ssh_signer import SshManifestSigner
from strategy_finder.domain.state_machine import (
    CampaignContext,
    CampaignState,
    StageOutcome,
)
from strategy_finder.domain.taxonomy import FailureTaxonomy
from strategy_finder.stages.s06_declarative_compiler import CompiledManifestSpec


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
        validation_proofs_provider: Callable[[CampaignContext], dict[str, object]] | None = None,
    ) -> None:
        self._builder = manifest_builder
        self._signer = signer
        self._identity = signer_identity
        self._proofs_provider = validation_proofs_provider

    def set_validation_proofs_provider(
        self, provider: Callable[[CampaignContext], dict[str, object]] | None
    ) -> None:
        """Wire gate evidence (05/08/09) captured by the pipeline runner."""
        if provider is not None and self._proofs_provider is None:
            self._proofs_provider = provider

    @property
    def stage_name(self) -> str:
        return "stage_10_decision_knowledge"

    async def execute(self, ctx: CampaignContext) -> StageOutcome:
        if self._builder is None or self._signer is None:
            raise RuntimeError("Stage 10 requires a manifest builder and an SSH signer.")

        manifest_yaml = await self._builder.build_manifest_yaml(ctx)
        if self._proofs_provider is not None:
            proofs = self._proofs_provider(ctx)
            if proofs:
                manifest_yaml = self._inject_validation_proofs(manifest_yaml, proofs)
        # Contract validation before any signature is emitted (docs/02 §7):
        # the compiler spec (DAG, sizing, parity cases) must parse from the
        # exact artifact layout being signed — both flattened and
        # StrategyManifest v1 shapes are accepted via from_manifest().
        document = yaml.safe_load(manifest_yaml)
        if not isinstance(document, dict):
            raise ValueError("Built manifest YAML must be a mapping.")
        spec = CompiledManifestSpec.from_manifest(document)
        if not spec.parity_verification.test_cases:
            raise ValueError(
                "Manifest parity_verification.test_cases must contain at least "
                "one golden case before signing (fail-closed)."
            )
        artifact_id = self._artifact_id(manifest_yaml, ctx)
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
                "artifact_id": artifact_id,
                "manifest_sha256": envelope.payload_sha256,
                "manifest_yaml": manifest_yaml,
                "signer_identity": envelope.signer_identity,
                "signature_blob": envelope.signature_blob,
                "deployment_stage": "SHADOW_INCUBATION",
            },
        )

    @staticmethod
    def _inject_validation_proofs(manifest_yaml: str, proofs: dict[str, object]) -> str:
        """Replace metadata.validation_proofs placeholders with measured gate
        evidence before signing (docs/02 §2).  Only keys actually measured are
        overwritten; unmeasured keys keep the template values."""
        document = yaml.safe_load(manifest_yaml)
        if not isinstance(document, dict):
            raise ValueError("Built manifest YAML must be a mapping.")
        metadata = document.setdefault("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError("Manifest metadata must be a mapping.")
        current = metadata.get("validation_proofs") or {}
        if not isinstance(current, dict):
            raise ValueError("Manifest metadata.validation_proofs must be a mapping.")
        metadata["validation_proofs"] = {**current, **proofs}
        return yaml.safe_dump(document, sort_keys=True)

    @staticmethod
    def _artifact_id(manifest_yaml: str, ctx: CampaignContext) -> str:
        try:
            document = yaml.safe_load(manifest_yaml) or {}
            artifact_id = (document.get("metadata") or {}).get("artifact_id")
        except (yaml.YAMLError, AttributeError) as exc:
            raise ValueError("Manifest YAML is malformed; cannot extract artifact_id.") from exc
        if not artifact_id:
            raise ValueError(
                "Manifest metadata.artifact_id is required before signing; "
                "refusing to fabricate an artifact id from the campaign id."
            )
        return str(artifact_id)
