"""Ed25519 SSH signing and verification for StrategyManifest v1 and ratifications."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess  # nosec B404
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class CryptographicSignatureError(RuntimeError):
    """Failure while producing or verifying an SSH Ed25519 signature."""


@dataclass(frozen=True)
class SignedManifestEnvelope:
    """Immutable signed envelope binding a manifest hash to a namespace."""

    payload_sha256: str
    signer_identity: str
    namespace: str
    signature_blob: str


class SshManifestSigner:
    """Signs/verifies manifest bytes via ``ssh-keygen -Y sign|verify`` (Ed25519).

    The binary is resolved with ``shutil.which`` and invoked with a fixed argv
    list (no shell); a missing executable fails closed.
    """

    COMPILER_NAMESPACE = "strategy-finder.manifest.v1"
    PRODUCTION_NAMESPACE = "strategy-finder.prod-ratification.v1"
    PROD_RATIFICATION_NAMESPACE = PRODUCTION_NAMESPACE  # backward-compatible alias

    def __init__(
        self,
        private_key_path: Path | None = None,
        allowed_signers_file: Path | None = None,
    ) -> None:
        self._priv_key = private_key_path.resolve() if private_key_path else None
        self._allowed_signers = allowed_signers_file.resolve() if allowed_signers_file else None

    @staticmethod
    def canonical_sha256(payload: dict[str, Any]) -> str:
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @staticmethod
    def compute_canonical_sha256(manifest_yaml_bytes: bytes) -> str:
        return hashlib.sha256(manifest_yaml_bytes).hexdigest()

    def sign_manifest(
        self,
        manifest_yaml: str,
        signer_identity: str = "strategy-finder-compiler@local",
        namespace: str = COMPILER_NAMESPACE,
    ) -> SignedManifestEnvelope:
        """Sign the canonical UTF-8 manifest bytes and return the envelope."""
        if self._priv_key is None or not self._priv_key.exists():
            raise CryptographicSignatureError(
                f"Private SSH key missing or inaccessible: {self._priv_key}"
            )

        payload_bytes = manifest_yaml.encode("utf-8")
        digest = self.compute_canonical_sha256(payload_bytes)

        try:
            return self._sign_with_keygen(
                manifest_yaml, signer_identity, namespace, payload_bytes, digest
            )
        except subprocess.TimeoutExpired as exc:
            raise CryptographicSignatureError("ssh-keygen -Y sign timed out") from exc

    def _sign_with_keygen(
        self,
        manifest_yaml: str,
        signer_identity: str,
        namespace: str,
        payload_bytes: bytes,
        digest: str,
    ) -> SignedManifestEnvelope:
        keygen = shutil.which("ssh-keygen")
        if keygen is None:
            raise CryptographicSignatureError("ssh-keygen executable not found on PATH")
        with tempfile.TemporaryDirectory(prefix="sf_ssh_sign_") as tmp:
            payload_file = Path(tmp) / "manifest.yaml"
            payload_file.write_bytes(payload_bytes)
            proc = subprocess.run(  # nosec B603
                [
                    keygen,
                    "-Y",
                    "sign",
                    "-f",
                    str(self._priv_key),
                    "-n",
                    namespace,
                    str(payload_file),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )
            sig_file = payload_file.with_name(payload_file.name + ".sig")
            if proc.returncode != 0 or not sig_file.exists():
                raise CryptographicSignatureError(
                    f"ssh-keygen -Y sign failed: {proc.stderr.strip()}"
                )
            sig_blob = sig_file.read_text(encoding="utf-8").strip()

        return SignedManifestEnvelope(
            payload_sha256=digest,
            signer_identity=signer_identity,
            namespace=namespace,
            signature_blob=sig_blob,
        )

    def verify_manifest_signature(
        self,
        manifest_yaml: str,
        envelope: SignedManifestEnvelope,
    ) -> bool:
        """Return True only if both the SHA-256 digest and the SSH signature match."""
        if self._allowed_signers is None or not self._allowed_signers.exists():
            raise CryptographicSignatureError(
                f"allowed_signers file not configured: {self._allowed_signers}"
            )

        payload_bytes = manifest_yaml.encode("utf-8")
        if self.compute_canonical_sha256(payload_bytes) != envelope.payload_sha256:
            return False

        keygen = shutil.which("ssh-keygen")
        if keygen is None:
            raise CryptographicSignatureError("ssh-keygen executable not found on PATH")
        with tempfile.TemporaryDirectory(prefix="sf_ssh_verify_") as tmp:
            sig_file = Path(tmp) / "manifest.yaml.sig"
            sig_file.write_text(envelope.signature_blob + os.linesep, encoding="utf-8")
            try:
                proc = subprocess.run(  # nosec B603
                    [
                        keygen,
                        "-Y",
                        "verify",
                        "-f",
                        str(self._allowed_signers),
                        "-I",
                        envelope.signer_identity,
                        "-n",
                        envelope.namespace,
                        "-s",
                        str(sig_file),
                    ],
                    input=payload_bytes,
                    capture_output=True,
                    check=False,
                    timeout=10,
                )
            except subprocess.TimeoutExpired as exc:
                raise CryptographicSignatureError("ssh-keygen -Y verify timed out") from exc
            return proc.returncode == 0
