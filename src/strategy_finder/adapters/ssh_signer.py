"""Ed25519 SSH signing and verification for StrategyManifest v1."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any


class SshManifestSigner:
    """Signs and verifies canonical JSON payloads via ssh-keygen -Y."""

    COMPILER_NAMESPACE = "strategy-finder.manifest.v1"
    PROD_RATIFICATION_NAMESPACE = "strategy-finder.prod-ratification.v1"

    @staticmethod
    def canonical_sha256(payload: dict[str, Any]) -> str:
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @staticmethod
    def sign_payload(payload_hash: str, private_key_path: Path, namespace: str) -> str:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as tf:
            tf.write(payload_hash)
            tmp_path = Path(tf.name)
        try:
            subprocess.run(
                [
                    "ssh-keygen",
                    "-Y",
                    "sign",
                    "-f",
                    str(private_key_path),
                    "-n",
                    namespace,
                    str(tmp_path),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            )
            sig_path = tmp_path.with_suffix(tmp_path.suffix + ".sig")
            return sig_path.read_text(encoding="utf-8")
        finally:
            tmp_path.unlink(missing_ok=True)
            tmp_path.with_suffix(tmp_path.suffix + ".sig").unlink(missing_ok=True)

    @staticmethod
    def verify_payload(
        payload_hash: str,
        signature_blob: str,
        allowed_signers_path: Path,
        signer_identity: str,
        namespace: str,
    ) -> bool:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False) as sig_f:
            sig_f.write(signature_blob)
            sig_path = Path(sig_f.name)
        try:
            res = subprocess.run(
                [
                    "ssh-keygen",
                    "-Y",
                    "verify",
                    "-f",
                    str(allowed_signers_path),
                    "-I",
                    signer_identity,
                    "-n",
                    namespace,
                    "-s",
                    str(sig_path),
                ],
                input=payload_hash,
                capture_output=True,
                text=True,
                timeout=10,
            )
            return res.returncode == 0
        finally:
            sig_path.unlink(missing_ok=True)
