"""Deterministic Merkle root over sealed PiT Parquet partitions."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path

_CHUNK = 1024 * 1024


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_merkle_root(paths: Iterable[Path | str]) -> str:
    """Return the SHA-256 Merkle root of the given files.

    Leaves are the SHA-256 of each file's bytes, ordered by resolved path so the
    root is reproducible across machines.  When a level has an odd number of
    nodes, the last node is duplicated before hashing the next level.
    """
    files = sorted((Path(p) for p in paths), key=lambda p: str(p.resolve()))
    if not files:
        raise ValueError("At least one dataset file is required to compute a Merkle root")
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Dataset files not found: {missing}")

    level = [_sha256_file(p) for p in files]
    while len(level) > 1:
        if len(level) % 2 == 1:
            level.append(level[-1])
        level = [
            hashlib.sha256((level[i] + level[i + 1]).encode("ascii")).hexdigest()
            for i in range(0, len(level), 2)
        ]
    return level[0]
