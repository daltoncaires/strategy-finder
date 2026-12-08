"""Atomic Parquet v2.6 writer with ZSTD compression and SHA-256 verification."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq


class AtomicParquetWriter:
    """Writes sorted Polars DataFrames atomically to Parquet v2.6."""

    @staticmethod
    def write_sorted(
        df: pl.DataFrame,
        target_path: Path,
        sort_col: str = "timestamp_us",
        row_group_size: int = 150_000,
    ) -> str:
        """Sort, write atomically via temp file + os.replace, and return SHA-256."""
        target_path.parent.mkdir(parents=True, exist_ok=True)
        sorted_df = df.sort(sort_col) if sort_col in df.columns else df
        tmp_path = target_path.with_name(f".tmp_{os.getpid()}_{target_path.name}")

        table = sorted_df.to_arrow()
        pq.write_table(
            table,
            tmp_path,
            version="2.6",
            compression="zstd",
            compression_level=4,
            row_group_size=row_group_size,
            write_statistics=True,
            write_page_index=True,
            use_dictionary=True,
        )
        os.replace(tmp_path, target_path)

        h = hashlib.sha256()
        with target_path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
