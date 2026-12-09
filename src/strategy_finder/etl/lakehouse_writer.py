"""Atomic Parquet v2.6 writer with ZSTD, page index and SHA-256 verification."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq


class AtomicParquetWriter:
    """Writes sorted Polars DataFrames atomically to Parquet v2.6."""

    @staticmethod
    def write_sorted(
        df: pl.DataFrame,
        target_path: Path,
        sort_col: str = "timestamp_us",
        row_group_size: int = 150_000,
        delta_encoded_cols: tuple[str, ...] = ("timestamp_us", "available_at_us"),
    ) -> str:
        """Sort, write atomically via temp file + os.replace, and return SHA-256."""
        if df.is_empty():
            raise ValueError(f"Refusing to write an empty partition: {target_path}")

        target_path.parent.mkdir(parents=True, exist_ok=True)
        sorted_df = df.sort(sort_col) if sort_col in df.columns else df
        tmp_path = target_path.with_name(f".tmp_{os.getpid()}_{target_path.name}")
        table: pa.Table = sorted_df.to_arrow()

        column_encoding: dict[str, str] = {}
        use_dictionary: list[str] = []
        for field in table.schema:
            if field.name in delta_encoded_cols and pa.types.is_integer(field.type):
                column_encoding[field.name] = "DELTA_BINARY_PACKED"
            elif pa.types.is_string(field.type) or pa.types.is_large_string(field.type):
                use_dictionary.append(field.name)

        try:
            pq.write_table(
                table,
                tmp_path,
                version="2.6",
                compression="zstd",
                compression_level=4,
                row_group_size=row_group_size,
                column_encoding=column_encoding or None,
                use_dictionary=use_dictionary or False,
                write_statistics=True,
                write_page_index=True,
            )
            os.replace(tmp_path, target_path)
        finally:
            tmp_path.unlink(missing_ok=True)

        h = hashlib.sha256()
        with target_path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
