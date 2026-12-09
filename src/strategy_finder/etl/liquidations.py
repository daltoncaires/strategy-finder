"""External liquidation-archive adapters.

Binance Vision does not publish a historical liquidation dataset for USD-M
futures (the ``!forceOrder`` stream is live-only), so liquidation-driven
mechanisms require an external archive.  :class:`LiquidationSource` is the port
and :class:`ParquetLiquidationSource` reads Hive partitions written by such a
collector.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import polars as pl

_REQUIRED = {"timestamp_us", "symbol", "side", "price", "qty"}


class LiquidationSource(Protocol):
    """Port for an external historical liquidation archive."""

    def load_liquidations(self, symbol: str, year: int, month: int) -> pl.DataFrame | None: ...


class ParquetLiquidationSource:
    """Reads ``root/symbol=.../year=.../month=.../*.parquet`` liquidation snapshots."""

    def __init__(self, root: Path | str) -> None:
        self._root = Path(root)

    def load_liquidations(self, symbol: str, year: int, month: int) -> pl.DataFrame | None:
        partition = (
            self._root / f"symbol={symbol}" / f"year={year:04d}" / f"month={month:02d}"
        )
        files = sorted(partition.glob("*.parquet")) if partition.is_dir() else []
        if not files:
            return None
        frame = pl.scan_parquet([str(f) for f in files]).collect()
        missing = _REQUIRED - set(frame.columns)
        if missing:
            raise ValueError(f"Liquidation archive missing columns: {sorted(missing)}")
        return frame
