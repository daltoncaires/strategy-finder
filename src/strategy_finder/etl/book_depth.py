"""L2 book-depth adapters: 10 bps depth from external level-2 snapshots.

Binance Vision ``bookTicker`` archives expose only the best bid/ask (L1), so the
default depth metric is an L1 notional proxy.  When a level-2 source is
available, :class:`L2DepthSource` supplies raw price levels and
:func:`aggregate_depth_10bps` computes the notional traded within ±10 bps of the
mid price.  :func:`enrich_book_ticker_depth` joins that metric onto the L1
timeline and tags every row with ``depth_source`` (``L2_10BPS`` or ``L1_PROXY``).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import polars as pl

_LEVEL_COLUMNS = ("timestamp_us", "symbol", "side", "price", "qty")
_DEPTH_SCHEMA: dict[str, pl.DataType] = {
    "timestamp_us": pl.Int64(),
    "symbol": pl.Utf8(),
    "depth_10bps_usdt": pl.Float64(),
}


def compute_depth_10bps(
    bids: Sequence[tuple[float, float]],
    asks: Sequence[tuple[float, float]],
    bps: float = 10.0,
) -> float:
    """Notional within ``bps`` of the mid price for one level-2 snapshot."""
    valid_bids = [(p, q) for p, q in bids if p > 0.0 and q > 0.0]
    valid_asks = [(p, q) for p, q in asks if p > 0.0 and q > 0.0]
    if not valid_bids or not valid_asks:
        return 0.0
    best_bid = max(p for p, _ in valid_bids)
    best_ask = min(p for p, _ in valid_asks)
    mid = (best_bid + best_ask) / 2.0
    if mid <= 0.0:
        return 0.0
    band = bps / 10_000.0
    lower, upper = mid * (1.0 - band), mid * (1.0 + band)
    bid_notional = sum(p * q for p, q in valid_bids if p >= lower)
    ask_notional = sum(p * q for p, q in valid_asks if p <= upper)
    return float(bid_notional + ask_notional)


def aggregate_depth_10bps(levels: pl.DataFrame, bps: float = 10.0) -> pl.DataFrame:
    """Aggregate raw ``(timestamp_us, symbol, side, price, qty)`` levels."""
    missing = set(_LEVEL_COLUMNS) - set(levels.columns)
    if missing:
        raise ValueError(f"L2 depth frame missing columns: {sorted(missing)}")
    if levels.is_empty():
        return pl.DataFrame(schema=_DEPTH_SCHEMA)

    keys = ["timestamp_us", "symbol"]
    side = pl.col("side").str.to_uppercase()
    enriched = (
        levels.with_columns(side.alias("_side"))
        .with_columns(
            pl.when(pl.col("_side") == "BID")
            .then(pl.col("price"))
            .otherwise(None)
            .max()
            .over(keys)
            .alias("_best_bid"),
            pl.when(pl.col("_side") == "ASK")
            .then(pl.col("price"))
            .otherwise(None)
            .min()
            .over(keys)
            .alias("_best_ask"),
        )
        .with_columns(((pl.col("_best_bid") + pl.col("_best_ask")) / 2.0).alias("_mid"))
    )
    band = bps / 10_000.0
    within_band = pl.when(
        ((pl.col("_side") == "BID") & (pl.col("price") >= pl.col("_mid") * (1.0 - band)))
        | ((pl.col("_side") == "ASK") & (pl.col("price") <= pl.col("_mid") * (1.0 + band)))
    ).then(pl.col("price") * pl.col("qty"))
    return (
        enriched.with_columns(within_band.otherwise(0.0).alias("_notional"))
        .group_by(keys)
        .agg(pl.col("_notional").sum().alias("depth_10bps_usdt"))
        .sort(keys)
    )


class L2DepthSource(Protocol):
    """Port for an external level-2 depth archive."""

    def load_levels(self, symbol: str, year: int, month: int) -> pl.DataFrame | None: ...


class ParquetL2DepthSource:
    """Reads Hive-partitioned L2 snapshots from ``root/symbol=.../year=.../month=...``."""

    def __init__(self, root: Path | str) -> None:
        self._root = Path(root)

    def load_levels(self, symbol: str, year: int, month: int) -> pl.DataFrame | None:
        partition = self._root / f"symbol={symbol}" / f"year={year:04d}" / f"month={month:02d}"
        files = sorted(partition.glob("*.parquet")) if partition.is_dir() else []
        if not files:
            return None
        return pl.scan_parquet([str(f) for f in files]).collect()


def enrich_book_ticker_depth(
    book: pl.DataFrame,
    l2_levels: pl.DataFrame | None,
    *,
    bps: float = 10.0,
) -> pl.DataFrame:
    """Replace the L1 proxy with L2 depth where a snapshot exists.

    ``book`` must contain ``timestamp_us``, ``symbol`` and the L1
    ``depth_10bps_usdt``.  The result always carries ``depth_source``.
    """
    required = {"timestamp_us", "symbol", "depth_10bps_usdt"}
    missing = required - set(book.columns)
    if missing:
        raise ValueError(f"Book ticker frame missing columns: {sorted(missing)}")

    if l2_levels is None or l2_levels.is_empty():
        return book.with_columns(pl.lit("L1_PROXY").alias("depth_source"))

    depth = aggregate_depth_10bps(l2_levels, bps=bps)
    if depth.is_empty():
        return book.with_columns(pl.lit("L1_PROXY").alias("depth_source"))

    joined = (
        book.rename({"depth_10bps_usdt": "l1_depth_usdt"})
        .sort("timestamp_us")
        .join_asof(
            depth.sort("timestamp_us"),
            on="timestamp_us",
            by="symbol",
            strategy="backward",
            check_sortedness=False,
        )
    )
    return joined.with_columns(
        pl.coalesce([pl.col("depth_10bps_usdt"), pl.col("l1_depth_usdt")]).alias(
            "depth_10bps_usdt"
        ),
        pl.when(pl.col("depth_10bps_usdt").is_not_null())
        .then(pl.lit("L2_10BPS"))
        .otherwise(pl.lit("L1_PROXY"))
        .alias("depth_source"),
    ).drop("l1_depth_usdt")


def depth_coverage(lakehouse_root: Path | str) -> dict[str, float | int]:
    """Summarise how much of the ingested bookTicker data carries real L2 depth."""
    base = Path(lakehouse_root) / "curated_pit" / "exchange=binance_usdm" / "dataset=book_ticker"
    files = sorted(base.glob("**/*.parquet"))
    if not files:
        return {"rows": 0, "l2_rows": 0, "l1_rows": 0, "l2_share": 0.0}
    scanned = pl.scan_parquet([str(path) for path in files])
    if "depth_source" not in scanned.collect_schema().names():
        # Legacy partitions predate depth_source: report them as L1 proxies
        # honestly instead of crashing on a missing column.
        total = scanned.select(pl.len()).collect().item()
        return {"rows": int(total), "l2_rows": 0, "l1_rows": int(total), "l2_share": 0.0}
    frame = scanned.select("depth_source").collect()
    counts = dict(frame.group_by("depth_source").len().iter_rows())
    l2_rows = int(counts.get("L2_10BPS", 0))
    l1_rows = int(counts.get("L1_PROXY", 0))
    rows = l2_rows + l1_rows
    return {
        "rows": rows,
        "l2_rows": l2_rows,
        "l1_rows": l1_rows,
        "l2_share": round(l2_rows / rows, 6) if rows else 0.0,
    }
