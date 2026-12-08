"""Stage 06: Declarative DAG Compiler (StrategyManifest v1 -> Polars LazyFrame)."""

from __future__ import annotations

from graphlib import TopologicalSorter
from typing import Any, Literal

import polars as pl
from pydantic import BaseModel, Field, field_validator


class FeatureNodeSpec(BaseModel):
    """Single node in the causal feature DAG."""

    id: str
    op: Literal[
        "LOG_RETURN",
        "PCT_CHANGE",
        "ROLLING_STD",
        "ROLLING_ZSCORE",
        "EMA",
        "BOOK_SPREAD_BPS",
    ]
    inputs: list[str]
    params: dict[str, Any] = Field(default_factory=dict)

    @field_validator("params")
    @classmethod
    def _forbid_lookahead(cls, v: dict[str, Any]) -> dict[str, Any]:
        if v.get("lag", 1) < 1:
            raise ValueError("lag must be >= 1 (no look-ahead)")
        if "window" in v and v["window"] < 2:
            raise ValueError("window must be >= 2")
        return v


class SizingSpec(BaseModel):
    """Position sizing specification."""

    method: Literal["INVERSE_VOLATILITY_TARGET", "EQUAL_WEIGHT"]
    target_annual_vol: float = 0.15
    max_weight_per_asset: float = 0.25
    max_gross_leverage: float = 2.0


class Stage06DeclarativeCompiler:
    """Compiles causal feature DAGs and computes target weights."""

    @staticmethod
    def topological_order(nodes: list[FeatureNodeSpec]) -> list[FeatureNodeSpec]:
        node_map = {n.id: n for n in nodes}
        graph = {n.id: [inp for inp in n.inputs if inp in node_map] for n in nodes}
        order = list(TopologicalSorter(graph).static_order())
        return [node_map[nid] for nid in order]

    @staticmethod
    def compute_weights(
        signals: pl.Series,
        volatilities: pl.Series,
        sizing: SizingSpec,
    ) -> pl.Series:
        """Compute target portfolio weights for INVERSE_VOLATILITY_TARGET or EQUAL_WEIGHT."""
        active = signals.abs() > 0
        n_active = int(active.sum())
        if n_active == 0:
            return pl.Series("weight", [0.0] * len(signals), dtype=pl.Float64)

        if sizing.method == "EQUAL_WEIGHT":
            raw = signals.cast(pl.Float64) / float(n_active)
        else:
            safe_vol = volatilities.clip(lower_bound=1e-6)
            raw = (
                signals.cast(pl.Float64) * (sizing.target_annual_vol / safe_vol)
            ) / float(n_active)

        clipped = raw.clip(-sizing.max_weight_per_asset, sizing.max_weight_per_asset)
        gross = float(clipped.abs().sum())
        if gross > sizing.max_gross_leverage and gross > 0.0:
            clipped = clipped * (sizing.max_gross_leverage / gross)
        return clipped
