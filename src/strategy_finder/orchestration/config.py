"""Validated campaign configuration for the CLI and orchestration layer."""

from __future__ import annotations

import re
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from strategy_finder.orchestration.metrics import AlertThresholds
from strategy_finder.stages.s01_economic_intelligence import IntelligenceBrief


class FeasibilityConfig(BaseModel):
    """Inputs for the Stage 03 capital/capacity/friction gate."""

    model_config = ConfigDict(extra="forbid")

    initial_capital_brl: float
    usd_brl_rate: float
    annual_hurdle_brl: float
    expected_annual_gross_return_brl: float
    max_gross_leverage: float
    target_concurrent_positions: int
    maker_ratio: float
    median_spread_bps: float
    bar_volatility_pct: float
    avg_holding_bars: float
    min_notional_usdt: float
    adv_30d_usdt: float


class EconConfig(BaseModel):
    """Inputs for the Stage 09 dual-ledger BRL accounting gate."""

    model_config = ConfigDict(extra="forbid")

    initial_capital_brl: float
    strategy_return_usdt: float
    usd_brl_entry_ask: float
    usd_brl_exit_bid: float
    tesouro_selic_net_brl_return: float
    selic_effective_return: float
    sofr_return: float
    horizon_years: float
    max_drawdown_oos: float
    spot_fee: float = 0.001
    ir_rate: float = 0.15
    hedge_cost_annual: float = 0.0045


class BracketTier(BaseModel):
    """One tier of the Binance USD-M maintenance-margin ladder."""

    model_config = ConfigDict(extra="forbid")

    notional_cap_usdt: float | None = None
    mmr: float
    ma: float
    max_leverage: float


class IntelligenceConfig(BaseModel):
    """Optional explicit Stage 01 brief (bypasses literature discovery)."""

    model_config = ConfigDict(extra="forbid")

    mechanism_family: str
    market_friction: str
    literature_ref: str
    falsification_criterion: str = ""
    target_cadence: str = "1m"
    expected_holding_bars: tuple[int, int] = (12, 36)
    required_features: list[str] = Field(default_factory=lambda: ["close"])
    planned_variant_count_m: int = 1
    universe_profile: str | None = None

    def to_brief(self) -> IntelligenceBrief:
        return IntelligenceBrief(
            mechanism_family=self.mechanism_family,
            market_friction=self.market_friction,
            literature_ref=self.literature_ref,
            falsification_criterion=self.falsification_criterion,
            target_cadence=self.target_cadence,
            expected_holding_bars=self.expected_holding_bars,
            required_features=tuple(self.required_features),
            planned_variant_count_m=self.planned_variant_count_m,
            universe_profile=self.universe_profile,
        )


class CampaignConfig(BaseModel):
    """End-to-end campaign dependency file."""

    model_config = ConfigDict(extra="forbid")

    lakehouse_root: str = "lakehouse"
    manifest_path: str
    cache_dir: str = "cache"
    manifest_start_utc: str
    manifest_end_utc: str
    feasibility: FeasibilityConfig
    planned_bars: int = Field(gt=0)
    min_required_bars: int | None = None
    dataset_merkle_root: str | None = None
    dataset_paths: list[str] = Field(default_factory=list)
    calibration_hash: str
    calibration_passed: bool
    returns_dir: str = "returns"
    usd_brl_rate: float = Field(gt=0.0)
    variant_indices: list[int] = Field(default_factory=lambda: [0])
    brackets: dict[str, list[BracketTier]] | None = None
    signer_private_key: str
    allowed_signers: str
    returns_parquet: str | None = None
    econ: EconConfig
    production_manifest: str
    intelligence: IntelligenceConfig | None = None
    literature_catalog: str | None = None
    literature_url: str | None = None
    discovery_limit: int = Field(default=3, ge=1)
    stage08_best_variant_idx: int = 0
    stage08_historical_trials: int = 0
    stage08_perturbed_oos_sharpe: float | None = None
    derive_econ_from_sim: bool = True
    macro_lakehouse_root: str | None = None
    duckdb_memory_limit: str = "4GB"
    duckdb_threads: int = Field(default=4, ge=1)
    duckdb_preserve_insertion_order: bool = False
    #: Load per-contract specs from the lakehouse for the docs/12 Stage 03 gate.
    feasibility_from_lakehouse: bool = False

    @field_validator("duckdb_memory_limit")
    @classmethod
    def _validate_memory_limit(cls, v: str) -> str:
        # The value is interpolated into a DuckDB SET statement, which cannot
        # take bound parameters — restrict it to a plain size literal.
        if not re.fullmatch(r"\d+(\.\d+)?\s?(KB|MB|GB|TB)", v.strip(), re.IGNORECASE):
            raise ValueError(f"Invalid duckdb_memory_limit: {v!r} (expected e.g. '4GB')")
        return v.strip()

    alert_stage_max_seconds: float = Field(default=900.0, gt=0.0)
    alert_max_failure_rate: float = Field(default=0.05, ge=0.0, le=1.0)
    alert_max_budget_exhaustions: int = Field(default=0, ge=0)

    def alert_thresholds(self) -> AlertThresholds:
        return AlertThresholds(
            stage_max_seconds=self.alert_stage_max_seconds,
            max_failure_rate=self.alert_max_failure_rate,
            max_budget_exhaustions=self.alert_max_budget_exhaustions,
        )

    @model_validator(mode="after")
    def _check_variants(self) -> CampaignConfig:
        if not self.variant_indices:
            raise ValueError("variant_indices must contain at least one index")
        if len(set(self.variant_indices)) != len(self.variant_indices):
            raise ValueError("variant_indices must be unique")
        if self.literature_catalog and self.literature_url:
            raise ValueError("Provide either literature_catalog or literature_url, not both")
        return self


def load_campaign_config(path: Path | str) -> CampaignConfig:
    """Read and validate a campaign YAML dependency file."""
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return CampaignConfig.model_validate(payload)
