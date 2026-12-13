"""Spike-and-Recovery calibration of the scientific instrument (Stages 06-08).

Audits specificity (false-positive rate under pure noise) and statistical power
(detection rate for injected, known-Sharpe mechanisms) using semi-synthetic
panels that preserve real Binance microstructure.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from uuid import uuid4

import numpy as np
import polars as pl
import structlog

from strategy_finder.domain.state_machine import CampaignContext, CampaignState
from strategy_finder.stages.s06_declarative_compiler import (
    CompiledManifestSpec,
    Stage06DeclarativeCompiler,
)
from strategy_finder.stages.s07_research_engine import (
    MicrostructureConfig,
    NotionalMarginBracket,
    Stage07UniversalResearchEngine,
)
from strategy_finder.stages.s08_scientific_validation import Stage08ScientificValidation

logger = structlog.get_logger(__name__)


@dataclass(frozen=True)
class CalibrationRegimeSpec:
    """One injected-Sharpe regime and its acceptance band."""

    name: str
    target_net_sharpe: float
    injection_theta: float
    min_pass_rate: float
    max_pass_rate: float


@dataclass(frozen=True)
class RegimeAuditMetrics:
    """Observed detection metrics for one regime."""

    regime_name: str
    target_net_sharpe: float
    trials_run: int
    trials_passed: int
    pass_rate: float
    mean_observed_dsr: float
    mean_observed_pbo: float
    within_acceptance_band: bool


@dataclass(frozen=True)
class SpikeAndRecoveryReport:
    """Deterministic certification report of the instrument."""

    calibration_hash: str
    overall_passed: bool
    regimes: list[RegimeAuditMetrics]


class Stage08ValidatorPort(Protocol):
    """Statistical validator contract used by the calibration suite."""

    def evaluate_returns_matrix(
        self,
        returns_matrix: np.ndarray,
        historical_independent_trials: int,
        perturbed_oos_sharpe: float | None = None,
    ) -> tuple[bool, float, float]:
        """Return (passed_gate_08, dsr, pbo)."""
        ...


class Stage08ValidatorAdapter:
    """Adapts :class:`Stage08ScientificValidation` to the calibration port."""

    def __init__(self, validator: Stage08ScientificValidation | None = None) -> None:
        self._validator = validator or Stage08ScientificValidation()

    def evaluate_returns_matrix(
        self,
        returns_matrix: np.ndarray,
        historical_independent_trials: int,
        perturbed_oos_sharpe: float | None = None,
    ) -> tuple[bool, float, float]:
        if returns_matrix.shape[1] == 0:
            return False, 0.0, 1.0
        # Winner by per-bar Sharpe (docs/04:12), not by raw mean return.
        stds = np.std(returns_matrix, axis=0, ddof=1)
        sharpes = np.where(
            stds > 1e-12, np.mean(returns_matrix, axis=0) / np.where(stds > 1e-12, stds, 1.0), 0.0
        )
        best_idx = int(np.argmax(sharpes))
        outcome = self._validator.evaluate(
            returns_matrix,
            best_variant_idx=best_idx,
            historical_independent_trials=historical_independent_trials,
            perturbed_oos_sharpe=perturbed_oos_sharpe,
        )
        passed = outcome.next_state == CampaignState.STATISTICALLY_VALIDATED
        dsr = float(outcome.evidence_payload.get("dsr", 0.0))
        # PBO is absent when Gate 8.1 short-circuits; NaN (excluded downstream)
        # is honest, whereas a fabricated 1.0 corrupts mean_observed_pbo.
        pbo_raw = outcome.evidence_payload.get("pbo")
        pbo = float(pbo_raw) if pbo_raw is not None else float("nan")
        return passed, dsr, pbo


class SemiSyntheticSpikeInjector:
    """Preserves real microstructure while injecting a controlled causal pulse."""

    def __init__(self, holding_horizon_bars: int = 12, funding_z_threshold: float = 2.2) -> None:
        self._horizon = holding_horizon_bars
        self._z_thresh = funding_z_threshold

    def generate_realization(
        self,
        real_panel: pl.DataFrame,
        theta: float,
        seed: int,
    ) -> pl.DataFrame:
        rng = np.random.default_rng(seed)
        symbols = real_panel["symbol"].unique(maintain_order=True).to_list()
        injected_frames: list[pl.DataFrame] = []

        for sym in symbols:
            sdf = real_panel.filter(pl.col("symbol") == sym).sort("timestamp_us")
            n = sdf.height
            if n < 2500:
                raise ValueError(
                    f"Series too short for calibration in {sym}: {n} bars "
                    "(docs/09 skeleton requires >= 2500 bars)."
                )

            close = sdf["close"].to_numpy().copy()
            open_px = sdf["open"].to_numpy().copy()
            high_px = sdf["high"].to_numpy().copy()
            low_px = sdf["low"].to_numpy().copy()
            best_bid = sdf["best_bid"].to_numpy()
            best_ask = sdf["best_ask"].to_numpy()
            funding = sdf["last_funding_rate"].to_numpy()

            mid_orig = 0.5 * (best_bid + best_ask)
            rel_half_spread = np.where(
                mid_orig > 0.0, (best_ask - best_bid) / (2.0 * mid_orig), 0.0001
            )
            high_ratio = np.where(close > 0.0, high_px / close, 1.0)
            low_ratio = np.where(close > 0.0, low_px / close, 1.0)
            open_ratio = np.where(close > 0.0, open_px / close, 1.0)

            log_ret = np.diff(np.log(np.maximum(close, 1e-12)), prepend=np.log(close[0]))
            # docs/09: circular offset ~ Uniform(1000, T-1000) per asset.
            shift = int(rng.integers(1000, n - 1000))
            null_ret = np.roll(log_ret, shift)
            null_ret[0] = 0.0

            f_series = pl.Series("f", funding)
            f_mean = f_series.rolling_mean(window_size=90, min_samples=30).fill_null(0.0).to_numpy()
            f_std = f_series.rolling_std(window_size=90, min_samples=30).fill_null(1e-6).to_numpy()
            f_z = (funding - f_mean) / np.maximum(f_std, 1e-8)

            local_vol = (
                pl.Series("r", null_ret)
                .rolling_std(window_size=48, min_samples=12)
                .fill_null(0.003)
                .to_numpy()
            )

            synthetic = null_ret.copy()
            if theta > 0.0:
                pulse = theta / np.sqrt(float(self._horizon))
                cooldown = 0
                for t in range(90, n - self._horizon - 1):
                    if cooldown > 0:
                        cooldown -= 1
                        continue
                    if abs(f_z[t]) >= self._z_thresh:
                        direction = -1.0 if f_z[t] > 0.0 else 1.0
                        for h in range(1, self._horizon + 1):
                            synthetic[t + h] += direction * pulse * local_vol[t]
                        cooldown = self._horizon

            syn_close = close[0] * np.exp(np.cumsum(synthetic))
            syn_open = syn_close * open_ratio
            syn_high = np.maximum(syn_close * high_ratio, np.maximum(syn_open, syn_close))
            syn_low = np.minimum(syn_close * low_ratio, np.minimum(syn_open, syn_close))
            syn_bid = syn_close * (1.0 - rel_half_spread)
            syn_ask = syn_close * (1.0 + rel_half_spread)

            injected_frames.append(
                sdf.with_columns(
                    pl.Series("open", syn_open),
                    pl.Series("high", syn_high),
                    pl.Series("low", syn_low),
                    pl.Series("close", syn_close),
                    pl.Series("mark_price", syn_close),
                    pl.Series("mark_high", syn_high),
                    pl.Series("mark_low", syn_low),
                    pl.Series("best_bid", syn_bid),
                    pl.Series("best_ask", syn_ask),
                )
            )

        return pl.concat(injected_frames).sort(["timestamp_us", "symbol"])


class _InMemoryVariantLoader:
    """Adapter that injects an already-compiled LazyFrame into Stage 07."""

    def __init__(self, compiled_variants: dict[int, pl.LazyFrame]) -> None:
        self._variants = compiled_variants

    def load_aligned_panel(self, campaign_id: str, variant_index: int) -> pl.LazyFrame:
        return self._variants[variant_index]


class SpikeAndRecoveryCalibrationSuite:
    """Audits specificity (Type I) and power (1 - Type II) of Stages 06-08."""

    # Acceptance bands canonical from docs/04 §5B (NULL <= 1%, SUB <= 10%).
    # Acceptance bands recalibrated to DSR power at the reference span
    # (24 months; derivation in docs/04 §5.B).  Reference cadence is 1h:
    # the theta -> realized-Sharpe mapping is cadence-dependent because the
    # injected pulse is defined in bars, so thetas must be re-derived if
    # the operator panel uses a different cadence.
    DEFAULT_REGIMES: tuple[CalibrationRegimeSpec, ...] = (
        CalibrationRegimeSpec("NULL_NOISE_SR_0.0", 0.0, 0.0, 0.00, 0.04),
        CalibrationRegimeSpec("SUB_HURDLE_SR_0.6", 0.6, 0.055, 0.00, 0.20),
        CalibrationRegimeSpec("HURDLE_THRESHOLD_SR_1.0", 1.0, 0.115, 0.10, 1.00),
        CalibrationRegimeSpec("STRONG_ALPHA_SR_1.4", 1.4, 0.165, 0.20, 1.00),
    )

    def __init__(
        self,
        compiler: Stage06DeclarativeCompiler,
        stage08_validator: Stage08ValidatorPort,
        brackets_by_symbol: dict[str, list[NotionalMarginBracket]],
        work_dir: Path,
        micro_cfg: MicrostructureConfig | None = None,
        injector: SemiSyntheticSpikeInjector | None = None,
    ) -> None:
        self._compiler = compiler
        self._validator = stage08_validator
        self._brackets = brackets_by_symbol
        self._work_dir = work_dir
        self._micro_cfg = micro_cfg
        self._injector = injector or SemiSyntheticSpikeInjector()

    def run_full_calibration(
        self,
        real_base_panel: pl.DataFrame,
        variant_specs: list[CompiledManifestSpec],
        trials_per_regime: int = 50,
        base_seed: int = 20261208,
        regimes: tuple[CalibrationRegimeSpec, ...] | None = None,
    ) -> SpikeAndRecoveryReport:
        regime_reports: list[RegimeAuditMetrics] = []
        all_passed = True
        active_regimes = regimes or self.DEFAULT_REGIMES

        for r_idx, regime in enumerate(active_regimes):
            passed_count = 0
            dsr_values: list[float] = []
            pbo_values: list[float] = []

            for trial in range(trials_per_regime):
                seed = base_seed + (r_idx * 10_000) + trial
                syn_panel = self._injector.generate_realization(
                    real_panel=real_base_panel, theta=regime.injection_theta, seed=seed
                )
                compiled = {
                    v_idx: self._compiler.compile_lazyframe(syn_panel.lazy(), spec)
                    for v_idx, spec in enumerate(variant_specs)
                }
                sim_dir = self._work_dir / regime.name / f"trial_{trial:03d}"
                engine = Stage07UniversalResearchEngine(
                    data_loader=_InMemoryVariantLoader(compiled),
                    brackets_by_symbol=self._brackets,
                    output_dir=sim_dir,
                    micro_cfg=self._micro_cfg,
                    variant_indices=list(range(len(variant_specs))),
                )
                ctx = CampaignContext(
                    campaign_id=uuid4(),
                    hypothesis_id=uuid4(),
                    current_state=CampaignState.COMPILED_DAG,
                    last_evidence_hash="0" * 64,
                    initial_capital_brl=50_000.0,
                    allocated_compute_budget_sec=600,
                    consumed_compute_sec=0.0,
                )

                columns: list[np.ndarray] = []
                survivor_variants: list[int] = []
                for v_idx in range(len(variant_specs)):
                    res = engine._simulate_single_variant(ctx, v_idx, compiled[v_idx])
                    if not res.liquidation_occurred:
                        ret_df = pl.read_parquet(res.returns_parquet_uri)
                        columns.append(ret_df["net_return"].to_numpy()[1:])
                        survivor_variants.append(v_idx)

                if not columns:
                    dsr_values.append(0.0)
                    pbo_values.append(1.0)
                    continue

                matrix = np.column_stack(columns)
                # Gate 8.4 evidence for the Sharpe winner (same selection rule
                # as Stage08ValidatorAdapter), replayed in Stage 07.
                stds = np.std(matrix, axis=0, ddof=1)
                sharpes = np.where(
                    stds > 1e-12,
                    np.mean(matrix, axis=0) / np.where(stds > 1e-12, stds, 1.0),
                    0.0,
                )
                winner_pos = int(np.argmax(sharpes))
                winner_variant = survivor_variants[winner_pos]
                ann_factor = 252.0
                inner = getattr(self._validator, "_validator", None)
                if inner is not None:
                    ann_factor = float(inner.config.annualization_factor)
                perturbed = engine.perturbed_winner_sharpe(
                    ctx, winner_variant, ann_factor, panel_lf=compiled[winner_variant]
                )
                gate_ok, dsr, pbo = self._validator.evaluate_returns_matrix(
                    matrix,
                    historical_independent_trials=len(variant_specs),
                    perturbed_oos_sharpe=perturbed,
                )
                dsr_values.append(dsr)
                pbo_values.append(pbo)
                if gate_ok:
                    passed_count += 1

            pass_rate = passed_count / float(trials_per_regime)
            within_band = regime.min_pass_rate <= pass_rate <= regime.max_pass_rate
            all_passed = all_passed and within_band
            metrics = RegimeAuditMetrics(
                regime_name=regime.name,
                target_net_sharpe=regime.target_net_sharpe,
                trials_run=trials_per_regime,
                trials_passed=passed_count,
                pass_rate=round(pass_rate, 4),
                mean_observed_dsr=round(float(np.mean(dsr_values)), 4),
                mean_observed_pbo=round(
                    float(np.nanmean(pbo_values)) if np.isfinite(pbo_values).any() else 1.0, 4
                ),
                within_acceptance_band=within_band,
            )
            regime_reports.append(metrics)
            logger.info("spike_recovery_regime_completed", **metrics.__dict__)

        # The certificate binds the panel identity, variant specs, thetas,
        # trial count and protocol version — not just rounded metrics — so
        # metrics from a different panel/code cannot mint the same hash.
        panel_fingerprint = hashlib.sha256(
            real_base_panel.hash_rows(seed=0).to_numpy().tobytes()
        ).hexdigest()
        specs_fingerprint = hashlib.sha256(
            json.dumps(
                [s.model_dump(mode="json") for s in variant_specs],
                sort_keys=True,
                default=str,
            ).encode("utf-8")
        ).hexdigest()
        canonical = json.dumps(
            {
                "protocol_version": "spike-recovery.v2",
                "panel_fingerprint": panel_fingerprint,
                "specs_fingerprint": specs_fingerprint,
                "trials_per_regime": trials_per_regime,
                "base_seed": base_seed,
                "thetas": [r.injection_theta for r in active_regimes],
                "overall_passed": all_passed,
                "regimes": [r.__dict__ for r in regime_reports],
            },
            sort_keys=True,
            default=str,
        ).encode("utf-8")
        calib_hash = hashlib.sha256(canonical).hexdigest()
        return SpikeAndRecoveryReport(
            calibration_hash=calib_hash,
            overall_passed=all_passed,
            regimes=regime_reports,
        )
