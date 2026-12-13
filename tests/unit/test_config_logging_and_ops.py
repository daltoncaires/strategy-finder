"""Tests for the validated campaign config, logging setup and operational CLI commands."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from strategy_finder.domain.state_machine import CampaignState
from strategy_finder.orchestration import cli
from strategy_finder.orchestration.config import (
    CampaignConfig,
    IntelligenceConfig,
    load_campaign_config,
)
from strategy_finder.orchestration.logging import configure_logging


@pytest.fixture(autouse=True)
def _db_env_fixture(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STRATEGY_FINDER_DB_URL", "postgresql+asyncpg://x/y")


runner = CliRunner()
REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_CONFIG = REPO_ROOT / "examples" / "campaign.example.yaml"


def test_example_campaign_config_loads() -> None:
    cfg = load_campaign_config(EXAMPLE_CONFIG)

    assert isinstance(cfg, CampaignConfig)
    assert cfg.planned_bars > 0
    assert cfg.variant_indices == [0, 1, 2, 3]
    assert cfg.intelligence is not None
    assert cfg.intelligence.planned_variant_count_m == 4
    assert cfg.duckdb_threads >= 1
    # Stage 03 multiplies this fraction by 10_000; a per-bar move of 42% would
    # make the cost-friction gate meaningless.
    assert 0.0 < cfg.feasibility.bar_volatility_pct < 0.05


def test_example_production_manifest_is_referenced_by_the_config() -> None:
    cfg = load_campaign_config(EXAMPLE_CONFIG)
    manifest = Path(cfg.production_manifest)

    assert manifest.exists()
    assert "{{campaign_id}}" in manifest.read_text(encoding="utf-8")


def test_campaign_config_rejects_unknown_keys() -> None:
    payload = load_campaign_config(EXAMPLE_CONFIG).model_dump()
    payload["surprise_key"] = 1

    with pytest.raises(ValidationError, match="surprise_key"):
        CampaignConfig.model_validate(payload)


def test_campaign_config_rejects_empty_variant_indices() -> None:
    payload = load_campaign_config(EXAMPLE_CONFIG).model_dump()
    payload["variant_indices"] = []

    with pytest.raises(ValidationError, match="at least one index"):
        CampaignConfig.model_validate(payload)


def test_campaign_config_rejects_duplicate_variants() -> None:
    payload = load_campaign_config(EXAMPLE_CONFIG).model_dump()
    payload["variant_indices"] = [0, 0]

    with pytest.raises(ValidationError, match="unique"):
        CampaignConfig.model_validate(payload)


def test_campaign_config_rejects_two_literature_sources() -> None:
    payload = load_campaign_config(EXAMPLE_CONFIG).model_dump()
    payload["literature_catalog"] = "catalog.json"
    payload["literature_url"] = "https://example.test/catalog.json"

    with pytest.raises(ValidationError, match="either literature_catalog or literature_url"):
        CampaignConfig.model_validate(payload)


def test_campaign_config_rejects_non_positive_planned_bars() -> None:
    payload = load_campaign_config(EXAMPLE_CONFIG).model_dump()
    payload["planned_bars"] = 0

    with pytest.raises(ValidationError):
        CampaignConfig.model_validate(payload)


def test_intelligence_config_builds_brief() -> None:
    brief = IntelligenceConfig(
        mechanism_family="BASIS_CONVERGENCE",
        market_friction="Perp basis mean-reverts to the index at funding.",
        literature_ref="docs/00",
        target_cadence="15m",
        expected_holding_bars=(6, 12),
        required_features=["mark_price", "index_price"],
        planned_variant_count_m=2,
    ).to_brief()

    assert brief.mechanism_family == "BASIS_CONVERGENCE"
    assert brief.required_features == ("mark_price", "index_price")
    assert brief.planned_variant_count_m == 2


def test_intelligence_config_carries_universe_profile() -> None:
    brief = IntelligenceConfig(
        mechanism_family="FUNDING_IMBALANCE",
        market_friction="Perpetual funding payments reprice crowded leverage every 8h.",
        literature_ref="docs/00",
        universe_profile="SWING_SYSTEMATIC",
    ).to_brief()
    assert brief.universe_profile == "SWING_SYSTEMATIC"

    config = load_campaign_config(EXAMPLE_CONFIG)
    assert config.intelligence is not None
    assert config.intelligence.universe_profile == "SWING_SYSTEMATIC"

    with pytest.raises(ValueError, match="universe_profile"):
        IntelligenceConfig(
            mechanism_family="FUNDING_IMBALANCE",
            market_friction="Perpetual funding payments reprice crowded leverage every 8h.",
            literature_ref="docs/00",
            universe_profile="NOT_A_PROFILE",
        ).to_brief()


def test_campaign_config_alert_thresholds_map_to_metrics() -> None:
    config = load_campaign_config(EXAMPLE_CONFIG)
    thresholds = config.alert_thresholds()
    assert thresholds.stage_max_seconds == config.alert_stage_max_seconds
    assert thresholds.max_failure_rate == config.alert_max_failure_rate
    assert thresholds.max_budget_exhaustions == config.alert_max_budget_exhaustions


def test_configure_logging_renders_json(capsys: pytest.CaptureFixture[str]) -> None:
    import structlog

    configure_logging("INFO", json_output=True)
    structlog.get_logger("test").info("panel_loaded", rows=10)
    captured = capsys.readouterr()

    payload = json.loads(captured.out.strip().splitlines()[-1])
    assert payload["event"] == "panel_loaded"
    assert payload["rows"] == 10


def test_configure_logging_renders_console(capsys: pytest.CaptureFixture[str]) -> None:
    import structlog

    configure_logging("INFO", json_output=False)
    structlog.get_logger("test").info("stage_done", stage="s07")
    captured = capsys.readouterr()

    assert "stage_done" in captured.out
    assert "s07" in captured.out


def test_configure_logging_accepts_unknown_level() -> None:
    configure_logging("NOT_A_LEVEL", json_output=False)


def test_parse_symbols_merges_csv_and_file(tmp_path: Path) -> None:
    symbols_file = tmp_path / "symbols.txt"
    symbols_file.write_text("ETHUSDT  # second\n\nBTCUSDT\n", encoding="utf-8")

    parsed = cli._parse_symbols("SOLUSDT, BTCUSDT", symbols_file)

    assert parsed == ["BTCUSDT", "ETHUSDT", "SOLUSDT"]


def test_parse_symbols_requires_input() -> None:
    import typer

    with pytest.raises(typer.BadParameter):
        cli._parse_symbols(None, None)


def test_month_range_is_inclusive_across_years() -> None:
    assert cli._month_range("2025-11", "2026-02") == [
        (2025, 11),
        (2025, 12),
        (2026, 1),
        (2026, 2),
    ]


def test_month_range_rejects_invalid_month() -> None:
    import typer

    with pytest.raises(typer.BadParameter):
        cli._month_range("2026-13", "2026-14")


def test_partition_exists_detects_part_file(tmp_path: Path) -> None:
    part = (
        tmp_path
        / "curated_pit"
        / "exchange=binance_usdm"
        / "dataset=klines_1m"
        / "symbol=BTCUSDT"
        / "year=2026"
        / "month=01"
        / "part-000.parquet"
    )
    assert cli._partition_exists(tmp_path, "klines_1m", "BTCUSDT", 2026, 1) is False
    part.parent.mkdir(parents=True)
    part.write_bytes(b"")
    assert cli._partition_exists(tmp_path, "klines_1m", "BTCUSDT", 2026, 1) is True


class _BackfillETL:
    calls: list[tuple[str, int, int]] = []

    def __init__(
        self, lakehouse: Path, l2_depth_source: object = None, liquidation_source: object = None
    ) -> None:
        self.lakehouse = lakehouse

    async def ingest_month(self, symbol: str, year: int, month: int) -> list[object]:
        type(self).calls.append((symbol, year, month))
        return [SimpleNamespace(dataset="klines_1m", row_count=1, sha256="a" * 64)]


def test_backfill_skips_existing_partitions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import strategy_finder.etl.binance_usdm_etl as etl_mod

    _BackfillETL.calls = []
    monkeypatch.setattr(etl_mod, "BinanceUsdmVisionETL", _BackfillETL)

    existing = (
        tmp_path
        / "curated_pit"
        / "exchange=binance_usdm"
        / "dataset=klines_1m"
        / "symbol=BTCUSDT"
        / "year=2026"
        / "month=01"
        / "part-000.parquet"
    )
    import polars as pl

    existing.parent.mkdir(parents=True)
    pl.DataFrame({"timestamp_us": [1, 2, 3]}).write_parquet(existing)

    result = runner.invoke(
        cli.app,
        [
            "etl-binance-backfill",
            "--start",
            "2026-01",
            "--end",
            "2026-02",
            "--symbols",
            "BTCUSDT,ETHUSDT",
            "--lakehouse",
            str(tmp_path),
            "--min-coverage",
            "0",
        ],
    )
    assert result.exit_code == 0
    summary = json.loads(result.stdout)
    assert summary["symbols"] == 2
    assert summary["months"] == 2
    assert "BTCUSDT:2026-01" in summary["skipped"]
    assert ("ETHUSDT", 2026, 1) in _BackfillETL.calls
    assert ("BTCUSDT", 2026, 2) in _BackfillETL.calls
    # The fake ETL writes no partitions, so every pair except the pre-seeded one
    # is reported as incomplete.
    assert "BTCUSDT:2026-01" not in summary["missing"]
    assert set(summary["missing"]) == {
        "BTCUSDT:2026-02",
        "ETHUSDT:2026-01",
        "ETHUSDT:2026-02",
    }


def test_backfill_records_failures_after_retries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import httpx

    import strategy_finder.etl.binance_usdm_etl as etl_mod

    class _FailingETL:
        attempts = 0

        def __init__(self, lakehouse: Path, **kwargs: object) -> None:
            pass

        async def ingest_month(self, symbol: str, year: int, month: int) -> list[object]:
            type(self).attempts += 1
            raise httpx.ConnectError("boom")

    monkeypatch.setattr(etl_mod, "BinanceUsdmVisionETL", _FailingETL)

    result = runner.invoke(
        cli.app,
        [
            "etl-binance-backfill",
            "--start",
            "2026-01",
            "--end",
            "2026-01",
            "--symbols",
            "BTCUSDT",
            "--lakehouse",
            str(tmp_path),
            "--max-retries",
            "1",
            "--retry-backoff-sec",
            "0",
        ],
    )
    assert result.exit_code == 0
    summary = json.loads(result.stdout)
    assert _FailingETL.attempts == 2
    assert summary["failures"][0]["error"] == "boom"


def test_ingest_exchange_info_prints_summary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import strategy_finder.etl.binance_usdm_etl as etl_mod

    class _FakeETL:
        def __init__(self, lakehouse: Path) -> None:
            self.lakehouse = lakehouse

        async def ingest_exchange_info(self, as_of: object = None) -> dict[str, object]:
            return {"symbols": 3, "snapshot_date": str(as_of)}

    monkeypatch.setattr(etl_mod, "BinanceUsdmVisionETL", _FakeETL)

    result = runner.invoke(
        cli.app,
        ["ingest-exchange-info", "--lakehouse", str(tmp_path), "--as-of", "2026-01-01"],
    )
    assert result.exit_code == 0
    assert json.loads(result.stdout)["snapshot_date"] == "2026-01-01"


def test_depth_coverage_prints_share(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import strategy_finder.etl.book_depth as depth_mod

    monkeypatch.setattr(
        depth_mod,
        "depth_coverage",
        lambda root: {"rows": 10, "l2_rows": 4, "l1_rows": 6, "l2_share": 0.4},
    )

    result = runner.invoke(cli.app, ["depth-coverage", "--lakehouse", str(tmp_path)])
    assert result.exit_code == 0
    assert json.loads(result.stdout)["l2_share"] == 0.4


def test_etl_fx_prints_hashes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import strategy_finder.etl.fx_rates_etl as fx_mod

    class _FakeFx:
        def __init__(self, lakehouse: Path) -> None:
            self.lakehouse = lakehouse

        async def build_and_persist(self, start: object, end: object) -> dict[str, str]:
            return {"PTAX_USDBRL": "b" * 64, "SOFR": "c" * 64}

    monkeypatch.setattr(fx_mod, "BrazilianFxRatesETL", _FakeFx)

    result = runner.invoke(
        cli.app,
        ["etl-fx", "--start", "2026-01-01", "--end", "2026-01-31", "--lakehouse", str(tmp_path)],
    )
    assert result.exit_code == 0
    assert "PTAX_USDBRL" in result.stdout


class _QueueRepo:
    def __init__(self, campaign_ids: list[UUID]) -> None:
        self._ids = list(campaign_ids)
        self.iterations = 0

    async def list_runnable_campaigns(self, limit: int = 10) -> list[UUID]:
        self.iterations += 1
        batch, self._ids = self._ids[:limit], self._ids[limit:]
        return batch


class _QueueRunner:
    seen: list[UUID] = []

    def __init__(self, repo: object, registry: object, metrics: object = None) -> None:
        pass

    async def run_campaign_until_stop(self, campaign_id: UUID) -> object:
        type(self).seen.append(campaign_id)
        return SimpleNamespace(
            campaign_id=campaign_id,
            current_state=SimpleNamespace(value="08_STATISTICALLY_VALIDATED"),
            last_evidence_hash="f" * 64,
        )


class _DisposingEngine:
    async def dispose(self) -> None:
        return None


def test_run_queue_drains_runnable_campaigns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import strategy_finder.orchestration.pipeline as pipeline_mod
    import strategy_finder.orchestration.runner as runner_mod

    ids = [uuid4(), uuid4()]
    repo = _QueueRepo(ids)
    _QueueRunner.seen = []
    monkeypatch.setattr(cli, "load_campaign_config", lambda path: object())
    monkeypatch.setattr(cli, "_build_deps", lambda cfg, repo=None: object())
    monkeypatch.setattr(cli, "_make_repo", lambda url: (repo, _DisposingEngine()))
    monkeypatch.setattr(pipeline_mod, "build_stage_registry", lambda deps: {})
    monkeypatch.setattr(runner_mod, "ScientificPipelineRunner", _QueueRunner)

    result = runner.invoke(
        cli.app,
        [
            "run-queue",
            "--config",
            str(tmp_path / "c.yaml"),
            "--iterations",
            "2",
            "--sleep-seconds",
            "0",
        ],
    )
    assert result.exit_code == 0
    assert _QueueRunner.seen == ids
    assert len(json.loads(result.stdout)["campaigns"]) == 2


class _NeverEmptyRepo:
    def __init__(self, campaign_id: UUID) -> None:
        self._campaign_id = campaign_id
        self.polls = 0

    async def list_runnable_campaigns(self, limit: int = 10) -> list[UUID]:
        self.polls += 1
        return [self._campaign_id]


def test_run_queue_respects_iteration_cap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import strategy_finder.orchestration.pipeline as pipeline_mod
    import strategy_finder.orchestration.runner as runner_mod

    repo = _NeverEmptyRepo(uuid4())
    _QueueRunner.seen = []
    monkeypatch.setattr(cli, "load_campaign_config", lambda path: object())
    monkeypatch.setattr(cli, "_build_deps", lambda cfg, repo=None: object())
    monkeypatch.setattr(cli, "_make_repo", lambda url: (repo, _DisposingEngine()))
    monkeypatch.setattr(pipeline_mod, "build_stage_registry", lambda deps: {})
    monkeypatch.setattr(runner_mod, "ScientificPipelineRunner", _QueueRunner)

    result = runner.invoke(
        cli.app,
        [
            "run-queue",
            "--config",
            str(tmp_path / "c.yaml"),
            "--iterations",
            "2",
            "--sleep-seconds",
            "0",
        ],
    )

    assert result.exit_code == 0
    # Two executed batches, then the cap breaks the loop on the third poll
    # even though the queue never empties.
    assert repo.polls == 3
    assert len(json.loads(result.stdout)["campaigns"]) == 2


def test_create_campaign_prints_uuid(monkeypatch: pytest.MonkeyPatch) -> None:
    campaign_id = uuid4()

    class _CreateRepo:
        async def create_campaign(self, code: str, **kwargs: object) -> UUID:
            assert code == "FUNDING_IMBALANCE_5M"
            return campaign_id

    monkeypatch.setattr(cli, "_make_repo", lambda url: (_CreateRepo(), _DisposingEngine()))

    result = runner.invoke(
        cli.app,
        ["create-campaign", "--hypothesis-code", "FUNDING_IMBALANCE_5M"],
    )
    assert result.exit_code == 0
    assert json.loads(result.stdout)["campaign_id"] == str(campaign_id)


def test_discover_hypotheses_prints_evidence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import strategy_finder.orchestration.pipeline as pipeline_mod

    class _Stage:
        def execute(self, ctx: object) -> SimpleNamespace:
            return SimpleNamespace(evidence_payload={"hypotheses_persisted": 2})

    monkeypatch.setattr(cli, "load_campaign_config", lambda path: object())
    monkeypatch.setattr(cli, "_build_deps", lambda cfg, repo=None: object())
    monkeypatch.setattr(cli, "_make_repo", lambda url: (object(), _DisposingEngine()))
    monkeypatch.setattr(
        pipeline_mod,
        "build_stage_registry",
        lambda deps: {CampaignState.INTELLIGENCE_DRAFT: _Stage()},
    )

    result = runner.invoke(cli.app, ["discover-hypotheses", "--config", str(tmp_path / "c.yaml")])
    assert result.exit_code == 0
    assert json.loads(result.stdout)["hypotheses_persisted"] == 2


def test_discover_hypotheses_awaits_async_stage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import strategy_finder.orchestration.pipeline as pipeline_mod

    class _AsyncStage:
        async def execute(self, ctx: object) -> SimpleNamespace:
            return SimpleNamespace(evidence_payload={"hypotheses_persisted": 3})

    monkeypatch.setattr(cli, "load_campaign_config", lambda path: object())
    monkeypatch.setattr(cli, "_build_deps", lambda cfg, repo=None: object())
    monkeypatch.setattr(cli, "_make_repo", lambda url: (object(), _DisposingEngine()))
    monkeypatch.setattr(
        pipeline_mod,
        "build_stage_registry",
        lambda deps: {CampaignState.INTELLIGENCE_DRAFT: _AsyncStage()},
    )

    result = runner.invoke(cli.app, ["discover-hypotheses", "--config", str(tmp_path / "c.yaml")])
    assert result.exit_code == 0
    assert json.loads(result.stdout)["hypotheses_persisted"] == 3


def test_calibrate_forwards_usd_brl_and_skips_registration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import polars as pl

    import strategy_finder.calibration.spike_and_recovery as calib_mod
    import strategy_finder.stages.s06_declarative_compiler as s06_mod

    captured: dict[str, object] = {}

    class _FakeSuite:
        def __init__(self, **kwargs: object) -> None:
            captured["micro"] = kwargs["micro_cfg"]

        def run_full_calibration(
            self, panel: object, specs: object, trials_per_regime: int
        ) -> SimpleNamespace:
            captured["trials"] = trials_per_regime
            return SimpleNamespace(calibration_hash="a" * 64, overall_passed=True, regimes=[])

    monkeypatch.setattr(calib_mod, "SpikeAndRecoveryCalibrationSuite", _FakeSuite)
    monkeypatch.setattr(
        s06_mod.CompiledManifestSpec,
        "from_manifest",
        classmethod(lambda cls, value: SimpleNamespace(base_cadence="5m")),
    )

    panel = tmp_path / "panel.parquet"
    pl.DataFrame({"symbol": ["BTCUSDT"], "close": [100.0]}).write_parquet(panel)
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text("schema_version: strategy_manifest.v1\n", encoding="utf-8")

    result = runner.invoke(
        cli.app,
        [
            "calibrate",
            "--panel",
            str(panel),
            "--manifest",
            str(manifest),
            "--work-dir",
            str(tmp_path / "calib"),
            "--trials",
            "3",
            "--usd-brl",
            "5.42",
            "--no-register",
        ],
    )

    assert result.exit_code == 0
    assert json.loads(result.stdout)["calibration_hash"] == "a" * 64
    assert captured["trials"] == 3
    assert captured["micro"].usd_brl_initial_rate == pytest.approx(5.42)


def test_calibrate_register_persists_certification(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import polars as pl

    import strategy_finder.calibration.spike_and_recovery as calib_mod
    import strategy_finder.stages.s06_declarative_compiler as s06_mod

    registered: dict[str, object] = {}

    class _FakeSuite:
        def __init__(self, **kwargs: object) -> None:
            pass

        def run_full_calibration(
            self, panel: object, specs: object, trials_per_regime: int
        ) -> SimpleNamespace:
            return SimpleNamespace(
                calibration_hash="b" * 64,
                overall_passed=True,
                regimes=[SimpleNamespace(regime="trend", passed=True)],
            )

    class _FakeCalibRepo:
        async def register_calibration(
            self, calibration_hash: object, passed: object, evidence: object
        ) -> None:
            registered.update(hash=calibration_hash, passed=passed, evidence=evidence)

    monkeypatch.setattr(calib_mod, "SpikeAndRecoveryCalibrationSuite", _FakeSuite)
    monkeypatch.setattr(
        s06_mod.CompiledManifestSpec,
        "from_manifest",
        classmethod(lambda cls, value: SimpleNamespace(base_cadence="5m")),
    )
    monkeypatch.setattr(cli, "_make_repo", lambda url: (_FakeCalibRepo(), _DisposingEngine()))

    panel = tmp_path / "panel.parquet"
    pl.DataFrame({"symbol": ["BTCUSDT"], "close": [100.0]}).write_parquet(panel)
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text("schema_version: strategy_manifest.v1\n", encoding="utf-8")

    result = runner.invoke(
        cli.app,
        [
            "calibrate",
            "--panel",
            str(panel),
            "--manifest",
            str(manifest),
            "--work-dir",
            str(tmp_path / "calib"),
            "--trials",
            "3",
            "--register",
        ],
    )

    assert result.exit_code == 0
    assert registered["hash"] == "b" * 64
    assert registered["passed"] is True
    assert registered["evidence"] == {"regimes": [{"regime": "trend", "passed": True}]}
    assert json.loads(result.stdout)["calibration_hash"] == "b" * 64


def test_build_deps_uses_ptax_rate_for_simulation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import strategy_finder.etl.fx_rates_etl as fx_mod

    monkeypatch.setattr(
        fx_mod,
        "load_macro_snapshot",
        lambda root, start, end: {"usd_brl_entry_ask": 5.77, "sofr_return": 0.05},
    )
    cfg = load_campaign_config(EXAMPLE_CONFIG).model_copy(
        update={"lakehouse_root": str(tmp_path), "macro_lakehouse_root": str(tmp_path)}
    )

    deps = cli._build_deps(cfg)

    assert deps.engine.config.usd_brl_initial_rate == pytest.approx(5.77)
    assert deps.macro_overrides == {"usd_brl_entry_ask": 5.77, "sofr_return": 0.05}


def test_run_queue_until_empty_drains_worker_loop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import strategy_finder.orchestration.pipeline as pipeline_mod
    import strategy_finder.orchestration.runner as runner_mod

    ids = [uuid4(), uuid4(), uuid4()]
    repo = _QueueRepo(ids)
    _QueueRunner.seen = []
    monkeypatch.setattr(cli, "load_campaign_config", lambda path: object())
    monkeypatch.setattr(cli, "_build_deps", lambda cfg, repo=None: object())
    monkeypatch.setattr(cli, "_make_repo", lambda url: (repo, _DisposingEngine()))
    monkeypatch.setattr(pipeline_mod, "build_stage_registry", lambda deps: {})
    monkeypatch.setattr(runner_mod, "ScientificPipelineRunner", _QueueRunner)

    result = runner.invoke(
        cli.app,
        [
            "run-queue",
            "--config",
            str(tmp_path / "c.yaml"),
            "--limit",
            "2",
            "--until-empty",
            "--sleep-seconds",
            "0",
        ],
    )

    assert result.exit_code == 0
    assert _QueueRunner.seen == ids
    assert len(json.loads(result.stdout)["campaigns"]) == 3
    # Short final batch ends the drain without a trailing sleep+poll.
    assert repo.iterations == 2


def test_backfill_reports_incomplete_partitions(tmp_path: Path) -> None:
    import polars as pl

    path = cli._partition_path(tmp_path, "klines_1m", "BTCUSDT", 2026, 1)
    path.parent.mkdir(parents=True)
    pl.DataFrame({"timestamp_us": list(range(10))}).write_parquet(path)

    result = runner.invoke(
        cli.app,
        [
            "etl-binance-backfill",
            "--start",
            "2026-01",
            "--end",
            "2026-01",
            "--symbols",
            "BTCUSDT",
            "--lakehouse",
            str(tmp_path),
            "--min-coverage",
            "0.99",
        ],
    )

    assert result.exit_code == 0
    summary = json.loads(result.stdout)
    assert summary["skipped"] == ["BTCUSDT:2026-01"]
    assert summary["missing"] == []
    entry = summary["incomplete"][0]
    assert entry["pair"] == "BTCUSDT:2026-01"
    assert entry["rows"] == 10
    assert entry["expected_rows"] == 31 * 1440
