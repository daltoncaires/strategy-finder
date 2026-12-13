"""Smoke tests for the Typer CLI wiring, using CliRunner with stubbed dependencies."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from typer.testing import CliRunner

from strategy_finder.domain.state_machine import CampaignState
from strategy_finder.orchestration import cli


@pytest.fixture(autouse=True)
def _db_env_fixture(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STRATEGY_FINDER_DB_URL", "postgresql+asyncpg://x/y")


runner = CliRunner()

CAMPAIGN_ID = "11111111-1111-1111-1111-111111111111"


def test_help_lists_commands() -> None:
    result = runner.invoke(cli.app, ["--help"])
    assert result.exit_code == 0
    for command in ("init-db", "etl-binance", "etl-brl-macro", "calibrate"):
        assert command in result.stdout


def test_db_url_prefers_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STRATEGY_FINDER_DB_URL", "postgresql+asyncpg://x/y")
    assert cli._db_url() == "postgresql+asyncpg://x/y"


def test_db_url_fails_closed_without_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("STRATEGY_FINDER_DB_URL", raising=False)
    monkeypatch.delenv("STRATEGY_FINDER_ALLOW_DEFAULT_DB_URL", raising=False)
    with pytest.raises(RuntimeError, match="not set"):
        cli._db_url()
    monkeypatch.setenv("STRATEGY_FINDER_ALLOW_DEFAULT_DB_URL", "1")
    assert cli._db_url().startswith("postgresql+asyncpg://")


def test_init_db_invokes_alembic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STRATEGY_FINDER_ALLOW_DEFAULT_DB_URL", "1")
    calls: dict[str, str] = {}

    def fake_upgrade(cfg: object, revision: str) -> None:
        calls["revision"] = revision

    monkeypatch.setattr("alembic.command.upgrade", fake_upgrade)
    result = runner.invoke(cli.app, ["init-db"])
    assert result.exit_code == 0
    assert calls["revision"] == "head"
    assert "migrated to head" in result.stdout


class _FakeETL:
    last: dict[str, object] = {}

    def __init__(
        self,
        lakehouse: Path,
        l2_depth_source: object = None,
        liquidation_source: object = None,
        http_transport: object = None,
    ) -> None:
        _FakeETL.last["lakehouse"] = lakehouse
        _FakeETL.last["l2"] = l2_depth_source
        _FakeETL.last["liquidations"] = liquidation_source

    async def ingest_month(self, symbol: str, year: int, month: int) -> list[object]:
        _FakeETL.last["symbol"] = symbol
        return [
            SimpleNamespace(
                dataset="klines_1m",
                symbol=symbol,
                year=year,
                month=month,
                row_count=7,
                sha256="a" * 64,
            )
        ]


class _FakeL2Source:
    def __init__(self, root: Path) -> None:
        self.root = root


def test_etl_binance_prints_partition_summary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import strategy_finder.etl.binance_usdm_etl as etl_mod
    import strategy_finder.etl.book_depth as depth_mod

    monkeypatch.setattr(etl_mod, "BinanceUsdmVisionETL", _FakeETL)
    monkeypatch.setattr(depth_mod, "ParquetL2DepthSource", _FakeL2Source)

    result = runner.invoke(
        cli.app,
        [
            "etl-binance",
            "--symbol",
            "BTCUSDT",
            "--year",
            "2026",
            "--month",
            "1",
            "--lakehouse",
            str(tmp_path),
        ],
    )
    assert result.exit_code == 0
    assert "klines_1m BTCUSDT 2026-01" in result.stdout
    assert _FakeETL.last["l2"] is None


def test_etl_binance_forwards_l2_depth_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import strategy_finder.etl.binance_usdm_etl as etl_mod
    import strategy_finder.etl.book_depth as depth_mod

    monkeypatch.setattr(etl_mod, "BinanceUsdmVisionETL", _FakeETL)
    monkeypatch.setattr(depth_mod, "ParquetL2DepthSource", _FakeL2Source)
    l2_root = tmp_path / "l2"

    result = runner.invoke(
        cli.app,
        [
            "etl-binance",
            "--symbol",
            "BTCUSDT",
            "--year",
            "2026",
            "--month",
            "1",
            "--lakehouse",
            str(tmp_path),
            "--l2-depth-root",
            str(l2_root),
        ],
    )
    assert result.exit_code == 0
    source = _FakeETL.last["l2"]
    assert isinstance(source, _FakeL2Source)
    assert source.root == l2_root


def test_etl_brl_macro_prints_hashes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import strategy_finder.etl.brl_macro_etl as etl_mod

    class _FakeMacroETL:
        def __init__(self, lakehouse: Path) -> None:
            self.lakehouse = lakehouse

        async def build_and_persist_benchmarks(self, start: object, end: object) -> dict[str, str]:
            return {"2026": "b" * 64}

    monkeypatch.setattr(etl_mod, "BrazilianMacroBenchmarkETL", _FakeMacroETL)

    result = runner.invoke(
        cli.app,
        [
            "etl-brl-macro",
            "--start",
            "2026-01-01",
            "--end",
            "2026-12-31",
            "--lakehouse",
            str(tmp_path),
        ],
    )
    assert result.exit_code == 0
    assert '"2026"' in result.stdout


class _FakeEngine:
    async def dispose(self) -> None:
        return None


class _FakeRunner:
    def __init__(self, repo: object, registry: object, metrics: object = None) -> None:
        self.repo = repo
        self.registry = registry
        self.metrics = metrics

    async def run_campaign_until_stop(self, campaign_id: UUID) -> object:
        return SimpleNamespace(
            campaign_id=campaign_id,
            current_state=SimpleNamespace(value="10_ADMITTED_SHADOW"),
            last_evidence_hash="deadbeef",
            consumed_compute_sec=1.5,
        )


def test_run_campaign_emits_context_json(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import strategy_finder.orchestration.pipeline as pipeline_mod
    import strategy_finder.orchestration.runner as runner_mod

    monkeypatch.setattr(cli, "_build_deps", lambda config, repo=None: object())
    monkeypatch.setattr(cli, "load_campaign_config", lambda path: object())
    monkeypatch.setattr(cli, "_make_repo", lambda url: (object(), _FakeEngine()))
    monkeypatch.setattr(pipeline_mod, "build_stage_registry", lambda deps: {"x": deps})
    monkeypatch.setattr(runner_mod, "ScientificPipelineRunner", _FakeRunner)

    config = tmp_path / "config.yaml"
    config.write_text("lakehouse_root: lakehouse\n", encoding="utf-8")

    result = runner.invoke(
        cli.app,
        ["run-campaign", "--campaign-id", CAMPAIGN_ID, "--config", str(config)],
    )
    assert result.exit_code == 0
    assert "10_ADMITTED_SHADOW" in result.stdout
    assert "deadbeef" in result.stdout


class _FakeSigner:
    PRODUCTION_NAMESPACE = "strategy-finder.prod-ratification.v1"
    COMPILER_NAMESPACE = "strategy-finder.manifest.v1"

    def __init__(self, allowed_signers_file: Path) -> None:
        self.allowed_signers_file = allowed_signers_file

    def compute_canonical_sha256(self, payload: bytes) -> str:
        return "c" * 64

    def verify_manifest_signature(self, manifest_yaml: str, env: object) -> bool:
        return True


class _FakeRepo:
    def __init__(self) -> None:
        self.registered: dict[str, object] = {}

    async def load_campaign(self, campaign_id: UUID) -> object:
        return SimpleNamespace(
            campaign_id=campaign_id,
            current_state=CampaignState.ADMITTED_SHADOW,
        )

    async def register_admitted_strategy(self, **kwargs: object) -> None:
        self.registered = kwargs

    async def fetch_admitted_strategy(self, artifact_id: str) -> dict[str, object]:
        return {
            "artifact_id": artifact_id,
            "campaign_id": UUID(CAMPAIGN_ID),
            "manifest_yaml": "metadata:\n  artifact_id: art_123\n  allocated_capital_brl: 250000\n",
            "manifest_sha256": "c" * 64,
            "compiler_signature_blob": "compiler-blob",
            "compiler_signer_identity": "strategy-finder-compiler@local",
            "ssh_signature_blob": "compiler-blob",
        }

    async def ratify_admitted_strategy(self, **kwargs: object) -> None:
        self.registered = kwargs

    async def commit_stage(
        self, campaign_id: UUID, state: object, outcome: object, actor: str
    ) -> object:
        return SimpleNamespace(
            campaign_id=campaign_id,
            current_state=outcome.next_state,
        )


def test_ratify_prod_promotes_shadow_campaign(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import strategy_finder.adapters.ssh_signer as signer_mod

    repo = _FakeRepo()
    monkeypatch.setattr(signer_mod, "SshManifestSigner", _FakeSigner)
    monkeypatch.setenv("STRATEGY_FINDER_DB_URL", "postgresql+asyncpg://x/y")
    monkeypatch.setattr(cli, "_make_repo", lambda url: (repo, _FakeEngine()))

    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(
        "metadata:\n  artifact_id: art_123\n  allocated_capital_brl: 250000\n",
        encoding="utf-8",
    )
    signature = tmp_path / "signature.txt"
    signature.write_text("ssh-signature-blob\n", encoding="utf-8")

    result = runner.invoke(
        cli.app,
        [
            "ratify-prod",
            "--campaign-id",
            CAMPAIGN_ID,
            "--manifest",
            str(manifest),
            "--signature",
            str(signature),
            "--identity",
            "human@example.com",
            "--capital-brl",
            "250000",
            "--allowed-signers",
            str(tmp_path / "allowed_signers"),
        ],
    )
    assert result.exit_code == 0
    assert "10_ADMITTED_PRODUCTION" in result.stdout
    assert repo.registered["human_signer_identity"] == "human@example.com"
    assert repo.registered["allocated_capital_brl"] == 250000.0


def test_ratify_prod_rejects_bad_signature(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import strategy_finder.adapters.ssh_signer as signer_mod

    class _RejectingSigner(_FakeSigner):
        def verify_manifest_signature(self, manifest_yaml: str, env: object) -> bool:
            return False

    monkeypatch.setattr(signer_mod, "SshManifestSigner", _RejectingSigner)
    monkeypatch.setattr(cli, "_make_repo", lambda url: (object(), _FakeEngine()))

    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(
        "metadata:\n  artifact_id: art_123\n  allocated_capital_brl: 250000\n",
        encoding="utf-8",
    )
    signature = tmp_path / "signature.txt"
    signature.write_text("bad\n", encoding="utf-8")

    result = runner.invoke(
        cli.app,
        [
            "ratify-prod",
            "--campaign-id",
            CAMPAIGN_ID,
            "--manifest",
            str(manifest),
            "--signature",
            str(signature),
            "--identity",
            "human@example.com",
            "--capital-brl",
            "250000",
            "--allowed-signers",
            str(tmp_path / "allowed_signers"),
        ],
    )
    assert result.exit_code != 0


def _deps_config(tmp_path: Path) -> dict[str, object]:
    # _build_deps reads the manifest cadence to annualise the Stage 08 Sharpe.
    (tmp_path / "manifest.yaml").write_text(
        "schema_version: strategy_manifest.v1\nuniverse_and_clock:\n  base_cadence: 5m\n",
        encoding="utf-8",
    )
    return {
        "lakehouse_root": str(tmp_path / "lakehouse"),
        "manifest_path": str(tmp_path / "manifest.yaml"),
        "cache_dir": str(tmp_path / "cache"),
        "manifest_start_utc": "2026-01-01T00:00:00Z",
        "manifest_end_utc": "2026-06-30T00:00:00Z",
        "feasibility": {
            "initial_capital_brl": 250_000.0,
            "usd_brl_rate": 5.5,
            "annual_hurdle_brl": 30_000.0,
            "expected_annual_gross_return_brl": 90_000.0,
            "max_gross_leverage": 3.0,
            "target_concurrent_positions": 4,
            "maker_ratio": 0.5,
            "median_spread_bps": 1.0,
            "bar_volatility_pct": 0.002,
            "avg_holding_bars": 30.0,
            "min_notional_usdt": 100.0,
            "adv_30d_usdt": 50_000_000.0,
        },
        "planned_bars": 5000,
        "dataset_merkle_root": "d" * 64,
        "dataset_paths": [str(tmp_path / "part-000.parquet")],
        "calibration_hash": "e" * 64,
        "calibration_passed": True,
        "returns_dir": str(tmp_path / "returns"),
        "usd_brl_rate": 5.5,
        "variant_indices": [0, 1],
        "brackets": {
            "BTCUSDT": [
                {
                    "notional_cap_usdt": None,
                    "mmr": 0.005,
                    "ma": 0.0,
                    "max_leverage": 100.0,
                }
            ]
        },
        "signer_private_key": str(tmp_path / "id_ed25519"),
        "allowed_signers": str(tmp_path / "allowed_signers"),
        "returns_parquet": str(tmp_path / "returns.parquet"),
        "econ": {
            "initial_capital_brl": 250_000.0,
            "strategy_return_usdt": 0.12,
            "usd_brl_entry_ask": 5.5,
            "usd_brl_exit_bid": 5.6,
            "tesouro_selic_net_brl_return": 0.11,
            "selic_effective_return": 0.105,
            "sofr_return": 0.045,
            "horizon_years": 1.0,
            "max_drawdown_oos": 0.08,
        },
        "production_manifest": str(tmp_path / "prod.yaml"),
        "stage08_best_variant_idx": 1,
        "stage08_historical_trials": 10,
    }


def test_build_deps_wires_catalog_and_dataset(tmp_path: Path) -> None:
    from strategy_finder.stages.s01_economic_intelligence import JsonLiteratureCatalog

    config = _deps_config(tmp_path)
    config["literature_catalog"] = str(tmp_path / "literature.json")

    deps = cli._build_deps(config)

    assert isinstance(deps.literature_source, JsonLiteratureCatalog)
    assert deps.planned_bars == 5000
    assert deps.dataset_merkle_root == "d" * 64
    assert deps.dataset_paths == [tmp_path / "part-000.parquet"]
    assert deps.min_required_bars is None
    assert deps.stage08_best_variant_idx == 1
    assert deps.stage08_historical_trials == 10
    assert deps.engine._variants == [0, 1]
    assert deps.engine._brackets["BTCUSDT"][0].maint_margin_rate == 0.005


def test_build_deps_prefers_http_literature_source(tmp_path: Path) -> None:
    from strategy_finder.stages.s01_economic_intelligence import HttpJsonLiteratureCatalog

    config = _deps_config(tmp_path)
    config["literature_url"] = "https://example.test/literature.json"

    deps = cli._build_deps(config)

    assert isinstance(deps.literature_source, HttpJsonLiteratureCatalog)


def test_build_deps_returns_provider_requires_variant_files(tmp_path: Path) -> None:
    config = _deps_config(tmp_path)
    config.pop("returns_parquet")

    deps = cli._build_deps(config)
    ctx = SimpleNamespace(campaign_id=uuid4())

    with pytest.raises(RuntimeError, match="Stage 07 returns not found"):
        deps.stage08_returns_provider(ctx)


def test_build_deps_returns_provider_reads_net_return(tmp_path: Path) -> None:
    import polars as pl

    config = _deps_config(tmp_path)
    pl.DataFrame({"net_return": [0.01, -0.02, 0.03]}).write_parquet(config["returns_parquet"])

    deps = cli._build_deps(config)
    bundle = deps.stage08_returns_provider(None)

    assert bundle.matrix.shape == (3, 1)
    assert bundle.best_variant_idx == 0
    assert bundle.matrix[0, 0] == pytest.approx(0.01)


def test_returns_provider_builds_matrix_and_skips_liquidated(tmp_path: Path) -> None:
    import polars as pl

    config = _deps_config(tmp_path)
    config.pop("returns_parquet")
    campaign_id = uuid4()
    returns_dir = Path(config["returns_dir"])
    returns_dir.mkdir(parents=True)
    pl.DataFrame(
        {
            "net_return": [0.0, 0.05, 0.05, 0.05],
            "liquidated": [False, False, False, False],
        }
    ).write_parquet(returns_dir / f"{campaign_id}_v000_returns.parquet")
    pl.DataFrame(
        {
            "net_return": [0.0, -0.09, -0.09, -0.09],
            "liquidated": [True, True, True, True],
        }
    ).write_parquet(returns_dir / f"{campaign_id}_v001_returns.parquet")

    deps = cli._build_deps(config)
    bundle = deps.stage08_returns_provider(SimpleNamespace(campaign_id=campaign_id))

    assert bundle.matrix.shape == (4, 2)
    assert bundle.best_variant_idx == 0


def test_make_repo_builds_repository_and_engine() -> None:
    import asyncio

    repo, engine = cli._make_repo("postgresql+asyncpg://user:pass@localhost:1/db")
    assert repo is not None
    asyncio.run(engine.dispose())


def test_ratify_prod_rejects_non_shadow_campaign(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import strategy_finder.adapters.ssh_signer as signer_mod

    class _WrongStateRepo(_FakeRepo):
        async def load_campaign(self, campaign_id: UUID) -> object:
            return SimpleNamespace(
                campaign_id=campaign_id,
                current_state=CampaignState.ADMITTED_PRODUCTION,
            )

    monkeypatch.setattr(signer_mod, "SshManifestSigner", _FakeSigner)
    monkeypatch.setattr(cli, "_make_repo", lambda url: (_WrongStateRepo(), _FakeEngine()))

    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(
        "metadata:\n  artifact_id: art_123\n  allocated_capital_brl: 250000\n",
        encoding="utf-8",
    )
    signature = tmp_path / "signature.txt"
    signature.write_text("blob\n", encoding="utf-8")

    result = runner.invoke(
        cli.app,
        [
            "ratify-prod",
            "--campaign-id",
            CAMPAIGN_ID,
            "--manifest",
            str(manifest),
            "--signature",
            str(signature),
            "--identity",
            "human@example.com",
            "--capital-brl",
            "250000",
            "--allowed-signers",
            str(tmp_path / "allowed_signers"),
        ],
    )
    assert result.exit_code != 0
    assert "10_ADMITTED_SHADOW" in result.output


def test_returns_provider_prefers_stage07_winner_sidecar(tmp_path: Path) -> None:
    import polars as pl

    config = _deps_config(tmp_path)
    config.pop("returns_parquet")
    campaign_id = uuid4()
    returns_dir = Path(config["returns_dir"])
    returns_dir.mkdir(parents=True)
    pl.DataFrame(
        {"net_return": [0.0, 0.05, 0.05], "liquidated": [False, False, False]}
    ).write_parquet(returns_dir / f"{campaign_id}_v000_returns.parquet")
    pl.DataFrame(
        {"net_return": [0.0, 0.001, 0.001], "liquidated": [False, False, False]}
    ).write_parquet(returns_dir / f"{campaign_id}_v001_returns.parquet")
    (returns_dir / f"{campaign_id}_winner.json").write_text(
        '{"best_variant_index": 1, "best_variant_position": 1}', encoding="utf-8"
    )

    deps = cli._build_deps(config)
    bundle = deps.stage08_returns_provider(SimpleNamespace(campaign_id=campaign_id))

    assert bundle.matrix.shape == (3, 2)
    assert bundle.best_variant_idx == 1


def _doctor_lakehouse(root: Path, datasets: tuple[str, ...]) -> None:
    for dataset in datasets:
        part = (
            root
            / "curated_pit"
            / "exchange=binance_usdm"
            / f"dataset={dataset}"
            / "year=2026"
            / "part.parquet"
        )
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(b"")


def test_doctor_without_config_or_db_reports_failures(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("STRATEGY_FINDER_DB_URL", raising=False)
    monkeypatch.delenv("STRATEGY_FINDER_ALLOW_DEFAULT_DB_URL", raising=False)

    result = runner.invoke(cli.app, ["doctor", "--lakehouse", str(tmp_path / "lake")])

    assert result.exit_code == 1
    report = json.loads(result.stdout)
    assert report["ok"] is False
    assert report["checks"]["config"] == {"ok": True, "detail": "not provided"}
    assert report["checks"]["database_url"]["ok"] is False
    assert report["checks"]["database"]["detail"] == "not attempted (no URL)"
    assert report["checks"]["lakehouse"]["ok"] is False


def test_doctor_unreadable_config_and_partition_counts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("STRATEGY_FINDER_DB_URL", raising=False)
    monkeypatch.delenv("STRATEGY_FINDER_ALLOW_DEFAULT_DB_URL", raising=False)
    lakehouse = tmp_path / "lake"
    _doctor_lakehouse(lakehouse, ("klines_1m", "mark_index_1m", "funding"))

    result = runner.invoke(
        cli.app,
        [
            "doctor",
            "--config",
            str(tmp_path / "missing.yaml"),
            "--lakehouse",
            str(lakehouse),
        ],
    )

    assert result.exit_code == 1
    checks = json.loads(result.stdout)["checks"]
    assert checks["config"]["ok"] is False
    assert checks["config"]["detail"].startswith("FileNotFoundError")
    assert checks["lakehouse"]["ok"] is True
    assert checks["lakehouse"]["partitions"]["klines_1m"] == 1


def test_doctor_unreachable_db_and_missing_signer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(
        "STRATEGY_FINDER_DB_URL", "postgresql+asyncpg://postgres:postgres@localhost:1/db"
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    example = Path(__file__).resolve().parents[2] / "examples" / "campaign.example.yaml"

    result = runner.invoke(
        cli.app,
        [
            "doctor",
            "--config",
            str(example),
            "--lakehouse",
            str(tmp_path / "lake"),
        ],
    )

    assert result.exit_code == 1
    checks = json.loads(result.stdout)["checks"]
    assert checks["config"]["ok"] is True
    assert checks["database"]["ok"] is False
    assert "detail" in checks["database"]
    assert checks["signer"] == {
        "ok": False,
        "private_key_exists": False,
        "allowed_signers_exists": False,
    }


def _invoke_ratify(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    repo: object,
    manifest_text: str,
    *,
    signer_cls: type = _FakeSigner,
    capital: str = "250000",
) -> object:
    import strategy_finder.adapters.ssh_signer as signer_mod

    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(manifest_text, encoding="utf-8")
    signature = tmp_path / "signature.txt"
    signature.write_text("blob\n", encoding="utf-8")
    monkeypatch.setattr(signer_mod, "SshManifestSigner", signer_cls)
    monkeypatch.setattr(cli, "_make_repo", lambda url: (repo, _FakeEngine()))

    return runner.invoke(
        cli.app,
        [
            "ratify-prod",
            "--campaign-id",
            CAMPAIGN_ID,
            "--manifest",
            str(manifest),
            "--signature",
            str(signature),
            "--identity",
            "human@example.com",
            "--capital-brl",
            capital,
            "--allowed-signers",
            str(tmp_path / "allowed_signers"),
        ],
    )


_GOOD_MANIFEST = "metadata:\n  artifact_id: art_123\n  allocated_capital_brl: 250000\n"


def _admitted_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "artifact_id": "art_123",
        "campaign_id": UUID(CAMPAIGN_ID),
        "manifest_yaml": _GOOD_MANIFEST,
        "manifest_sha256": "c" * 64,
        "compiler_signature_blob": "compiler-blob",
        "compiler_signer_identity": "strategy-finder-compiler@local",
        "ssh_signature_blob": "compiler-blob",
    }
    row.update(overrides)
    return row


def _row_repo(row: dict[str, object] | None) -> _FakeRepo:
    repo = _FakeRepo()

    async def _fetch(artifact_id: str) -> dict[str, object] | None:
        return row

    repo.fetch_admitted_strategy = _fetch  # type: ignore[method-assign]
    return repo


def test_ratify_prod_requires_artifact_id(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    result = _invoke_ratify(
        monkeypatch, tmp_path, _FakeRepo(), "metadata:\n  allocated_capital_brl: 250000\n"
    )
    assert result.exit_code != 0
    assert "artifact_id is required" in result.output


def test_ratify_prod_requires_bound_capital_ceiling(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    result = _invoke_ratify(monkeypatch, tmp_path, _FakeRepo(), _GOOD_MANIFEST, capital="100000")
    assert result.exit_code != 0
    assert "allocated_capital_brl must be present" in result.output


def test_ratify_prod_requires_admitted_row(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    result = _invoke_ratify(monkeypatch, tmp_path, _row_repo(None), _GOOD_MANIFEST)
    assert result.exit_code != 0
    assert "No admitted strategy found" in result.output


def test_ratify_prod_rejects_artifact_of_other_campaign(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    result = _invoke_ratify(
        monkeypatch, tmp_path, _row_repo(_admitted_row(campaign_id=uuid4())), _GOOD_MANIFEST
    )
    assert result.exit_code != 0
    assert "different campaign" in result.output


def test_ratify_prod_rejects_digest_mismatch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    result = _invoke_ratify(
        monkeypatch, tmp_path, _row_repo(_admitted_row(manifest_sha256="d" * 64)), _GOOD_MANIFEST
    )
    assert result.exit_code != 0
    assert "digest does not match" in result.output


def test_ratify_prod_requires_compiler_signature(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    row = _admitted_row(compiler_signature_blob=None, ssh_signature_blob=None)
    result = _invoke_ratify(monkeypatch, tmp_path, _row_repo(row), _GOOD_MANIFEST)
    assert result.exit_code != 0
    assert "no compiler signature" in result.output


def test_ratify_prod_rejects_unverifiable_compiler_signature(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class _HumanOnlySigner(_FakeSigner):
        def verify_manifest_signature(self, manifest_yaml: str, env: object) -> bool:
            return getattr(env, "namespace", None) == self.PRODUCTION_NAMESPACE

    result = _invoke_ratify(
        monkeypatch,
        tmp_path,
        _row_repo(_admitted_row()),
        _GOOD_MANIFEST,
        signer_cls=_HumanOnlySigner,
    )
    assert result.exit_code != 0
    assert "Stored compiler signature" in result.output


def test_returns_provider_without_liquidated_column(tmp_path: Path) -> None:
    import polars as pl

    config = _deps_config(tmp_path)
    config.pop("returns_parquet")
    campaign_id = uuid4()
    returns_dir = Path(config["returns_dir"])
    returns_dir.mkdir(parents=True)
    pl.DataFrame({"net_return": [0.0, 0.05, 0.05]}).write_parquet(
        returns_dir / f"{campaign_id}_v000_returns.parquet"
    )
    pl.DataFrame({"net_return": [0.0, -0.01, -0.01]}).write_parquet(
        returns_dir / f"{campaign_id}_v001_returns.parquet"
    )

    deps = cli._build_deps(config)
    bundle = deps.stage08_returns_provider(SimpleNamespace(campaign_id=campaign_id))

    assert bundle.matrix.shape == (3, 2)
    assert bundle.best_variant_idx == 0


def test_returns_provider_rejects_mismatched_variant_lengths(tmp_path: Path) -> None:
    import polars as pl

    config = _deps_config(tmp_path)
    config.pop("returns_parquet")
    campaign_id = uuid4()
    returns_dir = Path(config["returns_dir"])
    returns_dir.mkdir(parents=True)
    pl.DataFrame({"net_return": [0.0, 0.05, 0.05], "liquidated": [False] * 3}).write_parquet(
        returns_dir / f"{campaign_id}_v000_returns.parquet"
    )
    pl.DataFrame({"net_return": [0.0, 0.05], "liquidated": [False] * 2}).write_parquet(
        returns_dir / f"{campaign_id}_v001_returns.parquet"
    )

    deps = cli._build_deps(config)
    with pytest.raises(RuntimeError, match="different lengths"):
        deps.stage08_returns_provider(SimpleNamespace(campaign_id=campaign_id))


def test_build_deps_requires_margin_brackets(tmp_path: Path) -> None:
    config = _deps_config(tmp_path)
    config.pop("brackets")

    with pytest.raises(ValueError, match="margin brackets"):
        cli._build_deps(config)


def test_build_deps_loads_feasibility_contracts_from_lakehouse(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import strategy_finder.adapters.contract_specs as specs_mod

    captured: dict[str, object] = {}

    def _fake_load(
        root: object, cadence: object, memory_limit: object = None, threads: object = None
    ) -> list[str]:
        captured.update(root=root, cadence=cadence)
        return ["contract-spec"]

    monkeypatch.setattr(specs_mod, "load_exchange_contract_specs", _fake_load)
    config = _deps_config(tmp_path)
    config["feasibility_from_lakehouse"] = True

    deps = cli._build_deps(config)

    assert deps.feasibility_contracts == ["contract-spec"]
    assert captured["cadence"] == "5m"
    assert captured["root"] == config["lakehouse_root"]


def test_emit_run_alerts_returns_alerts_with_default_thresholds() -> None:
    seen: dict[str, object] = {}

    class _Metrics:
        def alerts(self, thresholds: object) -> list[dict[str, str]]:
            seen["thresholds"] = thresholds
            return [{"rule": "stage_too_slow"}]

    assert cli._emit_run_alerts(_Metrics(), SimpleNamespace()) == [{"rule": "stage_too_slow"}]
    assert seen["thresholds"] is not None

    cfg = SimpleNamespace(alert_thresholds=lambda: "sentinel-thresholds")
    assert cli._emit_run_alerts(_Metrics(), cfg) == [{"rule": "stage_too_slow"}]
    assert seen["thresholds"] == "sentinel-thresholds"


def test_calibrate_rejects_mixed_cadences(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import strategy_finder.stages.s06_declarative_compiler as s06_mod

    cadences = iter(["5m", "1m"])
    monkeypatch.setattr(
        s06_mod.CompiledManifestSpec,
        "from_manifest",
        classmethod(lambda cls, value: SimpleNamespace(base_cadence=next(cadences))),
    )
    first = tmp_path / "a.yaml"
    second = tmp_path / "b.yaml"
    first.write_text("x: 1\n", encoding="utf-8")
    second.write_text("x: 2\n", encoding="utf-8")

    result = runner.invoke(
        cli.app,
        [
            "calibrate",
            "--panel",
            str(tmp_path / "panel.parquet"),
            "--manifest",
            str(first),
            "--manifest",
            str(second),
        ],
    )

    assert result.exit_code != 0
    normalized = " ".join(result.output.replace("│", " ").split())
    assert "same base_cadence" in normalized


def test_cli_module_entrypoint_prints_help() -> None:
    import os
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[2]
    env = {**os.environ, "PYTHONPATH": str(root / "src")}
    proc = subprocess.run(
        [sys.executable, "-m", "strategy_finder.orchestration.cli", "--help"],
        capture_output=True,
        text=True,
        env=env,
        cwd=root,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0
    assert "calibrate" in proc.stdout
