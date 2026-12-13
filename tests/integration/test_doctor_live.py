"""Live `doctor` probe against PostgreSQL (opt-in via STRATEGY_FINDER_TEST_DB_URL).

The happy path needs a migrated schema, so this upgrades to head (idempotent)
exactly like the repository integration tests, then invokes the CLI probe
read-only: without `--config` the config/signer checks are vacuous-ok and the
database + lakehouse checks must carry the report to exit 0.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from strategy_finder.orchestration import cli

DB_URL = os.environ.get("STRATEGY_FINDER_TEST_DB_URL")
pytestmark = pytest.mark.skipif(not DB_URL, reason="STRATEGY_FINDER_TEST_DB_URL is not configured")


def _upgrade_schema(url: str) -> None:
    from alembic import command
    from alembic.config import Config

    root = Path(__file__).resolve().parents[2]
    cfg = Config(str(root / "alembic.ini"))
    cfg.set_main_option("script_location", str(root / "migrations"))
    cfg.set_main_option("sqlalchemy.url", url)
    command.upgrade(cfg, "head")


def test_doctor_happy_path_against_live_db(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert DB_URL is not None
    _upgrade_schema(DB_URL)
    monkeypatch.setenv("STRATEGY_FINDER_DB_URL", DB_URL)

    lakehouse = tmp_path / "lake"
    for dataset in ("klines_1m", "mark_index_1m", "funding"):
        part = (
            lakehouse
            / "curated_pit"
            / "exchange=binance_usdm"
            / f"dataset={dataset}"
            / "year=2026"
            / "part.parquet"
        )
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(b"")

    result = CliRunner().invoke(cli.app, ["doctor", "--lakehouse", str(lakehouse)])

    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["ok"] is True
    database = report["checks"]["database"]
    assert database["ok"] is True
    assert database["reachable"] is True
    assert database["schema_version"]
    assert isinstance(database["campaigns"], int)
    assert isinstance(database["calibrations_passed"], int)
    assert report["checks"]["lakehouse"]["ok"] is True
