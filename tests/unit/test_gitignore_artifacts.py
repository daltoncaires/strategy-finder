"""Regression guard for the .gitignore rules around parquet artifacts.

`/*.parquet` was added so the documented real-data workflow can drop
`panel.parquet` in the repository root. Because the pattern is anchored, the
parquet fixture under `tests/fixtures/` must stay trackable: a broadened rule
would silently drop test data from version control.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import polars as pl
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE = Path("tests/fixtures/panel_5m.parquet")


def _is_ignored(relative_path: str) -> bool:
    git = shutil.which("git")
    if git is None:
        pytest.skip("git is not available")
    result = subprocess.run(
        [git, "check-ignore", "-q", "--no-index", "--", relative_path],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode not in (0, 1):
        pytest.skip(f"git check-ignore failed: {result.stderr.strip()}")
    return result.returncode == 0


def test_fixture_parquet_stays_trackable() -> None:
    assert not _is_ignored(str(FIXTURE))
    assert not _is_ignored("examples/panel.parquet")


def test_root_workflow_artifacts_are_ignored() -> None:
    assert _is_ignored("panel.parquet")
    assert _is_ignored("symbols.txt")
    assert _is_ignored("prod.sig")


def test_nested_run_directories_are_ignored() -> None:
    for path in (
        "cache/base_panel.parquet",
        "lakehouse/curated_pit/exchange=binance_usdm/part-000.parquet",
        "calibration_out/trial_0001/returns.parquet",
        "returns/0_returns.parquet",
    ):
        assert _is_ignored(path), path


def test_fixture_is_a_point_in_time_panel() -> None:
    panel = pl.read_parquet(REPO_ROOT / FIXTURE)

    assert panel.height == 24
    assert {
        "timestamp_us",
        "decision_time_us",
        "available_at_us",
        "symbol",
        "close",
        "best_bid",
        "best_ask",
        "depth_10bps_usdt",
        "last_funding_rate",
        "is_funding_cut",
    }.issubset(panel.columns)
    assert (panel["available_at_us"] <= panel["decision_time_us"]).all()
    assert (panel["best_bid"] < panel["best_ask"]).all()
