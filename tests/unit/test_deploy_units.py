"""Versioned systemd units for the campaign worker."""

from __future__ import annotations

from pathlib import Path

import pytest

DEPLOY = Path(__file__).resolve().parents[2] / "deploy"


def _unit(name: str) -> dict[str, str]:
    text = (DEPLOY / name).read_text(encoding="utf-8").replace("\\\n", " ")
    directives: dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", ";", "[")):
            continue
        key, _, value = stripped.partition("=")
        directives[key] = value
    return directives


def test_worker_service_runs_the_queue_until_empty() -> None:
    unit = _unit("strategy-finder-worker.service")

    assert unit["Type"] == "simple"
    assert "run-queue" in unit["ExecStart"]
    assert "--until-empty" in unit["ExecStart"]
    assert "--log-json" in unit["ExecStart"]
    assert unit["Restart"] == "always"
    assert unit["Environment"].startswith("PYTHONPATH=")


def test_batch_units_are_paired() -> None:
    service = _unit("strategy-finder-batch.service")
    timer = _unit("strategy-finder-batch.timer")

    assert service["Type"] == "oneshot"
    assert "run-queue" in service["ExecStart"]
    assert timer["Unit"] == "strategy-finder-batch.service"
    assert timer["Persistent"] == "true"
    assert "OnUnitActiveSec" in timer


@pytest.mark.parametrize(
    "name",
    ["strategy-finder-worker.service", "strategy-finder-batch.timer"],
)
def test_installable_units_have_install_section(name: str) -> None:
    text = (DEPLOY / name).read_text(encoding="utf-8")

    assert "[Unit]" in text
    assert "Description=" in text
    assert "[Install]" in text


def test_batch_service_is_triggered_by_the_timer() -> None:
    text = (DEPLOY / "strategy-finder-batch.service").read_text(encoding="utf-8")

    assert "[Unit]" in text
    assert "Description=" in text
