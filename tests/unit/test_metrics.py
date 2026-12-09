"""In-process run metrics and threshold alerts."""

from __future__ import annotations

from strategy_finder.orchestration.metrics import AlertThresholds, RunMetrics


def _populated() -> RunMetrics:
    metrics = RunMetrics()
    metrics.campaigns = 2
    metrics.record_attempt("s07")
    metrics.record_success("s07", 12.5)
    metrics.record_attempt("s08")
    metrics.record_failure("s08")
    metrics.record_budget_exhaustion()
    metrics.record_terminal("10_ADMITTED_SHADOW")
    return metrics


def test_snapshot_aggregates_counters() -> None:
    snapshot = _populated().snapshot()

    assert snapshot["campaigns"] == 2
    assert snapshot["budget_exhaustions"] == 1
    assert snapshot["total_attempts"] == 2
    assert snapshot["total_failures"] == 1
    assert snapshot["terminal_states"] == {"10_ADMITTED_SHADOW": 1}
    stages = {entry["stage"]: entry for entry in snapshot["stages"]}
    assert stages["s07"]["transitions"] == 1
    assert stages["s07"]["total_seconds"] == 12.5
    assert stages["s07"]["max_seconds"] == 12.5
    assert stages["s08"]["failures"] == 1


def test_no_alerts_when_inside_thresholds() -> None:
    metrics = _populated()

    alerts = metrics.alerts(
        AlertThresholds(
            stage_max_seconds=60.0, max_failure_rate=1.0, max_budget_exhaustions=1
        )
    )

    assert alerts == []


def test_alerts_fire_on_slow_stage_failure_rate_and_budget() -> None:
    alerts = _populated().alerts(
        AlertThresholds(
            stage_max_seconds=10.0, max_failure_rate=0.25, max_budget_exhaustions=0
        )
    )
    codes = {alert["code"] for alert in alerts}

    assert codes == {"STAGE_SLOW", "STAGE_FAILURE_RATE", "COMPUTE_BUDGET_EXHAUSTED"}
    slow = next(alert for alert in alerts if alert["code"] == "STAGE_SLOW")
    assert slow["stage"] == "s07"
    failure = next(alert for alert in alerts if alert["code"] == "STAGE_FAILURE_RATE")
    assert failure["stage"] == "s08"
