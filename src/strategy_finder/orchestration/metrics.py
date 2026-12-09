"""In-process run metrics and threshold alerts (no external metrics backend)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class AlertThresholds:
    """Thresholds that turn run metrics into operator alerts."""

    stage_max_seconds: float = 900.0
    max_failure_rate: float = 0.05
    max_budget_exhaustions: int = 0


@dataclass
class StageMetric:
    """Aggregated counters for one stage across a runner instance."""

    stage: str
    attempts: int = 0
    failures: int = 0
    transitions: int = 0
    total_seconds: float = 0.0
    max_seconds: float = 0.0

    def as_dict(self) -> dict[str, float | int | str]:
        return {
            "stage": self.stage,
            "attempts": self.attempts,
            "failures": self.failures,
            "transitions": self.transitions,
            "total_seconds": round(self.total_seconds, 6),
            "max_seconds": round(self.max_seconds, 6),
        }


@dataclass
class RunMetrics:
    """Counters collected by the runner and exported as one structured event."""

    stages: dict[str, StageMetric] = field(default_factory=dict)
    budget_exhaustions: int = 0
    campaigns: int = 0
    terminal_states: dict[str, int] = field(default_factory=dict)

    def _stage(self, name: str) -> StageMetric:
        metric = self.stages.get(name)
        if metric is None:
            metric = StageMetric(stage=name)
            self.stages[name] = metric
        return metric

    def record_attempt(self, stage: str) -> None:
        self._stage(stage).attempts += 1

    def record_success(self, stage: str, elapsed_seconds: float) -> None:
        metric = self._stage(stage)
        metric.transitions += 1
        metric.total_seconds += elapsed_seconds
        metric.max_seconds = max(metric.max_seconds, elapsed_seconds)

    def record_failure(self, stage: str) -> None:
        self._stage(stage).failures += 1

    def record_budget_exhaustion(self) -> None:
        self.budget_exhaustions += 1

    def record_terminal(self, state: str) -> None:
        self.terminal_states[state] = self.terminal_states.get(state, 0) + 1

    def snapshot(self) -> dict[str, object]:
        total_attempts = sum(m.attempts for m in self.stages.values())
        total_failures = sum(m.failures for m in self.stages.values())
        return {
            "campaigns": self.campaigns,
            "budget_exhaustions": self.budget_exhaustions,
            "total_attempts": total_attempts,
            "total_failures": total_failures,
            "terminal_states": dict(self.terminal_states),
            "stages": [m.as_dict() for m in self.stages.values()],
        }

    def alerts(self, thresholds: AlertThresholds) -> list[dict[str, object]]:
        """Evaluate threshold rules against the collected counters."""
        alerts: list[dict[str, object]] = []
        for metric in self.stages.values():
            if metric.max_seconds > thresholds.stage_max_seconds:
                alerts.append(
                    {
                        "code": "STAGE_SLOW",
                        "stage": metric.stage,
                        "max_seconds": round(metric.max_seconds, 6),
                        "threshold": thresholds.stage_max_seconds,
                    }
                )
            if metric.attempts and metric.failures / metric.attempts > thresholds.max_failure_rate:
                alerts.append(
                    {
                        "code": "STAGE_FAILURE_RATE",
                        "stage": metric.stage,
                        "failures": metric.failures,
                        "attempts": metric.attempts,
                        "threshold": thresholds.max_failure_rate,
                    }
                )
        if self.budget_exhaustions > thresholds.max_budget_exhaustions:
            alerts.append(
                {
                    "code": "COMPUTE_BUDGET_EXHAUSTED",
                    "count": self.budget_exhaustions,
                    "threshold": thresholds.max_budget_exhaustions,
                }
            )
        return alerts
