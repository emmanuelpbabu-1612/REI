"""Injected-clock latency tracing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..core.clock import Clock, SystemClock


@dataclass(frozen=True)
class TraceEvent:
    name: str
    ts: float
    attrs: dict[str, Any] = field(default_factory=dict)


class TraceRecorder:
    """Ordered marks with durations between consecutive marks."""

    def __init__(self, clock: Clock | None = None, *, trace_id: str = "") -> None:
        self.clock = clock or SystemClock()
        self.trace_id = trace_id
        self._events: list[TraceEvent] = []

    def mark(self, name: str, **attrs: Any) -> TraceEvent:
        event = TraceEvent(name=name, ts=self.clock.now(), attrs=dict(attrs))
        self._events.append(event)
        return event

    def events(self) -> list[TraceEvent]:
        return list(self._events)

    def latency_summary(self) -> dict[str, float]:
        summary: dict[str, float] = {}
        if len(self._events) < 2:
            return summary
        for previous, current in zip(self._events, self._events[1:], strict=False):
            label = f"{previous.name}->{current.name}"
            delta_ms = max(0.0, (current.ts - previous.ts) * 1000.0)
            summary[label] = summary.get(label, 0.0) + delta_ms
        return summary
