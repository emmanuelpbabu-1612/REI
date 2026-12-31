"""Session and per-turn budgets."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

from .cancellation import CancellationSource, CancellationToken
from .clock import Clock, SystemClock
from .state_machine import ConversationState


@dataclass
class TurnBudget:
    max_steps: int = 8
    max_tool_calls: int = 8
    wall_seconds: float = 60.0
    max_requests_per_minute: int = 30

    def validate(self) -> None:
        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive")
        if self.max_tool_calls < 0:
            raise ValueError("max_tool_calls must be non-negative")
        if self.wall_seconds <= 0:
            raise ValueError("wall_seconds must be positive")
        if self.max_requests_per_minute <= 0:
            raise ValueError("max_requests_per_minute must be positive")


@dataclass
class RateState:
    """Mutable rate-limit counters injected into policy decisions."""

    minute_timestamps: list[float] = field(default_factory=list)
    task_calls: int = 0
    turn_calls: int = 0

    def prune(self, now: float, window_s: float = 60.0) -> None:
        cutoff = now - window_s
        self.minute_timestamps = [t for t in self.minute_timestamps if t > cutoff]

    def record(self, now: float) -> None:
        self.prune(now)
        self.minute_timestamps.append(now)
        self.task_calls += 1
        self.turn_calls += 1


@dataclass
class Turn:
    trace_id: str
    budget: TurnBudget
    started_at: float
    state: ConversationState = ConversationState.CAPTURING
    steps: int = 0
    tool_calls: int = 0
    source: CancellationSource = field(default_factory=CancellationSource)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def token(self) -> CancellationToken:
        return self.source.token

    def cancel(self, reason: str = "cancelled") -> None:
        self.source.cancel(reason)


@dataclass
class Session:
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    clock: Clock = field(default_factory=SystemClock)
    capabilities: set[str] = field(
        default_factory=lambda: {"fake", "read", "workspace", "network"}
    )
    permissions: set[str] = field(default_factory=set)
    active_turn: Turn | None = None
    created_at: float = 0.0
    expires_at: float | None = None

    def __post_init__(self) -> None:
        if self.created_at == 0.0:
            self.created_at = self.clock.now()

    def expired(self) -> bool:
        return self.expires_at is not None and self.clock.now() >= self.expires_at

    def start_turn(self, budget: TurnBudget) -> Turn:
        budget.validate()
        trace_id = uuid.uuid4().hex
        turn = Turn(trace_id=trace_id, budget=budget, started_at=self.clock.now())
        self.active_turn = turn
        return turn

    def end_turn(self, turn: Turn | None = None) -> None:
        if turn is None or self.active_turn is turn:
            self.active_turn = None

    def revoke(self) -> None:
        self.permissions.clear()
        if self.active_turn is not None:
            self.active_turn.cancel("session revoked")
            self.active_turn = None
