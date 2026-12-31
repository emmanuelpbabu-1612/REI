"""Clocks injected into policy, confirmations, sessions and diagnostics."""

from __future__ import annotations

import time
from typing import Protocol


class Clock(Protocol):
    """Minimal clock interface used across the assistant."""

    def now(self) -> float:
        """Return wall-clock seconds since the Unix epoch."""

    def monotonic(self) -> float:
        """Return a monotonic timestamp in seconds."""


class SystemClock:
    """Clock backed by :mod:`time`."""

    def now(self) -> float:
        return time.time()

    def monotonic(self) -> float:
        return time.monotonic()


class FakeClock:
    """Deterministic clock for tests."""

    def __init__(self, now: float = 0.0, monotonic: float | None = None) -> None:
        self._now = float(now)
        self._monotonic = float(now if monotonic is None else monotonic)

    def now(self) -> float:
        return self._now

    def monotonic(self) -> float:
        return self._monotonic

    def advance(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError("time must not move backwards")
        self._now += seconds
        self._monotonic += seconds

    def set(self, now: float) -> None:
        delta = now - self._now
        self._now = float(now)
        self._monotonic += delta
