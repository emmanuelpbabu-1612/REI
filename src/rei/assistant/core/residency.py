"""Model-residency / idle-unload policy interface (no implementation until A3).

A3 will provide concrete adapters for Ollama, faster-whisper and Piper. A1
only fixes the shape of the policy so the daemon can pass it through and
``doctor`` can report its configuration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from ..config.schema import ModelResidencyConfig


@dataclass(frozen=True)
class ModelUse:
    """Description of a model request entering or leaving the daemon."""

    provider: str
    model: str
    kind: str  # "llm" | "stt" | "tts"
    at: float


@dataclass(frozen=True)
class ResidencyDecision:
    """Whether a request may proceed or should wait/unload."""

    allowed: bool
    unload: tuple[str, ...] = ()
    reason: str = ""


class ModelResidencyPolicy(Protocol):
    """Interface implemented by the A3 residency manager."""

    @property
    def config(self) -> ModelResidencyConfig: ...

    def on_request(self, use: ModelUse, *, now: float) -> ResidencyDecision:
        """Called before a model is loaded or used."""
        ...

    def on_complete(self, use: ModelUse, *, now: float) -> None:
        """Called when a request finishes; updates idle timers."""
        ...

    def should_unload(
        self, loaded: list[ModelUse], *, now: float
    ) -> tuple[ModelUse, ...]:
        """Return loaded models whose idle timeout has elapsed."""
        ...

    def keep_warm(self, use: ModelUse) -> bool:
        """Whether *use* is exempt from idle unloading."""
        ...
