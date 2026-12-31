"""Trusted confirmation manager with TTL, single-use and plan hashing."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from ..core.clock import Clock
from .tiers import Decision, RiskTier

TRUSTED_CHANNELS = frozenset({"ui", "hotkey", "typed"})
VOICE_CHANNEL = "voice"


class ConfirmationError(RuntimeError):
    """Raised for invalid confirmation manager operations."""


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )


def canonical_plan_hash(
    tool_name: str,
    args: Mapping[str, Any],
    *,
    scope_paths: Iterable[str] = (),
    domain: str | None = None,
    steps: Iterable[Any] = (),
) -> str:
    payload = {
        "tool": tool_name,
        "args": dict(args),
        "scope_paths": list(scope_paths),
        "domain": domain,
        "steps": list(steps),
    }
    digest = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    return "sha256:" + digest


@dataclass(frozen=True)
class PendingConfirmation:
    plan_hash: str
    tool: str
    preview: str
    effective_tier: RiskTier
    requires_channel: str
    created_at: float
    expires_at: float
    single_use: bool = True


@dataclass(frozen=True)
class ConfirmationResolution:
    approved: bool
    status: str
    plan_hash: str
    channel: str = ""
    pending: PendingConfirmation | None = None


class ConfirmationManager:
    """Stores pending approvals; time comes only from the injected clock."""

    def __init__(self, clock: Clock, *, ttl_s: float = 60.0) -> None:
        if ttl_s <= 0:
            raise ValueError("ttl_s must be positive")
        self._clock = clock
        self.ttl_s = float(ttl_s)
        self._pending: dict[str, PendingConfirmation] = {}
        self._consumed: set[str] = set()
        self._expired: set[str] = set()

    def create(self, decision: Decision) -> PendingConfirmation:
        if not decision.plan_hash:
            raise ConfirmationError("decision has no plan hash")
        if decision.plan_hash in self._pending:
            raise ConfirmationError("confirmation already pending")
        if decision.plan_hash in self._consumed:
            raise ConfirmationError("confirmation plan hash was already consumed")
        if decision.plan_hash in self._expired:
            raise ConfirmationError("confirmation plan hash already expired")
        now = self._clock.now()
        pending = PendingConfirmation(
            plan_hash=decision.plan_hash,
            tool=decision.tool_name,
            preview=decision.preview,
            effective_tier=decision.effective_tier,
            requires_channel=decision.requires_channel or "trusted",
            created_at=now,
            expires_at=now + self.ttl_s,
            single_use=True,
        )
        self._pending[pending.plan_hash] = pending
        return pending

    def get(self, plan_hash: str) -> PendingConfirmation | None:
        self.expire()
        return self._pending.get(plan_hash)

    def list_pending(self) -> list[PendingConfirmation]:
        self.expire()
        return list(self._pending.values())

    def expire(self) -> list[str]:
        now = self._clock.now()
        expired = [
            plan_hash
            for plan_hash, pending in self._pending.items()
            if now >= pending.expires_at
        ]
        for plan_hash in expired:
            self._pending.pop(plan_hash, None)
            self._expired.add(plan_hash)
        return expired

    @staticmethod
    def _channel_allowed(requires_channel: str, channel: str) -> bool:
        channel = channel.strip().lower()
        if requires_channel == "trusted":
            return channel in TRUSTED_CHANNELS
        if requires_channel == "trusted_or_voice":
            return channel in TRUSTED_CHANNELS or channel == VOICE_CHANNEL
        if requires_channel == "trusted_fresh":
            return channel in TRUSTED_CHANNELS
        return channel in TRUSTED_CHANNELS

    def resolve(
        self,
        plan_hash: str,
        *,
        approved: bool,
        channel: str,
    ) -> ConfirmationResolution:
        now = self._clock.now()
        pending = self._pending.get(plan_hash)
        if pending is None:
            if plan_hash in self._consumed:
                return ConfirmationResolution(
                    approved=False,
                    status="replayed",
                    plan_hash=plan_hash,
                    channel=channel,
                )
            if plan_hash in self._expired:
                return ConfirmationResolution(
                    approved=False,
                    status="expired",
                    plan_hash=plan_hash,
                    channel=channel,
                )
            return ConfirmationResolution(
                approved=False,
                status="not_found",
                plan_hash=plan_hash,
                channel=channel,
            )
        if now >= pending.expires_at:
            self._pending.pop(plan_hash, None)
            self._expired.add(plan_hash)
            return ConfirmationResolution(
                approved=False,
                status="expired",
                plan_hash=plan_hash,
                channel=channel,
                pending=pending,
            )
        if not self._channel_allowed(pending.requires_channel, channel):
            return ConfirmationResolution(
                approved=False,
                status="invalid_channel",
                plan_hash=plan_hash,
                channel=channel,
                pending=pending,
            )
        # Single use: consume on either approval or denial.
        self._pending.pop(plan_hash, None)
        self._consumed.add(plan_hash)
        if not approved:
            return ConfirmationResolution(
                approved=False,
                status="denied",
                plan_hash=plan_hash,
                channel=channel,
                pending=pending,
            )
        return ConfirmationResolution(
            approved=True,
            status="approved",
            plan_hash=plan_hash,
            channel=channel,
            pending=pending,
        )

    def revoke_all(self) -> None:
        for plan_hash in list(self._pending):
            self._consumed.add(plan_hash)
        self._pending.clear()
