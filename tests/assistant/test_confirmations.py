"""Confirmations: plan hash binding, TTL, single-use, channel rules, properties."""

from __future__ import annotations

import random

import pytest

from rei.assistant.core.clock import FakeClock
from rei.assistant.policy.confirmations import (
    ConfirmationError,
    ConfirmationManager,
    canonical_plan_hash,
)
from rei.assistant.policy.tiers import Decision, PolicyAction, RiskTier


def _decision(
    plan_hash: str,
    *,
    tool: str = "fake_delete_note",
    tier: RiskTier = RiskTier.T2,
    channel: str | None = "trusted",
) -> Decision:
    return Decision(
        action=PolicyAction.CONFIRM,
        effective_tier=tier,
        preview=f'{{"tool":"{tool}"}}',
        reason="needs confirmation",
        requires_channel=channel,
        plan_hash=plan_hash,
        tool_name=tool,
    )


def test_canonical_plan_hash_is_stable_and_binds_fields() -> None:
    hash_a = canonical_plan_hash(
        "tool", {"a": 1, "b": 2}, scope_paths=("x",), domain="d", steps=("s1",)
    )
    hash_b = canonical_plan_hash(
        "tool", {"b": 2, "a": 1}, scope_paths=("x",), domain="d", steps=("s1",)
    )
    assert hash_a == hash_b
    assert hash_a.startswith("sha256:") and len(hash_a) == 71
    assert hash_a != canonical_plan_hash("other", {"a": 1, "b": 2})
    assert hash_a != canonical_plan_hash("tool", {"a": 1, "b": 3})
    assert hash_a != canonical_plan_hash("tool", {"a": 1, "b": 2}, scope_paths=("y",))
    assert hash_a != canonical_plan_hash("tool", {"a": 1, "b": 2}, domain="other")
    assert hash_a != canonical_plan_hash("tool", {"a": 1, "b": 2}, steps=("s2",))


def test_ttl_expiry_boundary_with_injected_clock() -> None:
    clock = FakeClock(1000.0)
    manager = ConfirmationManager(clock, ttl_s=60.0)
    pending = manager.create(_decision("sha256:" + "a" * 64))
    assert pending.created_at == 1000.0
    assert pending.expires_at == 1060.0
    clock.advance(59.999)
    assert manager.get(pending.plan_hash) is not None
    clock.advance(0.001)
    assert manager.get(pending.plan_hash) is None
    assert manager.list_pending() == []
    result = manager.resolve(pending.plan_hash, approved=True, channel="typed")
    assert result.status == "expired"
    assert result.approved is False


def test_single_use_approval_and_denial() -> None:
    clock = FakeClock(100.0)
    manager = ConfirmationManager(clock, ttl_s=60.0)
    plan_a = "sha256:" + "1" * 64
    manager.create(_decision(plan_a))
    approved = manager.resolve(plan_a, approved=True, channel="typed")
    assert approved.status == "approved"
    assert approved.approved is True
    replay = manager.resolve(plan_a, approved=True, channel="typed")
    assert replay.status == "replayed"
    assert replay.approved is False
    with pytest.raises(ConfirmationError):
        manager.create(_decision(plan_a))

    plan_b = "sha256:" + "2" * 64
    manager.create(_decision(plan_b))
    denied = manager.resolve(plan_b, approved=False, channel="typed")
    assert denied.status == "denied"
    assert denied.approved is False
    assert manager.resolve(plan_b, approved=True, channel="typed").status == "replayed"


def test_plan_hash_mismatch_does_not_consume_original() -> None:
    manager = ConfirmationManager(FakeClock(10.0), ttl_s=60.0)
    plan_a = "sha256:" + "a" * 64
    plan_b = "sha256:" + "b" * 64
    manager.create(_decision(plan_a))
    mismatch = manager.resolve(plan_b, approved=True, channel="typed")
    assert mismatch.status == "not_found"
    assert mismatch.approved is False
    assert manager.get(plan_a) is not None
    result = manager.resolve(plan_a, approved=True, channel="typed")
    assert result.status == "approved"


def test_channel_rules() -> None:
    clock = FakeClock(0.0)
    manager = ConfirmationManager(clock)
    trusted_hash = "sha256:" + "a" * 64
    manager.create(_decision(trusted_hash, channel="trusted"))
    bad = manager.resolve(trusted_hash, approved=True, channel="voice")
    assert bad.status == "invalid_channel"
    assert manager.resolve(trusted_hash, approved=True, channel="voice").status == (
        "invalid_channel"
    )
    assert manager.resolve(trusted_hash, approved=True, channel="typed").status == (
        "approved"
    )

    voice_hash = "sha256:" + "b" * 64
    manager.create(_decision(voice_hash, channel="trusted_or_voice"))
    assert (
        manager.resolve(voice_hash, approved=True, channel="voice").status
        == "approved"
    )

    fresh_hash = "sha256:" + "c" * 64
    manager.create(_decision(fresh_hash, channel="trusted_fresh"))
    assert (
        manager.resolve(fresh_hash, approved=True, channel="hotkey").status
        == "approved"
    )
    assert (
        manager.resolve(fresh_hash, approved=True, channel="typed").status
        == "replayed"
    )


def test_revoke_all_consumes_pending() -> None:
    manager = ConfirmationManager(FakeClock(0.0))
    plan = "sha256:" + "f" * 64
    manager.create(_decision(plan))
    manager.revoke_all()
    assert manager.list_pending() == []
    assert manager.resolve(plan, approved=True, channel="typed").status == "replayed"


def test_invalid_ttl_and_missing_hash() -> None:
    with pytest.raises(ValueError):
        ConfirmationManager(FakeClock(0.0), ttl_s=0)
    manager = ConfirmationManager(FakeClock(0.0))
    with pytest.raises(ConfirmationError):
        manager.create(_decision(""))


def test_property_ttl_expiry(seeded_random: random.Random) -> None:
    """Seeded property test: expiry iff now >= created_at + ttl."""
    for _ in range(250):
        created = seeded_random.uniform(0.0, 10_000.0)
        ttl = seeded_random.uniform(0.1, 300.0)
        plan = "sha256:" + f"{seeded_random.getrandbits(256):064x}"
        clock = FakeClock(created)
        manager = ConfirmationManager(clock, ttl_s=ttl)
        pending = manager.create(_decision(plan))
        delta = seeded_random.choice(
            [0.0, ttl, seeded_random.uniform(0.0, ttl * 2.0)]
        )
        clock.advance(delta)
        expected_expired = delta >= ttl
        result = manager.resolve(plan, approved=True, channel="typed")
        if expected_expired:
            assert result.status == "expired"
            assert result.approved is False
        else:
            assert result.status == "approved"
            assert result.approved is True
            assert pending.expires_at == created + ttl


def test_property_single_use(seeded_random: random.Random) -> None:
    """Seeded property test: a consumed hash can never approve again."""
    channels = ["typed", "ui", "hotkey", "voice"]
    for _ in range(250):
        plan = "sha256:" + f"{seeded_random.getrandbits(256):064x}"
        requires = seeded_random.choice(["trusted", "trusted_or_voice", "trusted_fresh"])
        clock = FakeClock(seeded_random.uniform(0.0, 5000.0))
        manager = ConfirmationManager(clock, ttl_s=60.0)
        manager.create(_decision(plan, channel=requires))
        channel = seeded_random.choice(channels)
        first_approved = seeded_random.choice([True, False])
        first = manager.resolve(plan, approved=first_approved, channel=channel)
        allowed = channel in {"typed", "ui", "hotkey"} or (
            requires == "trusted_or_voice" and channel == "voice"
        )
        if not allowed:
            assert first.status == "invalid_channel"
            continue
        assert first.status == ("approved" if first_approved else "denied")
        for _ in range(3):
            after = manager.resolve(
                plan,
                approved=seeded_random.choice([True, False]),
                channel=seeded_random.choice(channels),
            )
            assert after.status == "replayed"
            assert after.approved is False
        with pytest.raises(ConfirmationError):
            manager.create(_decision(plan, channel=requires))


def test_property_plan_hash_mismatch(seeded_random: random.Random) -> None:
    """Seeded property test: a different plan hash never touches another plan."""
    for _ in range(250):
        args_a = {
            "name": f"n{seeded_random.randrange(1000)}",
            "text": seeded_random.choice(["a", "b", "c"]),
            "n": seeded_random.randrange(100),
        }
        args_b = {
            "name": f"n{seeded_random.randrange(1000)}",
            "text": seeded_random.choice(["a", "b", "c"]),
            "n": seeded_random.randrange(100),
        }
        hash_a = canonical_plan_hash("tool", args_a)
        hash_b = canonical_plan_hash("tool", args_b)
        clock = FakeClock(100.0)
        manager = ConfirmationManager(clock, ttl_s=60.0)
        manager.create(_decision(hash_a))
        if hash_b != hash_a:
            wrong = manager.resolve(hash_b, approved=True, channel="typed")
            assert wrong.status == "not_found"
            assert wrong.approved is False
            assert manager.get(hash_a) is not None
        decision = seeded_random.choice([True, False])
        ok = manager.resolve(hash_a, approved=decision, channel="typed")
        assert ok.status == ("approved" if decision else "denied")
        assert ok.approved is decision
