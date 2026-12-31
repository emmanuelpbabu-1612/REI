"""Acceptance 3 (policy engine): tiers, scope, taint, capabilities, limits."""

from __future__ import annotations

from pathlib import Path

import pytest

from rei.assistant.config.schema import PolicyConfig
from rei.assistant.core.clock import FakeClock
from rei.assistant.core.network import NetworkMode
from rei.assistant.core.session import RateState
from rei.assistant.policy.engine import PolicyEngine
from rei.assistant.policy.taint import Provenance
from rei.assistant.policy.tiers import (
    Decision,
    PolicyAction,
    PolicyRequest,
    RiskTier,
)
from rei.assistant.tools.base import ToolSpec


def _spec(
    name: str = "demo",
    *,
    tier: RiskTier = RiskTier.T0,
    network: bool = False,
    capabilities: tuple[str, ...] = ("fake",),
    scope_kind: str = "none",
) -> ToolSpec:
    return ToolSpec(
        name=name,
        description="test tool",
        input_schema={"type": "object"},
        risk_tier=tier,
        required_capabilities=capabilities,
        scope_kind=scope_kind,
        network=network,
    )


def _engine(
    tmp_path: Path,
    *,
    clock: FakeClock | None = None,
    network_mode: NetworkMode = NetworkMode.OFFLINE,
    **policy_kwargs,
) -> tuple[PolicyEngine, FakeClock]:
    clock = clock or FakeClock(1000.0)
    policy_kwargs.setdefault("workspace_roots", (tmp_path,))
    config = PolicyConfig(**policy_kwargs)
    return PolicyEngine(config, clock, network_mode=network_mode), clock


def _req(
    spec: ToolSpec,
    *,
    args: dict | None = None,
    provenance: set[Provenance] | frozenset[Provenance] = frozenset(
        {Provenance.USER_TYPED}
    ),
    scope_paths: tuple[str, ...] = (),
    domain: str | None = None,
    trace_id: str = "trace-1",
    enabled: frozenset[str] | None = None,
) -> PolicyRequest:
    return PolicyRequest(
        tool=spec,
        args=dict(args or {}),
        provenance=frozenset(provenance),
        scope_paths=scope_paths,
        domain=domain,
        trace_id=trace_id,
        enabled_capabilities=enabled,
    )


@pytest.mark.parametrize(
    ("tier", "action", "channel"),
    [
        (RiskTier.T0, PolicyAction.ALLOW, None),
        (RiskTier.T1, PolicyAction.ALLOW, None),
        (RiskTier.T2, PolicyAction.CONFIRM, "trusted"),
        (RiskTier.T3, PolicyAction.DENY, None),
    ],
)
def test_tier_table(tmp_path: Path, tier, action, channel) -> None:
    engine, _ = _engine(tmp_path)
    decision = engine.decide(_req(_spec(tier=tier)))
    assert isinstance(decision, Decision)
    assert decision.action is action
    assert decision.effective_tier is tier
    assert decision.requires_channel == channel


def test_t3_confirm_when_explicitly_enabled(tmp_path: Path) -> None:
    engine, _ = _engine(tmp_path, allow_t3=True)
    decision = engine.decide(_req(_spec(tier=RiskTier.T3, capabilities=("fake",))))
    assert decision.action is PolicyAction.CONFIRM
    assert decision.requires_channel == "trusted_fresh"


def test_capability_toggles_deny_missing(tmp_path: Path) -> None:
    engine, _ = _engine(tmp_path)
    spec = _spec(capabilities=("workspace",))
    denied = engine.decide(_req(spec, enabled=frozenset({"fake"})))
    assert denied.action is PolicyAction.DENY
    assert denied.missing_capabilities == ("workspace",)
    allowed = engine.decide(_req(spec, enabled=frozenset({"fake", "workspace"})))
    assert allowed.action is PolicyAction.ALLOW


def test_network_tool_offline_denied_before_scope(tmp_path: Path) -> None:
    engine, _ = _engine(tmp_path, network_mode=NetworkMode.OFFLINE)
    spec = _spec(
        "fetch",
        tier=RiskTier.T0,
        network=True,
        capabilities=("network",),
        scope_kind="domains",
    )
    decision = engine.decide(_req(spec, domain="example.com"))
    assert decision.action is PolicyAction.DENY
    assert decision.network is True
    assert "offline" in decision.reason


def test_network_tool_escalates_to_t2_and_requires_network_cap(
    tmp_path: Path,
) -> None:
    engine, _ = _engine(
        tmp_path,
        network_mode=NetworkMode.ALLOW_LISTED_PROVIDERS,
        allowed_domains=("example.com",),
    )
    spec = _spec(
        "fetch",
        tier=RiskTier.T0,
        network=True,
        capabilities=("network",),
        scope_kind="domains",
    )
    decision = engine.decide(_req(spec, domain="api.example.com"))
    assert decision.action is PolicyAction.CONFIRM
    assert decision.effective_tier is RiskTier.T2
    assert decision.network is True
    assert "network-capable" in decision.reason
    missing = engine.decide(
        _req(spec, domain="api.example.com", enabled=frozenset({"fake"}))
    )
    assert missing.action is PolicyAction.DENY
    assert "network" in missing.missing_capabilities


def test_taint_escalates_tier(tmp_path: Path) -> None:
    engine, _ = _engine(tmp_path)
    t1 = _spec(tier=RiskTier.T1)
    decision = engine.decide(
        _req(t1, provenance={Provenance.USER_TYPED, Provenance.UNTRUSTED_FILE})
    )
    assert decision.effective_tier is RiskTier.T2
    assert decision.action is PolicyAction.CONFIRM
    assert decision.tainted is True
    assert decision.requires_channel == "trusted"

    t2 = _spec(tier=RiskTier.T2)
    denied = engine.decide(_req(t2, provenance={Provenance.UNTRUSTED_WEB}))
    assert denied.effective_tier is RiskTier.T3
    assert denied.action is PolicyAction.DENY


def test_taint_t2_confirm_when_t3_allowed(tmp_path: Path) -> None:
    engine, _ = _engine(tmp_path, allow_t3=True)
    decision = engine.decide(
        _req(_spec(tier=RiskTier.T2), provenance={Provenance.UNTRUSTED_OCR})
    )
    assert decision.effective_tier is RiskTier.T3
    assert decision.action is PolicyAction.CONFIRM
    assert decision.requires_channel == "trusted_fresh"


def test_path_scope_checks_traversal_symlink_and_deny_list(tmp_path: Path) -> None:
    engine, _ = _engine(tmp_path)
    spec = _spec(tier=RiskTier.T0, capabilities=("workspace",), scope_kind="paths")
    assert (
        engine.decide(_req(spec, scope_paths=("ok.txt",))).action
        is PolicyAction.ALLOW
    )
    assert (
        engine.decide(_req(spec, scope_paths=("../escape.txt",))).action
        is PolicyAction.DENY
    )
    root = tmp_path
    outside = tmp_path.parent / "outside.txt"
    outside.write_text("x", encoding="utf-8")
    link = root / "link.txt"
    link.symlink_to(outside)
    assert (
        engine.decide(_req(spec, scope_paths=("link.txt",))).action
        is PolicyAction.DENY
    )
    assert (
        engine.decide(_req(spec, scope_paths=(".ssh/id_rsa",))).action
        is PolicyAction.DENY
    )
    assert (
        engine.decide(_req(spec, scope_paths=())).action is PolicyAction.DENY
    )


def test_domain_scope_allow_list(tmp_path: Path) -> None:
    engine, _ = _engine(tmp_path, allowed_domains=("example.com",))
    spec = _spec(scope_kind="domains", tier=RiskTier.T1)
    assert (
        engine.decide(_req(spec, domain="api.example.com")).action
        is PolicyAction.ALLOW
    )
    assert (
        engine.decide(_req(spec, domain="evil.example.org")).action
        is PolicyAction.DENY
    )
    assert engine.decide(_req(spec, domain=None)).action is PolicyAction.DENY


def test_voice_channel_only_when_configured_and_untainted(tmp_path: Path) -> None:
    engine, _ = _engine(
        tmp_path,
        voice_confirmation_tools=frozenset({"voice_tool"}),
    )
    voice_spec = _spec("voice_tool", tier=RiskTier.T2)
    decision = engine.decide(_req(voice_spec))
    assert decision.requires_channel == "trusted_or_voice"
    other = _spec("other_tool", tier=RiskTier.T2)
    assert engine.decide(_req(other)).requires_channel == "trusted"
    tainted = engine.decide(_req(voice_spec, provenance={Provenance.UNTRUSTED_FILE}))
    assert tainted.action is PolicyAction.DENY
    # Network tools never get voice confirmation.
    net = _spec(
        "voice_net",
        tier=RiskTier.T2,
        network=True,
        capabilities=("network",),
    )
    engine2, _ = _engine(
        tmp_path,
        network_mode=NetworkMode.OPEN,
        voice_confirmation_tools=frozenset({"voice_net"}),
    )
    assert engine2.decide(_req(net)).requires_channel == "trusted"


def test_rate_limits_per_minute_and_per_turn(tmp_path: Path) -> None:
    engine, clock = _engine(
        tmp_path,
        max_requests_per_minute=2,
        max_tool_calls_per_turn=2,
    )
    spec = _spec()
    rate = RateState()
    assert engine.decide(_req(spec), rate_state=rate).action is PolicyAction.ALLOW
    rate.record(clock.now())
    assert engine.decide(_req(spec), rate_state=rate).action is PolicyAction.ALLOW
    rate.record(clock.now())
    third = engine.decide(_req(spec), rate_state=rate)
    assert third.action is PolicyAction.DENY
    assert "per-minute" in third.reason
    clock.advance(61.0)
    rate.turn_calls = 0  # new turn: per-turn budget is not shared across turns
    assert engine.decide(_req(spec), rate_state=rate).action is PolicyAction.ALLOW

    turn_rate = RateState(turn_calls=2)
    turn_denied = engine.decide(_req(spec), rate_state=turn_rate)
    assert turn_denied.action is PolicyAction.DENY
    assert "per-turn" in turn_denied.reason


def test_zero_turn_budget_denies_all(tmp_path: Path) -> None:
    engine, _ = _engine(tmp_path, max_tool_calls_per_turn=0)
    decision = engine.decide(_req(_spec()), rate_state=RateState())
    assert decision.action is PolicyAction.DENY
    assert "per-turn" in decision.reason


def test_decision_is_pure_and_deterministic(tmp_path: Path) -> None:
    engine, _ = _engine(tmp_path)
    spec = _spec("note_tool", tier=RiskTier.T1)
    request = _req(spec, args={"text": "hello", "n": 1}, trace_id="trace-42")
    first = engine.decide(request)
    second = engine.decide(request)
    assert first == second
    changed = engine.decide(
        _req(spec, args={"text": "hello", "n": 2}, trace_id="trace-42")
    )
    assert changed.plan_hash != first.plan_hash
    other_trace = engine.decide(
        _req(spec, args={"text": "hello", "n": 1}, trace_id="trace-43")
    )
    assert other_trace.plan_hash != first.plan_hash


def test_preview_redacts_secrets(tmp_path: Path) -> None:
    engine, _ = _engine(tmp_path)
    spec = _spec("secret_tool", tier=RiskTier.T1)
    decision = engine.decide(
        _req(spec, args={"text": "password=hunter2", "token": "ghp_" + "a" * 36})
    )
    assert "hunter2" not in decision.preview
    assert "ghp_" not in decision.preview
    assert "[REDACTED]" in decision.preview
