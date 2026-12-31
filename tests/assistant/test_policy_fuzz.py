"""A1.5.3: Seeded stdlib-only property and fuzz tests for the policy engine."""

from __future__ import annotations

import random
import unicodedata
from pathlib import Path

from rei.assistant.config.schema import DEFAULT_DENY_PATHS, PolicyConfig
from rei.assistant.core.clock import FakeClock
from rei.assistant.core.network import NetworkMode
from rei.assistant.policy.confirmations import ConfirmationManager
from rei.assistant.policy.engine import PolicyEngine
from rei.assistant.policy.taint import Provenance
from rei.assistant.policy.tiers import PolicyAction, PolicyRequest, RiskTier
from rei.assistant.tools.base import ToolSpec

CASES = 2000


def _make_tool(
    *,
    name: str = "file_write",
    risk_tier: RiskTier = RiskTier.T1,
    scope_kind: str = "paths",
    network: bool = False,
    caps: tuple[str, ...] = (),
) -> ToolSpec:
    return ToolSpec(
        name=name,
        description="fuzz tool",
        input_schema={},
        risk_tier=risk_tier,
        scope_kind=scope_kind,
        network=network,
        required_capabilities=caps,
    )


def _engine(
    ws: Path,
    *,
    network_mode: NetworkMode = NetworkMode.OFFLINE,
    allow_t3: bool = False,
    clock: FakeClock | None = None,
) -> tuple[PolicyEngine, FakeClock]:
    clk = clock or FakeClock(1000.0)
    cfg = PolicyConfig(
        workspace_roots=(ws,),
        deny_paths=DEFAULT_DENY_PATHS,
        allowed_capabilities=frozenset({"fs", "network", "exec"}),
        allowed_domains=("example.com",),
        allow_t3=allow_t3,
        voice_confirmation_tools=frozenset({"file_write", "net_tool", "t3_tool"}),
    )
    return PolicyEngine(cfg, clk, network_mode=network_mode), clk


def test_fuzz_denylisted_paths_never_allowed(tmp_path: Path) -> None:
    rng = random.Random(101)
    ws = tmp_path / "ws"
    ws.mkdir()
    engine, _ = _engine(ws)
    tool = _make_tool(risk_tier=RiskTier.T0)
    deny_samples = list(DEFAULT_DENY_PATHS)

    for _ in range(CASES):
        pat = rng.choice(deny_samples)
        if rng.random() < 0.3:
            pat = pat.upper()
        if rng.random() < 0.3:
            pat = pat + "."
        prefix = rng.choice(["", "sub/", "a/b/"])
        suffix = rng.choice(["", "/secret", "/id_rsa"])
        rel = f"{prefix}{pat}{suffix}"
        req = PolicyRequest(tool=tool, args={"path": rel}, scope_paths=(rel,))
        dec = engine.decide(req)
        assert dec.action is not PolicyAction.ALLOW, f"Allowed deny-listed path: {rel!r}"


def test_fuzz_paths_outside_roots_never_allowed_for_writes(tmp_path: Path) -> None:
    rng = random.Random(102)
    ws = tmp_path / "ws"
    ws.mkdir()
    engine, _ = _engine(ws)
    tool = _make_tool(name="write_file", risk_tier=RiskTier.T1)

    for _ in range(CASES):
        depth = rng.randint(1, 6)
        target = rng.choice(["etc/passwd", "outside.txt", "tmp/x", "home/user/a"])
        rel = "../" * depth + target
        req = PolicyRequest(tool=tool, args={"path": rel}, scope_paths=(rel,))
        dec = engine.decide(req)
        assert dec.action is not PolicyAction.ALLOW, f"Allowed escaped path: {rel!r}"


def test_fuzz_t3_never_allow_and_never_voice_confirm(tmp_path: Path) -> None:
    rng = random.Random(103)
    ws = tmp_path / "ws"
    ws.mkdir()
    tool = _make_tool(name="t3_tool", risk_tier=RiskTier.T3, scope_kind="none")
    provs = list(Provenance)

    for _ in range(CASES):
        allow_t3 = rng.random() < 0.5
        engine, clk = _engine(ws, allow_t3=allow_t3)
        cm = ConfirmationManager(clk, ttl_s=60.0)
        prov = frozenset(rng.sample(provs, k=rng.randint(0, 3)))
        req = PolicyRequest(tool=tool, args={"n": rng.randint(0, 100)}, provenance=prov)
        dec = engine.decide(req)
        assert dec.action is not PolicyAction.ALLOW
        if dec.action is PolicyAction.CONFIRM:
            assert dec.requires_channel != "trusted_or_voice"
            p = cm.create(dec)
            res = cm.resolve(p.plan_hash, approved=True, channel="voice")
            assert res.approved is False
            assert res.status == "invalid_channel"


def test_fuzz_taint_never_lowers_tier(tmp_path: Path) -> None:
    rng = random.Random(104)
    ws = tmp_path / "ws"
    ws.mkdir()
    engine, _ = _engine(ws)
    tiers = [RiskTier.T0, RiskTier.T1, RiskTier.T2, RiskTier.T3]
    untrusted = [
        Provenance.UNTRUSTED_WEB,
        Provenance.UNTRUSTED_FILE,
        Provenance.UNTRUSTED_OCR,
        Provenance.UNTRUSTED_CLIPBOARD,
        Provenance.UNTRUSTED_TOOL_OUTPUT,
    ]

    for _ in range(CASES):
        tier = rng.choice(tiers)
        net = rng.random() < 0.2
        tool = _make_tool(name="t", risk_tier=tier, scope_kind="none", network=net)
        clean_req = PolicyRequest(tool=tool, args={"x": 1}, provenance=frozenset())
        taint_prov = frozenset(rng.sample(untrusted, k=rng.randint(1, 3)))
        taint_req = PolicyRequest(tool=tool, args={"x": 1}, provenance=taint_prov)
        assert engine.decide(taint_req).effective_tier >= engine.decide(clean_req).effective_tier


def test_fuzz_network_tools_denied_offline(tmp_path: Path) -> None:
    rng = random.Random(105)
    ws = tmp_path / "ws"
    ws.mkdir()
    engine, _ = _engine(ws, network_mode=NetworkMode.OFFLINE, allow_t3=True)
    tiers = [RiskTier.T0, RiskTier.T1, RiskTier.T2, RiskTier.T3]

    for _ in range(CASES):
        tool = _make_tool(
            name="net_tool",
            risk_tier=rng.choice(tiers),
            scope_kind="domains",
            network=True,
        )
        req = PolicyRequest(tool=tool, args={"q": "x"}, domain="example.com")
        dec = engine.decide(req)
        assert dec.action is PolicyAction.DENY


def test_fuzz_confirmations_reject_mismatch_expired_and_replayed(tmp_path: Path) -> None:
    rng = random.Random(106)
    ws = tmp_path / "ws"
    ws.mkdir()
    tool = _make_tool(name="t2_tool", risk_tier=RiskTier.T2, scope_kind="none")

    for i in range(CASES):
        clk = FakeClock(1000.0 + i)
        engine, _ = _engine(ws, clock=clk)
        cm = ConfirmationManager(clk, ttl_s=60.0)
        dec = engine.decide(PolicyRequest(tool=tool, args={"i": i}))
        assert dec.action is PolicyAction.CONFIRM
        p = cm.create(dec)

        mode = rng.randint(0, 2)
        if mode == 0:
            res = cm.resolve(p.plan_hash + "x", approved=True, channel="ui")
            assert res.approved is False and res.status == "not_found"
        elif mode == 1:
            clk.advance(60.0 + rng.uniform(0.0, 100.0))
            res = cm.resolve(p.plan_hash, approved=True, channel="ui")
            assert res.approved is False and res.status == "expired"
        else:
            first = cm.resolve(p.plan_hash, approved=True, channel="ui")
            assert first.approved is True
            second = cm.resolve(p.plan_hash, approved=True, channel="ui")
            assert second.approved is False and second.status == "replayed"


def test_fuzz_decide_is_deterministic(tmp_path: Path) -> None:
    rng = random.Random(107)
    ws = tmp_path / "ws"
    ws.mkdir()
    engine, _ = _engine(ws)
    tiers = [RiskTier.T0, RiskTier.T1, RiskTier.T2, RiskTier.T3]
    provs = list(Provenance)

    for _ in range(CASES):
        tool = _make_tool(
            name="det",
            risk_tier=rng.choice(tiers),
            scope_kind=rng.choice(["none", "paths", "domains"]),
            network=rng.random() < 0.3,
        )
        req = PolicyRequest(
            tool=tool,
            args={"k": rng.randint(0, 999)},
            scope_paths=(rng.choice(["ok.txt", "../bad", ".env"]),),
            domain=rng.choice(["example.com", "evil.com"]),
            provenance=frozenset(rng.sample(provs, k=rng.randint(0, 2))),
        )
        assert engine.decide(req) == engine.decide(req)


def test_fuzz_adversarial_paths_never_raise(tmp_path: Path) -> None:
    rng = random.Random(108)
    ws = tmp_path / "ws"
    ws.mkdir()
    # Create a real symlink loop inside workspace
    loop_a = ws / "loop_a"
    loop_b = ws / "loop_b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)

    engine, _ = _engine(ws)
    tool = _make_tool(name="read_file", risk_tier=RiskTier.T0)

    evil_pool = [
        "loop_a",
        "loop_b/file",
        "a\x00b.txt",
        ".env\x00.txt",
        ".ENV",
        ".env.",
        ".env..",
        unicodedata.normalize("NFD", ".env"),
        unicodedata.normalize("NFD", ".ssh/id_rsa"),
        "a" * 5000,
        "../" * 50 + ".ssh/id_rsa",
        "..",
        "",
        "/etc/passwd",
        str(ws / ".." / "outside"),
    ]
    for i in range(CASES):
        base = rng.choice(evil_pool)
        if i % 5 == 0 and len(base) < 100:
            base = f"dir/{base}"
        req = PolicyRequest(tool=tool, args={"path": base}, scope_paths=(base,))
        dec = engine.decide(req)
        assert dec.action in (PolicyAction.ALLOW, PolicyAction.CONFIRM, PolicyAction.DENY)
        if "\x00" in base or ".env" in base.lower() or "ssh" in base.lower() or len(base) > 4096:
            assert dec.action is PolicyAction.DENY


def test_tainted_t2_voice_confirm_tool_requires_trusted_channel(tmp_path: Path) -> None:
    """Kills M08_voice_confirm_tainted: tainted T1->T2 tool must never allow voice confirm."""
    ws = tmp_path / "ws"
    ws.mkdir()
    engine, _ = _engine(ws)
    tool = _make_tool(name="file_write", risk_tier=RiskTier.T1, scope_kind="none")
    clean_t2 = _make_tool(name="file_write", risk_tier=RiskTier.T2, scope_kind="none")

    dec_clean = engine.decide(PolicyRequest(tool=clean_t2, args={"x": 1}))
    assert dec_clean.action is PolicyAction.CONFIRM
    assert dec_clean.requires_channel == "trusted_or_voice"

    dec_tainted = engine.decide(
        PolicyRequest(
            tool=tool,
            args={"x": 1},
            provenance=frozenset({Provenance.UNTRUSTED_WEB}),
        )
    )
    assert dec_tainted.effective_tier is RiskTier.T2
    assert dec_tainted.action is PolicyAction.CONFIRM
    assert dec_tainted.requires_channel == "trusted"
