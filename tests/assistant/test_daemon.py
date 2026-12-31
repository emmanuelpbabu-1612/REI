"""Acceptance 2/5/9: end-to-end text daemon on fakes."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from rei.assistant.config.paths import XdgPaths
from rei.assistant.config.schema import AssistantConfig, PolicyConfig
from rei.assistant.core.clock import FakeClock
from rei.assistant.core.daemon import AssistantDaemon
from rei.assistant.llm.fake import FakeLLM
from rei.assistant.policy.taint import Provenance


async def _wait_pending(daemon: AssistantDaemon, timeout: float = 2.0):
    async def poll():
        while True:
            pending = daemon.confirmations.list_pending()
            if pending:
                return pending[0]
            await asyncio.sleep(0.005)

    return await asyncio.wait_for(poll(), timeout=timeout)


def _make_daemon(
    tmp_path: Path,
    workspace: Path,
    *,
    clock: FakeClock | None = None,
    config: AssistantConfig | None = None,
    llm: FakeLLM | None = None,
    with_memory: bool = False,
) -> AssistantDaemon:
    del with_memory
    xdg_dir = tmp_path / "xdg"
    paths = XdgPaths.resolve(
        env={
            "HOME": str(xdg_dir / "home"),
            "XDG_CONFIG_HOME": str(xdg_dir / "config"),
            "XDG_DATA_HOME": str(xdg_dir / "data"),
            "XDG_CACHE_HOME": str(xdg_dir / "cache"),
            "XDG_STATE_HOME": str(xdg_dir / "state"),
            "XDG_RUNTIME_DIR": str(xdg_dir / "run"),
        },
        home=xdg_dir / "home",
    )
    paths.ensure_dirs()
    clock = clock or FakeClock(1_700_000_000.0)
    config = config or AssistantConfig(
        policy=PolicyConfig(workspace_roots=(workspace,))
    )
    llm = llm or FakeLLM(clock=clock)
    return AssistantDaemon(config, clock=clock, llm=llm, paths=paths)


def test_fake_tool_turn_and_audit(tmp_path: Path, workspace: Path) -> None:
    async def scenario() -> None:
        clock = FakeClock(100.0)
        llm = FakeLLM(clock=clock)
        llm.enqueue_tool("fake_create_note", {"name": "demo", "content": "hello"})
        llm.enqueue_text("Done, created the note.")
        daemon = _make_daemon(tmp_path, workspace, clock=clock, llm=llm)
        await daemon.start()
        try:
            handle = daemon.submit_text("create a note")
            outcome = await asyncio.wait_for(handle.wait(), timeout=2.0)
            assert outcome.status == "ok"
            assert outcome.rewritten is False
            assert outcome.reply == "Done, created the note."
            assert outcome.state == "idle"
            assert len(outcome.tool_results) == 1
            result = outcome.tool_results[0]
            assert result["tool"] == "fake_create_note"
            assert result["status"] == "ok"
            assert outcome.evidence_ids == [result["result_id"]]
            assert (workspace / "notes" / "demo.txt").read_text(encoding="utf-8") == "hello"
            # Approval happened via policy ALLOW (T1), no confirmation required.
            assert daemon.confirmations.list_pending() == []
            audit = list(daemon.audit.iter_entries())
            assert len(audit) == 1
            payload = audit[0]["payload"]
            assert payload["tool"] == "fake_create_note"
            assert payload["policy_decision"] == "allow"
            assert payload["result_status"] == "ok"
            assert daemon.audit.verify().ok
            assert daemon.bus.subscribers == 1
        finally:
            await daemon.stop()
        assert daemon.bus.subscribers == 0

    asyncio.run(scenario())


def test_confirmation_approved_flow(tmp_path: Path, workspace: Path) -> None:
    async def scenario() -> None:
        clock = FakeClock(100.0)
        llm = FakeLLM(clock=clock)
        llm.enqueue_tool("fake_create_note", {"name": "demo", "content": "x"})
        llm.enqueue_text("Done.")
        llm.enqueue_tool("fake_delete_note", {"name": "demo"})
        llm.enqueue_text("Done, deleted the note.")
        daemon = _make_daemon(tmp_path, workspace, clock=clock, llm=llm)
        await daemon.start()
        try:
            first = await asyncio.wait_for(
                daemon.submit_text("create demo").wait(), timeout=2.0
            )
            assert first.status == "ok"

            handle = daemon.submit_text("delete demo")
            pending = await _wait_pending(daemon)
            assert pending.tool == "fake_delete_note"
            assert pending.effective_tier.value == 2
            assert pending.requires_channel == "trusted"
            assert pending.created_at == 100.0
            assert pending.expires_at == 160.0
            assert daemon.state.value == "awaiting_confirmation"
            resolution = daemon.confirm(pending.plan_hash, True, "typed")
            assert resolution.status == "approved"
            outcome = await asyncio.wait_for(handle.wait(), timeout=2.0)
            assert outcome.status == "ok"
            assert outcome.reply == "Done, deleted the note."
            assert outcome.state == "idle"
            assert not (workspace / "notes" / "demo.txt").exists()
            audit = list(daemon.audit.iter_entries())
            delete_entry = [
                e["payload"]
                for e in audit
                if e["payload"]["tool"] == "fake_delete_note"
            ][-1]
            assert delete_entry["confirmation_channel"] == "typed"
            assert delete_entry.get("decision", True)
            # Replay never approves again.
            assert daemon.confirm(pending.plan_hash, True, "typed").status == "replayed"
            assert daemon.confirm(pending.plan_hash, False, "typed").status == "replayed"
        finally:
            await daemon.stop()

    asyncio.run(scenario())


def test_confirmation_denied_and_expired(tmp_path: Path, workspace: Path) -> None:
    async def scenario() -> None:
        clock = FakeClock(200.0)
        llm = FakeLLM(clock=clock)
        llm.enqueue_tool("fake_delete_note", {"name": "missing"})
        daemon = _make_daemon(tmp_path, workspace, clock=clock, llm=llm)
        await daemon.start()
        try:
            handle = daemon.submit_text("delete missing")
            pending = await _wait_pending(daemon)
            resolution = daemon.confirm(pending.plan_hash, False, "typed")
            assert resolution.status == "denied"
            denied = await asyncio.wait_for(handle.wait(), timeout=2.0)
            assert denied.status == "denied"
            assert denied.state == "idle"
            assert "did not run" in denied.reply
            assert denied.tool_results[0]["status"] == "denied"

            llm.enqueue_tool("fake_delete_note", {"name": "missing"})
            handle = daemon.submit_text("delete missing again")
            pending = await _wait_pending(daemon)
            clock.advance(61.0)
            expired = daemon.expire_confirmations()
            assert expired == [pending.plan_hash]
            outcome = await asyncio.wait_for(handle.wait(), timeout=2.0)
            assert outcome.status == "expired"
            assert outcome.state == "idle"
            assert daemon.confirm(pending.plan_hash, True, "typed").status == "expired"
        finally:
            await daemon.stop()

    asyncio.run(scenario())


def test_invalid_channel_keeps_confirmation_pending(
    tmp_path: Path, workspace: Path
) -> None:
    async def scenario() -> None:
        clock = FakeClock(10.0)
        llm = FakeLLM(clock=clock)
        llm.enqueue_tool("fake_delete_note", {"name": "missing"})
        daemon = _make_daemon(tmp_path, workspace, clock=clock, llm=llm)
        await daemon.start()
        try:
            handle = daemon.submit_text("delete missing")
            pending = await _wait_pending(daemon)
            assert daemon.confirm(pending.plan_hash, True, "voice").status == (
                "invalid_channel"
            )
            assert daemon.state.value == "awaiting_confirmation"
            assert daemon.confirm(pending.plan_hash, False, "typed").status == "denied"
            outcome = await asyncio.wait_for(handle.wait(), timeout=2.0)
            assert outcome.status == "denied"
        finally:
            await daemon.stop()

    asyncio.run(scenario())


def test_policy_deny_and_honesty_rewrite(tmp_path: Path, workspace: Path) -> None:
    async def scenario() -> None:
        clock = FakeClock(10.0)
        llm = FakeLLM(clock=clock)
        llm.enqueue_tool("fake_send", {"message": "hello"})
        llm.enqueue_text("Done, sent the message.")
        daemon = _make_daemon(tmp_path, workspace, clock=clock, llm=llm)
        await daemon.start()
        try:
            outcome = await asyncio.wait_for(
                daemon.submit_text("send hello").wait(), timeout=2.0
            )
            assert outcome.tool_results[0]["status"] == "denied"
            assert outcome.rewritten is True
            assert "couldn't" in outcome.reply
            assert daemon.state.value == "idle"
            audit = list(daemon.audit.iter_entries())
            assert audit[-1]["payload"]["policy_decision"] == "deny"
            assert audit[-1]["payload"]["result_status"] == "denied"
        finally:
            await daemon.stop()

    asyncio.run(scenario())


def test_failed_tool_honesty_and_invalid_args(tmp_path: Path, workspace: Path) -> None:
    async def scenario() -> None:
        clock = FakeClock(10.0)
        llm = FakeLLM(clock=clock)
        llm.enqueue_tool("fake_fail", {"reason": "exploded"})
        llm.enqueue_text("Done, everything completed successfully.")
        llm.enqueue_tool("fake_echo", {"text": 123})
        llm.enqueue_text("Done again.")
        daemon = _make_daemon(tmp_path, workspace, clock=clock, llm=llm)
        await daemon.start()
        try:
            failed = await asyncio.wait_for(
                daemon.submit_text("fail").wait(), timeout=2.0
            )
            assert failed.status == "ok"
            assert failed.rewritten is True
            assert failed.tool_results[0]["status"] == "failed"
            assert "couldn't" in failed.reply

            invalid = await asyncio.wait_for(
                daemon.submit_text("bad args").wait(), timeout=2.0
            )
            assert invalid.rewritten is True
            assert invalid.tool_results[0]["status"] == "invalid_args"
            audit = list(daemon.audit.iter_entries())
            assert audit[-1]["payload"]["policy_decision"] == "invalid_args"
        finally:
            await daemon.stop()

    asyncio.run(scenario())


def test_audit_redacts_secret_arguments(tmp_path: Path, workspace: Path) -> None:
    async def scenario() -> None:
        clock = FakeClock(10.0)
        llm = FakeLLM(clock=clock)
        llm.enqueue_tool("fake_echo", {"text": "password=hunter2"})
        llm.enqueue_text("You said secret.")
        llm.enqueue_tool(
            "fake_echo",
            {"text": "ok"},
            provenance=Provenance.UNTRUSTED_WEB,
        )
        daemon = _make_daemon(tmp_path, workspace, clock=clock, llm=llm)
        await daemon.start()
        try:
            outcome = await asyncio.wait_for(
                daemon.submit_text("echo").wait(), timeout=2.0
            )
            assert outcome.status == "ok"
            raw = daemon.audit.path.read_text(encoding="utf-8")
            assert "hunter2" not in raw
            assert "[REDACTED]" in raw
            # Untrusted provenance on a T0 tool escalates to T1 (still allow).
            await asyncio.wait_for(
                daemon.submit_text("echo again").wait(), timeout=2.0
            )
            second = [e["payload"] for e in daemon.audit.iter_entries()][-1]
            assert second["policy_decision"] == "allow"
            assert second["effective_tier"] == 1
        finally:
            await daemon.stop()

    asyncio.run(scenario())


def test_cancel_mid_turn_returns_idle_without_orphans(
    tmp_path: Path, workspace: Path
) -> None:
    async def scenario() -> None:
        clock = FakeClock(10.0)
        llm = FakeLLM(clock=clock)
        llm.enqueue_text("slow answer", delay_s=5.0)
        daemon = _make_daemon(tmp_path, workspace, clock=clock, llm=llm)
        await daemon.start()
        try:
            before = len(asyncio.all_tasks())
            handle = daemon.submit_text("slow")
            await asyncio.sleep(0.03)
            assert daemon.state.value == "thinking"
            daemon.cancel_all("user aborted")
            outcome = await asyncio.wait_for(handle.wait(), timeout=2.0)
            assert outcome.status == "cancelled"
            assert outcome.reply == "Cancelled."
            assert outcome.notes == ["user aborted"]
            assert daemon.state.value == "idle"
            await asyncio.sleep(0)
            remaining = [
                task
                for task in asyncio.all_tasks()
                if not task.done() and task is not asyncio.current_task()
            ]
            assert len(remaining) <= before - 1
        finally:
            await daemon.stop()

    asyncio.run(scenario())


def test_cancel_during_confirmation(tmp_path: Path, workspace: Path) -> None:
    async def scenario() -> None:
        clock = FakeClock(10.0)
        llm = FakeLLM(clock=clock)
        llm.enqueue_tool("fake_delete_note", {"name": "x"})
        daemon = _make_daemon(tmp_path, workspace, clock=clock, llm=llm)
        await daemon.start()
        try:
            handle = daemon.submit_text("delete x")
            pending = await _wait_pending(daemon)
            daemon.cancel_all("cancelled during confirm")
            outcome = await asyncio.wait_for(handle.wait(), timeout=2.0)
            assert outcome.status == "cancelled"
            assert daemon.state.value == "idle"
            resolution = daemon.confirm(pending.plan_hash, True, "typed")
            assert resolution.status in {"cancelled", "replayed"}
            assert resolution.approved is False
            assert daemon.confirmations.list_pending() == []
        finally:
            await daemon.stop()

    asyncio.run(scenario())


def test_panic_revokes_confirmations_and_cancels_work(
    tmp_path: Path, workspace: Path
) -> None:
    async def scenario() -> None:
        clock = FakeClock(10.0)
        llm = FakeLLM(clock=clock)
        llm.enqueue_tool("fake_delete_note", {"name": "x"})
        daemon = _make_daemon(tmp_path, workspace, clock=clock, llm=llm)
        await daemon.start()
        try:
            handle = daemon.submit_text("delete x")
            pending = await _wait_pending(daemon)
            daemon.panic()
            outcome = await asyncio.wait_for(handle.wait(), timeout=2.0)
            assert outcome.status == "cancelled"
            assert daemon.state.value == "idle"
            assert daemon.confirmations.list_pending() == []
            assert daemon.confirm(pending.plan_hash, True, "typed").status == "replayed"
            assert daemon.session.permissions == set()
            entries = list(daemon.audit.iter_entries())
            assert any(e["payload"]["tool"] == "panic" for e in entries)
            assert daemon.audit.verify().ok
        finally:
            await daemon.stop()

    asyncio.run(scenario())


def test_budget_exhaustion_and_empty_input(tmp_path: Path, workspace: Path) -> None:
    async def scenario() -> None:
        clock = FakeClock(10.0)
        llm = FakeLLM(clock=clock)
        llm.enqueue_tool("fake_get_time", {})
        config = AssistantConfig(
            policy=PolicyConfig(workspace_roots=(workspace,), max_plan_steps=1)
        )
        daemon = _make_daemon(tmp_path, workspace, clock=clock, config=config, llm=llm)
        await daemon.start()
        try:
            with pytest.raises(ValueError):
                daemon.submit_text("   ")
            with pytest.raises(ValueError):
                daemon.submit_text("")
            outcome = await asyncio.wait_for(
                daemon.submit_text("time").wait(), timeout=2.0
            )
            assert outcome.status == "budget_exhausted"
            assert "budget" in outcome.reply
            assert daemon.state.value == "idle"
        finally:
            await daemon.stop()

    asyncio.run(scenario())


def test_memory_initialized_with_permissions(tmp_path: Path, workspace: Path) -> None:
    async def scenario() -> None:
        daemon = _make_daemon(tmp_path, workspace, with_memory=True)
        await daemon.start()
        try:
            assert daemon.memory.path.exists()
            assert daemon.memory.path.stat().st_mode & 0o777 == 0o600
            assert daemon.audit.verify().ok
        finally:
            await daemon.stop()

    asyncio.run(scenario())


def test_fake_llm_scripted_variants_and_capabilities() -> None:
    clock = FakeClock(1.0)

    async def scenario() -> None:
        from rei.assistant.llm.base import Message

        llm = FakeLLM(clock=clock)
        llm.enqueue_text("one", delay_s=0.0)
        llm.enqueue_error("bad")
        llm.enqueue({"text": "chunked", "chunks": ["a", "b"]})
        llm.enqueue_tool("fake_echo", {"text": "x"})
        assert llm.capabilities()["provider"] == "fake"
        out: list[list[str]] = []
        for _ in range(4):
            chunks = [
                chunk
                async for chunk in llm.stream(
                    [Message(role="user", content="hi")],
                    [],
                    cancel=__import__(
                        "rei.assistant.core.cancellation",
                        fromlist=["CancellationToken"],
                    ).CancellationToken(),
                    trace_id="t",
                )
            ]
            out.append([chunk.kind for chunk in chunks])
        assert out[0] == ["text", "done"]
        assert out[1] == ["error"]
        assert out[2] == ["text", "text", "done"]
        assert out[3] == ["tool_call", "done"]
        default = [
            chunk
            async for chunk in llm.stream(
                [Message(role="user", content="hi")],
                [],
                cancel=__import__(
                    "rei.assistant.core.cancellation",
                    fromlist=["CancellationToken"],
                ).CancellationToken(),
                trace_id="t",
            )
        ]
        assert default[0].text == "No scripted response remains."
        assert len(llm.requests) == 5

    asyncio.run(scenario())
