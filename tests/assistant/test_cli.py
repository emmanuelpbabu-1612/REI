"""CLI subcommands, exit codes and error handling on temp XDG directories."""

from __future__ import annotations

import asyncio
import io
import json
import os
from pathlib import Path

import pytest

from rei.assistant.audit.log import AuditEvent, AuditLog
from rei.assistant.cli import build_parser, main
from rei.assistant.clients.repl import ReplClient, format_event
from rei.assistant.config.paths import XdgPaths
from rei.assistant.config.schema import AssistantConfig, PolicyConfig
from rei.assistant.core.clock import FakeClock
from rei.assistant.core.daemon import AssistantDaemon


def _setup_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> XdgPaths:
    root = tmp_path / "xdg"
    monkeypatch.setenv("HOME", str(root / "home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(root / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(root / "data"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(root / "cache"))
    monkeypatch.setenv("XDG_STATE_HOME", str(root / "state"))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(root / "run"))
    paths = XdgPaths.resolve(os.environ)
    paths.ensure_dirs()
    return paths


def test_build_parser_all_subcommands() -> None:
    parser = build_parser()
    commands = [
        ["daemon"],
        ["repl"],
        ["doctor"],
        ["audit", "tail"],
        ["audit", "verify"],
        ["memory", "list"],
        ["memory", "show", "id"],
        ["memory", "edit", "id", "value"],
        ["memory", "delete", "id"],
        ["memory", "export"],
        ["memory", "wipe", "--yes"],
        ["panic"],
        ["config", "show"],
        ["config", "validate"],
        ["stats"],
    ]
    for argv in commands:
        args = parser.parse_args(argv)
        assert callable(args.func)
    with pytest.raises(SystemExit):
        parser.parse_args([])


def test_config_show_and_validate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    paths = _setup_env(tmp_path, monkeypatch)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    config_text = (
        "[policy]\n"
        f'workspace_roots = ["{workspace}"]\n'
        "confirmation_ttl_s = 45\n"
        "[doctor]\n"
        "min_available_ram_mb = 512\n"
    )
    paths.config_file.write_text(config_text, encoding="utf-8")
    assert main(["config", "validate"]) == 0
    assert capsys.readouterr().out.strip() == "config OK"
    assert main(["config", "show"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["policy"]["workspace_roots"] == [str(workspace)]
    assert data["policy"]["confirmation_ttl_s"] == 45.0
    assert data["doctor"]["min_available_ram_mb"] == 512

    paths.config_file.write_text("[policy]\nunknown = 1\n", encoding="utf-8")
    assert main(["config", "validate"]) == 2
    captured = capsys.readouterr()
    assert "config error" in captured.err
    assert "Traceback" not in captured.err


def test_doctor_cli_json(tmp_path: Path, monkeypatch, capsys) -> None:
    _setup_env(tmp_path, monkeypatch)
    code = main(["doctor", "--json"])
    assert code in (0, 1)
    data = json.loads(capsys.readouterr().out)
    assert "checks" in data
    assert "ram_available_mb" in data
    assert any(c["name"] == "ram" for c in data["checks"])
    code = main(["doctor"])
    assert code in (0, 1)
    out = capsys.readouterr().out
    assert "REI Assistant Doctor" in out


def test_memory_cli_lifecycle(tmp_path: Path, monkeypatch, capsys) -> None:
    paths = _setup_env(tmp_path, monkeypatch)
    assert main(["memory", "add", "preference", "editor", "niri foot"]) == 0
    item_id = capsys.readouterr().out.strip()
    assert len(item_id) == 32
    assert paths.memory_db_path.stat().st_mode & 0o777 == 0o600

    assert main(["memory", "list"]) == 0
    assert "preference" in capsys.readouterr().out
    assert main(["memory", "list", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed[0]["id"] == item_id
    assert main(["memory", "show", item_id]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["value"] == "niri foot"
    assert main(["memory", "edit", item_id, "niri alacritty"]) == 0
    assert capsys.readouterr().out.strip() == "updated"
    assert main(["memory", "export"]) == 0
    exported = json.loads(capsys.readouterr().out)
    assert exported[0]["value"] == "niri alacritty"
    assert main(["memory", "show", "missing"]) == 1
    assert "not found" in capsys.readouterr().err
    assert main(["memory", "edit", "missing", "x"]) == 1
    capsys.readouterr()
    assert main(["memory", "delete", "missing"]) == 1
    capsys.readouterr()
    assert main(["memory", "delete", item_id]) == 0
    assert capsys.readouterr().out.strip() == "deleted"
    assert main(["memory", "list"]) == 0
    assert "memory is empty" in capsys.readouterr().out

    assert main(["memory", "add", "fact", "token", "ghp_" + "a" * 36]) == 2
    assert "memory write rejected" in capsys.readouterr().err
    assert main(["memory", "add", "fact", "k", "v"]) == 0
    capsys.readouterr()
    assert main(["memory", "wipe"]) == 2
    assert "refusing to wipe" in capsys.readouterr().err
    assert main(["memory", "wipe", "--yes"]) == 0
    assert capsys.readouterr().out.strip() == "memory wiped"


def test_audit_cli_and_stats(tmp_path: Path, monkeypatch, capsys) -> None:
    paths = _setup_env(tmp_path, monkeypatch)
    assert main(["audit", "verify"]) == 0
    assert "audit chain OK (0 entries)" in capsys.readouterr().out
    assert main(["audit", "tail"]) == 0
    assert "empty" in capsys.readouterr().out
    log = AuditLog(paths.audit_log_path)
    log.append(
        AuditEvent(
            trace_id="t1",
            tool="fake_echo",
            policy_decision="allow",
            result_status="ok",
            timestamp=10.0,
        )
    )
    log.append(
        AuditEvent(
            trace_id="t2",
            tool="fake_echo",
            policy_decision="deny",
            result_status="denied",
            timestamp=11.0,
        )
    )
    assert main(["audit", "tail", "-n", "1"]) == 0
    out = capsys.readouterr().out
    assert "t2" in out and "t1" not in out
    assert main(["audit", "tail", "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 2
    assert main(["audit", "verify", "--json"]) == 0
    verified = json.loads(capsys.readouterr().out)
    assert verified["ok"] is True and verified["count"] == 2
    assert main(["stats"]) == 0
    stats = capsys.readouterr().out
    assert "audit_entries: 2" in stats
    assert "audit_chain_ok: True" in stats
    assert '"fake_echo": 2' in stats
    # Tamper: verification fails with exit 1 and a clear error.
    text = paths.audit_log_path.read_text(encoding="utf-8")
    paths.audit_log_path.write_text(text.replace("fake_echo", "tampered"), encoding="utf-8")
    assert main(["audit", "verify"]) == 1
    assert "BROKEN" in capsys.readouterr().out
    assert main(["stats"]) == 1
    assert "audit_chain_ok: False" in capsys.readouterr().out


def test_repl_format_event() -> None:
    assert "idle -> thinking" in format_event(
        {"kind": "state_changed", "from_state": "idle", "to_state": "thinking", "trigger": "x"}
    )
    assert "fake_echo" in format_event(
        {"kind": "tool_proposed", "tool": "fake_echo", "args": "{}"}
    )
    assert "allow" in format_event(
        {
            "kind": "policy_decided",
            "tool": "fake_echo",
            "action": "allow",
            "effective_tier": 0,
            "reason": "ok",
        }
    )
    assert "ok" in format_event(
        {"kind": "tool_resulted", "tool": "fake_echo", "status": "ok"}
    )
    assert "requested" in format_event(
        {"kind": "confirmation_requested", "plan_hash": "sha256:x"}
    )
    assert "approved" in format_event(
        {"kind": "confirmation_resolved", "plan_hash": "p", "status": "approved"}
    )
    assert "user" in format_event({"kind": "cancel_requested", "reason": "user"})
    assert "boom" in format_event({"kind": "error_occurred", "message": "boom"})
    assert format_event({"kind": "llm_token", "text": "hi"}) == ""
    assert format_event({"kind": "weird"}) == "[event] weird"


def test_repl_over_real_socket(tmp_path: Path, workspace: Path) -> None:
    async def scenario() -> list[str]:
        clock = FakeClock(500.0)
        config = AssistantConfig(policy=PolicyConfig(workspace_roots=(workspace,)))
        daemon = AssistantDaemon(
            config,
            clock=clock,
            ipc_path=tmp_path / "assistant.sock",
            paths=XdgPaths.resolve(
                env={
                    "HOME": str(tmp_path / "home"),
                    "XDG_CONFIG_HOME": str(tmp_path / "config"),
                    "XDG_DATA_HOME": str(tmp_path / "data"),
                    "XDG_CACHE_HOME": str(tmp_path / "cache"),
                    "XDG_STATE_HOME": str(tmp_path / "state"),
                    "XDG_RUNTIME_DIR": str(tmp_path / "run"),
                },
                home=tmp_path / "home",
            ),
        )
        await daemon.start()
        lines: list[str] = []
        repl = ReplClient(
            tmp_path / "assistant.sock",
            input_stream=io.StringIO(
                "time\n"
                "create note demo hello world\n"
                "delete note demo\n"
                "y\n"
                ":state\n"
                ":help\n"
                ":unknown\n"
                ":quit\n"
            ),
            output=lines.append,
        )
        try:
            # DemoFakeLLM is injected by the CLI; use it explicitly here.
            from rei.assistant.cli import DemoFakeLLM

            daemon.llm = DemoFakeLLM(clock)
            daemon.composer = __import__(
                "rei.assistant.core.honesty", fromlist=["ReplyComposer"]
            ).ReplyComposer()
            code = await asyncio.wait_for(repl.run(), timeout=5.0)
            assert code == 0
        finally:
            await daemon.stop()
        return lines

    output = asyncio.run(scenario())
    joined = "\n".join(output)
    assert "The injected clock reads 500.0 (fake time)." in joined
    assert "Confirmation required" in joined
    assert "Done, created note 'demo'." in joined
    assert "Done, deleted note 'demo'." in joined
    assert "state: idle" in joined
    assert "Commands: :state" in joined
    assert "Unknown command" in joined


def test_repl_connect_failure(tmp_path: Path) -> None:
    lines: list[str] = []
    repl = ReplClient(
        tmp_path / "absent.sock",
        input_stream=io.StringIO(""),
        output=lines.append,
    )
    assert asyncio.run(repl.run()) == 1
    assert any("Cannot connect" in line for line in lines)


def test_panic_cli_without_daemon_returns_error(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    _setup_env(tmp_path, monkeypatch)
    code = main(["panic"])
    assert code == 1
    assert "panic failed" in capsys.readouterr().err


def test_panic_cli_sends_to_daemon(tmp_path: Path) -> None:
    async def scenario() -> None:
        sock = tmp_path / "assistant.sock"
        daemon = AssistantDaemon(
            AssistantConfig(),
            clock=FakeClock(1.0),
            ipc_path=sock,
            paths=XdgPaths.resolve(
                env={
                    "HOME": str(tmp_path / "home"),
                    "XDG_CONFIG_HOME": str(tmp_path / "config"),
                    "XDG_DATA_HOME": str(tmp_path / "data"),
                    "XDG_CACHE_HOME": str(tmp_path / "cache"),
                    "XDG_STATE_HOME": str(tmp_path / "state"),
                    "XDG_RUNTIME_DIR": str(tmp_path / "run"),
                },
                home=tmp_path / "home",
            ),
        )
        await daemon.start()
        try:
            import argparse

            from rei.assistant.cli import _cmd_panic

            args = argparse.Namespace(socket=str(sock))
            code = await asyncio.to_thread(_cmd_panic, args)
            assert code == 0
            await asyncio.sleep(0.05)
            assert any(
                e["payload"]["tool"] == "panic"
                for e in daemon.audit.iter_entries()
            )
        finally:
            await daemon.stop()

    asyncio.run(scenario())


def test_cli_daemon_subprocess_lifecycle(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """Spawn the daemon entry point, send panic via CLI, stop with SIGINT."""
    import signal
    import subprocess
    import sys
    import time

    paths = _setup_env(tmp_path, monkeypatch)
    workspace = tmp_path / "custom-ws"
    workspace.mkdir()
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root / "src")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "rei.assistant",
            "daemon",
            "--workspace",
            str(workspace),
        ],
        env=env,
        cwd=str(root),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 5.0
        while not paths.socket_path.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert paths.socket_path.exists(), proc.stderr.read() if proc.poll() is not None else "socket timeout"
        # Real CLI panic command reaches the daemon over the socket.
        assert main(["panic", "--socket", str(paths.socket_path)]) == 0
        assert "panic sent" in capsys.readouterr().out
        time.sleep(0.1)
        proc.send_signal(signal.SIGINT)
        stdout, stderr = proc.communicate(timeout=5.0)
        assert proc.returncode == 0, stderr
        assert "listening on" in stdout
        assert not paths.socket_path.exists()
        audit = AuditLog(paths.audit_log_path)
        assert audit.verify().ok
        assert any(
            entry["payload"]["tool"] == "panic"
            for entry in audit.iter_entries()
        )
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)
