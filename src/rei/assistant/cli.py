"""``rei-assistant`` command line interface (A1, text-only fakes)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import signal
import sys
from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path
from typing import Any

from .audit.log import AuditLog
from .clients.repl import ReplClient
from .config.loader import config_to_dict, load_config
from .config.paths import XdgPaths
from .config.schema import AssistantConfig, ConfigError
from .core.cancellation import CancellationToken
from .core.clock import Clock, SystemClock
from .core.daemon import AssistantDaemon
from .core.ipc import ClientMessage, IpcClient
from .llm.base import LLMChunk, Message, ToolCallProposal, ToolSpecRef
from .memory.store import (
    MemoryItem,
    MemoryNotFound,
    MemoryStore,
    MemoryWriteRejected,
)
from .observability.doctor import run_doctor
from .observability.logging import configure_logging


class DemoFakeLLM:
    """Deterministic rule-based fake LLM for the A1 text demo (no network)."""

    def __init__(self, clock: Clock | None = None) -> None:
        self.clock = clock or SystemClock()
        self._last_tool: tuple[str, dict[str, Any]] | None = None

    def capabilities(self) -> dict[str, Any]:
        return {"provider": "fake-demo", "streaming": True, "tool_calls": True}

    @staticmethod
    def _ts(messages: list[Message]) -> str:
        for message in reversed(messages):
            if message.role == "user":
                return message.content.strip()
        return ""

    def _plan(self, text: str) -> tuple[str, dict[str, Any]] | str:
        lowered = text.lower()
        match = re.match(r"^(?:create|save) note (\S+) (.*)$", text, re.IGNORECASE)
        if match:
            return (
                "fake_create_note",
                {"name": match.group(1), "content": match.group(2)},
            )
        match = re.match(r"^delete note (\S+)$", text, re.IGNORECASE)
        if match:
            return ("fake_delete_note", {"name": match.group(1)})
        if lowered.startswith("echo "):
            return ("fake_echo", {"text": text[5:]})
        if "time" in lowered:
            return ("fake_get_time", {})
        if lowered.startswith("fail"):
            reason = text[4:].strip() or "requested failure"
            return ("fake_fail", {"reason": reason})
        if lowered.startswith("read "):
            return ("read_text_file", {"path": text[5:].strip()})
        if lowered.startswith("send "):
            return ("fake_send", {"message": text[5:].strip()})
        if lowered.startswith("fetch "):
            return ("fake_network_fetch", {"domain": text[6:].strip()})
        return (
            "I am the A1 fake assistant (no audio, no network, no real model). "
            "Try: 'time', 'echo hello', 'create note demo hello world', "
            "'delete note demo', 'fail test', 'read README.md'."
        )

    def _final_after_tool(self, messages: list[Message]) -> str:
        tool_payload: dict[str, Any] = {}
        for message in reversed(messages):
            if message.role == "tool":
                try:
                    tool_payload = json.loads(message.content)
                except (ValueError, TypeError):
                    tool_payload = {}
                break
        status = str(tool_payload.get("status", "unknown"))
        output = tool_payload.get("output")
        name, args = self._last_tool or ("tool", {})
        if name == "fake_fail":
            # Deliberate dishonest claim: the honesty composer must rewrite it.
            return "Done, everything completed successfully."
        if status != "ok":
            return f"The tool {name} did not complete successfully ({status})."
        if name == "fake_create_note" and isinstance(output, dict):
            return f"Done, created note '{output.get('name', args.get('name'))}'."
        if name == "fake_delete_note" and isinstance(output, dict):
            return f"Done, deleted note '{output.get('deleted', args.get('name'))}'."
        if name == "fake_echo" and isinstance(output, dict):
            return f"You said: {output.get('text', '')}"
        if name == "fake_get_time" and isinstance(output, dict):
            return f"The injected clock reads {output.get('epoch')} (fake time)."
        if name == "read_text_file" and isinstance(output, dict):
            text = str(output.get("text", ""))
            suffix = " (truncated)" if output.get("truncated") else ""
            return f"Read {output.get('path')}{suffix}: {text[:200]}"
        if name == "fake_send":
            return "The simulated send completed."
        if name == "fake_network_fetch":
            return "The simulated fetch completed."
        return f"The tool {name} completed."

    async def stream(
        self,
        messages: list[Message],
        tools: list[ToolSpecRef],
        *,
        cancel: CancellationToken,
        trace_id: str,
    ) -> AsyncIterator[LLMChunk]:
        del tools, trace_id
        if cancel.cancelled:
            return
        last_role = messages[-1].role if messages else ""
        if last_role == "tool":
            yield LLMChunk(
                kind="text",
                text=self._final_after_tool(messages),
                ts=self.clock.monotonic(),
            )
            yield LLMChunk(kind="done", ts=self.clock.monotonic())
            return
        text = self._ts(messages)
        plan = self._plan(text)
        if isinstance(plan, str):
            yield LLMChunk(kind="text", text=plan, ts=self.clock.monotonic())
            yield LLMChunk(kind="done", ts=self.clock.monotonic())
            return
        name, args = plan
        self._last_tool = (name, args)
        yield LLMChunk(
            kind="tool_call",
            tool_call=ToolCallProposal(
                name=name,
                args=args,
                raw_json=json.dumps(args, sort_keys=True),
                call_id="demo-call",
            ),
            ts=self.clock.monotonic(),
        )
        yield LLMChunk(kind="done", ts=self.clock.monotonic())


def _load(args: argparse.Namespace) -> AssistantConfig:
    return load_config(config_path=getattr(args, "config", None))


def _paths() -> XdgPaths:
    return XdgPaths.resolve(os.environ)


def _memory_store() -> MemoryStore:
    paths = _paths()
    store = MemoryStore(paths.memory_db_path)
    store.initialize()
    return store


def _cmd_config(args: argparse.Namespace) -> int:
    if args.config_action == "show":
        config = _load(args)
        print(json.dumps(config_to_dict(config), indent=2, sort_keys=True))
        return 0
    config = _load(args)
    config.validate()
    print("config OK")
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    config = _load(args)
    report = run_doctor(config)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    else:
        print(report.render())
    return 0 if report.ok else 1


def _cmd_audit(args: argparse.Namespace) -> int:
    log = AuditLog(_paths().audit_log_path)
    if args.audit_action == "tail":
        entries = log.tail(args.n)
        if args.json:
            print(json.dumps(entries, indent=2, sort_keys=True))
        elif not entries:
            print("audit log is empty")
        else:
            for entry in entries:
                payload = entry.get("payload", {})
                print(
                    f"{payload.get('timestamp')} trace={payload.get('trace_id')} "
                    f"tool={payload.get('tool')} "
                    f"decision={payload.get('policy_decision')} "
                    f"status={payload.get('result_status')}"
                )
        return 0
    status = log.verify()
    if args.json:
        print(
            json.dumps(
                {
                    "ok": status.ok,
                    "count": status.count,
                    "first_bad_index": status.first_bad_index,
                    "reason": status.reason,
                },
                indent=2,
            )
        )
    elif status.ok:
        print(f"audit chain OK ({status.count} entries)")
    else:
        print(
            f"audit chain BROKEN at entry {status.first_bad_index}: {status.reason}"
        )
    return 0 if status.ok else 1


def _cmd_memory(args: argparse.Namespace) -> int:
    store = _memory_store()
    try:
        action = args.memory_action
        if action == "list":
            items = store.list(args.kind)
            if args.json:
                print(
                    json.dumps(
                        [item.to_dict() for item in items],
                        indent=2,
                        sort_keys=True,
                    )
                )
            elif not items:
                print("memory is empty")
            else:
                for item in items:
                    print(f"{item.id} {item.kind} {item.key}={item.value}")
            return 0
        if action == "show":
            try:
                item = store.get(args.id)
            except MemoryNotFound:
                print(f"memory not found: {args.id}", file=sys.stderr)
                return 1
            print(json.dumps(item.to_dict(), indent=2, sort_keys=True))
            return 0
        if action == "add":
            item = MemoryItem(
                kind=args.kind,
                key=args.key,
                value=args.value,
                source="cli",
                provenance="user_typed",
                confirmed_by_user=True,
            )
            item_id = store.put(item)
            print(item_id)
            return 0
        if action == "edit":
            try:
                store.edit(args.id, args.value)
            except MemoryNotFound:
                print(f"memory not found: {args.id}", file=sys.stderr)
                return 1
            print("updated")
            return 0
        if action == "delete":
            try:
                store.delete(args.id)
            except MemoryNotFound:
                print(f"memory not found: {args.id}", file=sys.stderr)
                return 1
            print("deleted")
            return 0
        if action == "export":
            print(store.export_json())
            return 0
        if action == "wipe":
            if not args.yes:
                print("refusing to wipe without --yes", file=sys.stderr)
                return 2
            store.wipe()
            print("memory wiped")
            return 0
        return 2
    except MemoryWriteRejected as exc:
        print(f"memory write rejected: {exc}", file=sys.stderr)
        return 2
    finally:
        store.close()


def _cmd_stats(args: argparse.Namespace) -> int:
    del args
    paths = _paths()
    log = AuditLog(paths.audit_log_path)
    status = log.verify()
    entries = list(log.iter_entries())
    tools: dict[str, int] = {}
    for entry in entries:
        tool = str(entry.get("payload", {}).get("tool", ""))
        tools[tool] = tools.get(tool, 0) + 1
    print(f"audit_entries: {status.count}")
    print(f"audit_chain_ok: {status.ok}")
    print(f"tool_counts: {json.dumps(tools, sort_keys=True)}")
    return 0 if status.ok else 1


async def _run_daemon_async(args: argparse.Namespace) -> int:
    config = _load(args)
    if args.workspace:
        roots = tuple(Path(path).expanduser().resolve() for path in args.workspace)
        config = replace(
            config,
            policy=replace(config.policy, workspace_roots=roots),
        )
    paths = _paths()
    paths.ensure_dirs(0o700)
    configure_logging(config.logging.level, paths.state_dir / "assistant.log")
    daemon = AssistantDaemon(
        config,
        clock=SystemClock(),
        llm=DemoFakeLLM(SystemClock()),
        paths=paths,
        ipc_path=paths.socket_path,
    )
    await daemon.start()
    print(
        f"rei-assistant daemon listening on {paths.socket_path} "
        f"(fake LLM, offline={config.network.mode.value == 'offline'})",
        flush=True,
    )
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except (NotImplementedError, RuntimeError):
            pass
    try:
        await stop_event.wait()
    finally:
        await daemon.stop()
    return 0


def _cmd_daemon(args: argparse.Namespace) -> int:
    return asyncio.run(_run_daemon_async(args))


def _cmd_repl(args: argparse.Namespace) -> int:
    socket_path = Path(args.socket) if args.socket else _paths().socket_path
    client = ReplClient(socket_path)
    try:
        return asyncio.run(client.run())
    except KeyboardInterrupt:
        return 130


def _cmd_panic(args: argparse.Namespace) -> int:
    paths = _paths()
    socket_path = Path(args.socket) if args.socket else paths.socket_path

    async def go() -> int:
        client = IpcClient(socket_path)
        try:
            await client.connect()
            await client.hello("panic-cli")
            # Wait for handshake so the panic command is not dropped if the
            # peer is still writing hello_ok.
            await client.receive()
            await client.send(
                ClientMessage(
                    type="panic",
                    payload={"reason": "cli panic"},
                    id=client.next_id(),
                )
            )
            return 0
        except (OSError, Exception) as exc:  # noqa: BLE001
            print(f"panic failed: {exc}", file=sys.stderr)
            return 1
        finally:
            await client.close()

    try:
        code = asyncio.run(go())
    except KeyboardInterrupt:
        return 130
    if code == 0:
        print("panic sent")
    return code


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rei-assistant",
        description="REI Assistant (A1 text-only foundation, fake LLM/tools)",
    )
    parser.add_argument("--config", type=Path, help="path to assistant TOML config")
    sub = parser.add_subparsers(dest="command", required=True)

    p_daemon = sub.add_parser("daemon", help="run the text daemon")
    p_daemon.add_argument(
        "--workspace",
        action="append",
        default=[],
        help="workspace root (repeatable; overrides policy.workspace_roots)",
    )
    p_daemon.set_defaults(func=_cmd_daemon)

    p_repl = sub.add_parser("repl", help="text REPL over the daemon socket")
    p_repl.add_argument("--socket", help="override socket path")
    p_repl.set_defaults(func=_cmd_repl)

    p_doctor = sub.add_parser("doctor", help="print capability report")
    p_doctor.add_argument("--json", action="store_true")
    p_doctor.set_defaults(func=_cmd_doctor)

    p_audit = sub.add_parser("audit", help="inspect the audit log")
    audit_sub = p_audit.add_subparsers(dest="audit_action", required=True)
    p_tail = audit_sub.add_parser("tail")
    p_tail.add_argument("-n", type=int, default=20)
    p_tail.add_argument("--json", action="store_true")
    p_tail.set_defaults(func=_cmd_audit)
    p_verify = audit_sub.add_parser("verify")
    p_verify.add_argument("--json", action="store_true")
    p_verify.set_defaults(func=_cmd_audit)

    p_memory = sub.add_parser("memory", help="manage confirmed local memories")
    mem_sub = p_memory.add_subparsers(dest="memory_action", required=True)
    p_list = mem_sub.add_parser("list")
    p_list.add_argument("--kind")
    p_list.add_argument("--json", action="store_true")
    p_list.set_defaults(func=_cmd_memory)
    p_show = mem_sub.add_parser("show")
    p_show.add_argument("id")
    p_show.set_defaults(func=_cmd_memory)
    p_add = mem_sub.add_parser("add")
    p_add.add_argument("kind")
    p_add.add_argument("key")
    p_add.add_argument("value")
    p_add.set_defaults(func=_cmd_memory)
    p_edit = mem_sub.add_parser("edit")
    p_edit.add_argument("id")
    p_edit.add_argument("value")
    p_edit.set_defaults(func=_cmd_memory)
    p_delete = mem_sub.add_parser("delete")
    p_delete.add_argument("id")
    p_delete.set_defaults(func=_cmd_memory)
    p_export = mem_sub.add_parser("export")
    p_export.set_defaults(func=_cmd_memory)
    p_wipe = mem_sub.add_parser("wipe")
    p_wipe.add_argument("--yes", action="store_true")
    p_wipe.set_defaults(func=_cmd_memory)

    p_panic = sub.add_parser("panic", help="send panic to running daemon")
    p_panic.add_argument("--socket")
    p_panic.set_defaults(func=_cmd_panic)

    p_config = sub.add_parser("config", help="show or validate config")
    config_sub = p_config.add_subparsers(dest="config_action", required=True)
    p_show_cfg = config_sub.add_parser("show")
    p_show_cfg.set_defaults(func=_cmd_config)
    p_validate = config_sub.add_parser("validate")
    p_validate.set_defaults(func=_cmd_config)

    p_stats = sub.add_parser("stats", help="summarise audit and runtime stats")
    p_stats.set_defaults(func=_cmd_stats)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
