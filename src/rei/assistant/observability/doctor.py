"""Read-only capability report for ``rei-assistant doctor``."""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config.paths import XdgPaths, ensure_private_dir
from ..config.schema import AssistantConfig

_RunFn = Callable[..., subprocess.CompletedProcess[str]]
_WhichFn = Callable[[str], str | None]


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: str  # ok | warn | fail | info
    detail: str
    fix: str = ""


@dataclass
class DoctorReport:
    checks: list[CheckResult] = field(default_factory=list)
    ram_available_mb: float | None = None
    min_available_ram_mb: int = 0
    generated_at: float = 0.0

    @property
    def ok(self) -> bool:
        return not any(check.status == "fail" for check in self.checks)

    def get(self, name: str) -> CheckResult | None:
        for check in self.checks:
            if check.name == name:
                return check
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "generated_at": self.generated_at,
            "ram_available_mb": self.ram_available_mb,
            "min_available_ram_mb": self.min_available_ram_mb,
            "checks": [
                {
                    "name": c.name,
                    "status": c.status,
                    "detail": c.detail,
                    "fix": c.fix,
                }
                for c in self.checks
            ],
        }

    def render(self) -> str:
        lines = ["REI Assistant Doctor", "===================="]
        labels = {"ok": " OK ", "warn": "WARN", "fail": "FAIL", "info": "INFO"}
        for check in self.checks:
            label = labels.get(check.status, check.status.upper())
            lines.append(f"[{label}] {check.name}: {check.detail}")
            if check.fix:
                lines.append(f"       fix: {check.fix}")
        if self.ram_available_mb is not None:
            lines.append(
                f"RAM available: {self.ram_available_mb:.1f} MiB "
                f"(threshold {self.min_available_ram_mb} MiB)"
            )
        counts: dict[str, int] = {}
        for check in self.checks:
            counts[check.status] = counts.get(check.status, 0) + 1
        summary = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        lines.append(f"Result: {'OK' if self.ok else 'FAIL'} ({summary})")
        return "\n".join(lines)


def _read_available_ram_mb(proc: Path) -> float | None:
    try:
        text = (proc / "meminfo").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    mem_free_kb: float | None = None
    for line in text.splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    return int(parts[1]) / 1024.0
                except ValueError:
                    return None
        if line.startswith("MemFree:"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    mem_free_kb = int(parts[1]) / 1024.0
                except ValueError:
                    mem_free_kb = None
    return mem_free_kb


def _run_safe(
    argv: list[str],
    *,
    timeout: float = 2.0,
    run: _RunFn = subprocess.run,
) -> tuple[bool, str]:
    try:
        completed = run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)
    output = (completed.stdout or completed.stderr or "").strip()
    return completed.returncode == 0, output


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def fix_assistant_permissions(
    env: Mapping[str, str] | None = None,
) -> list[str]:
    """Fix permissions only for assistant-owned XDG directories and files.

    Never touches sibling user directories or unrelated files. Returns a list
    of human-readable changes (empty when everything was already private).
    """
    env_map = os.environ if env is None else env
    paths = XdgPaths.resolve(env_map, home=env_map.get("HOME"))
    changes: list[str] = []

    for directory in (
        paths.config_dir,
        paths.data_dir,
        paths.cache_dir,
        paths.state_dir,
        paths.runtime_dir,
        paths.data_dir / "voice_commands",
    ):
        existed = directory.exists()
        before = (directory.stat().st_mode & 0o777) if existed else None
        if directory.is_symlink():
            continue
        ensure_private_dir(directory)
        if not existed or before != 0o700:
            changes.append(f"chmod 700 {directory}")

    candidates: list[tuple[Path, int]] = [
        (paths.audit_log_path, 0o600),
        (paths.memory_db_path, 0o600),
        (paths.memory_db_path.with_name(paths.memory_db_path.name + "-wal"), 0o600),
        (paths.memory_db_path.with_name(paths.memory_db_path.name + "-shm"), 0o600),
        (paths.state_dir / "assistant.log", 0o600),
        (paths.state_dir / "mic_state.json", 0o600),
        (paths.state_dir / "voice_latency.jsonl", 0o600),
        (paths.socket_path, 0o600),
    ]
    voice_dir = paths.data_dir / "voice_commands"
    if voice_dir.exists() and voice_dir.is_dir():
        candidates.extend((child, 0o600) for child in voice_dir.iterdir() if child.is_file())
    for candidate, mode in candidates:
        try:
            if candidate.is_symlink() or not candidate.exists() or not candidate.is_file():
                continue
            before = candidate.stat().st_mode & 0o777
            if before != mode:
                os.chmod(candidate, mode)
                changes.append(f"chmod {mode:o} {candidate}")
        except OSError:
            continue
    return changes


def run_doctor(
    config: AssistantConfig,
    *,
    env: Mapping[str, str] | None = None,
    proc: Path = Path("/proc"),
    which: _WhichFn | None = None,
    run: _RunFn = subprocess.run,
    clock_now: float | None = None,
) -> DoctorReport:
    env_map = os.environ if env is None else env
    which_fn = which or shutil.which
    checks: list[CheckResult] = []

    def add(name: str, status: str, detail: str, fix: str = "") -> None:
        checks.append(CheckResult(name=name, status=status, detail=detail, fix=fix))

    # Python / venv
    in_venv = sys.prefix != sys.base_prefix
    add(
        "python",
        "ok",
        f"{platform.python_implementation()} {platform.python_version()} "
        f"({sys.executable}, {'venv' if in_venv else 'system'})",
        "" if in_venv else "use the project virtualenv for assistant extras",
    )

    # Config validity
    try:
        config.validate()
        add("config", "ok", "configuration schema is valid")
    except Exception as exc:  # noqa: BLE001 - doctor must report all errors
        add("config", "fail", f"invalid configuration: {exc}", "fix the config file")

    paths = XdgPaths.resolve(env_map, home=env_map.get("HOME"))
    # XDG dirs and socket permissions
    xdg_dirs = (
        paths.config_dir,
        paths.data_dir,
        paths.cache_dir,
        paths.state_dir,
        paths.runtime_dir,
    )
    missing = [str(d) for d in xdg_dirs if not d.exists()]
    permission_problems: list[str] = []
    for directory in xdg_dirs:
        if directory.exists() and not directory.is_symlink():
            mode = directory.stat().st_mode & 0o777
            if mode & 0o077:
                permission_problems.append(f"{directory} mode {oct(mode)}")
    socket = paths.socket_path
    if socket.exists():
        mode = socket.stat().st_mode & 0o777
        if mode & 0o077:
            permission_problems.append(f"{socket} mode {oct(mode)}")
    if permission_problems:
        add(
            "xdg",
            "warn",
            "unsafe permissions: " + "; ".join(permission_problems),
            "run: rei-assistant doctor --fix-permissions",
        )
    elif missing:
        add(
            "xdg",
            "warn",
            f"missing directories: {', '.join(missing)}",
            "run the daemon or create them with mode 700",
        )
    else:
        add("xdg", "ok", f"runtime dir {paths.runtime_dir} (mode 700)")

    # Network policy
    mode = config.network.mode.value
    if mode == "offline":
        add("network", "ok", "offline (outbound sockets blocked by policy gateway)")
    elif mode == "allow_listed_providers":
        add(
            "network",
            "ok",
            f"allow_listed_providers: {', '.join(config.network.allowed_providers) or '(none)'}",
        )
    else:
        add(
            "network",
            "warn",
            "mode=open is configured",
            "prefer offline or allow_listed_providers for desktop use",
        )

    # RAM threshold
    available_mb = _read_available_ram_mb(proc)
    threshold = config.doctor.min_available_ram_mb
    if available_mb is None:
        add(
            "ram",
            "warn",
            "could not read MemAvailable from /proc/meminfo",
            "check /proc is mounted; RAM warning disabled",
        )
    elif available_mb < threshold:
        add(
            "ram",
            "warn",
            f"available RAM {available_mb:.1f} MiB is below threshold {threshold} MiB",
            "close memory-heavy apps or lower doctor.min_available_ram_mb",
        )
    else:
        add(
            "ram",
            "ok",
            f"available {available_mb:.1f} MiB (threshold {threshold} MiB)",
        )

    # Session / compositor
    session_type = env_map.get("XDG_SESSION_TYPE", "")
    desktop = env_map.get("XDG_CURRENT_DESKTOP", "")
    wayland = env_map.get("WAYLAND_DISPLAY", "")
    niri = env_map.get("NIRI_SOCKET", "")
    if session_type == "wayland" and wayland:
        detail = f"session={session_type} desktop={desktop or 'unknown'} wayland={wayland}"
        if niri:
            detail += f" niri={niri}"
        add("session", "ok", detail)
    else:
        add(
            "session",
            "warn",
            f"session={session_type or 'unset'} desktop={desktop or 'unset'} "
            f"WAYLAND_DISPLAY={wayland or 'unset'}",
            "run inside the graphical Wayland/Niri session for desktop features",
        )

    # Audio stack (read-only, safe subprocess)
    pipewire = which_fn("pipewire")
    pactl = which_fn("pactl")
    if not pactl:
        add(
            "audio",
            "info",
            f"pactl not found (pipewire={pipewire or 'missing'})",
            "install PipeWire/PulseAudio utilities for A2 audio checks",
        )
    else:
        ok, out = _run_safe(["pactl", "info"], run=run)
        if not ok:
            add(
                "audio",
                "warn",
                f"pactl info failed: {out[:160]}",
                "start PipeWire/PulseAudio for the user session",
            )
        else:
            server = next(
                (line.strip() for line in out.splitlines() if "Server Name" in line),
                "PulseAudio/PipeWire server",
            )
            ok_sources, sources_out = _run_safe(
                ["pactl", "list", "short", "sources"], run=run
            )
            source_count = (
                len([ln for ln in sources_out.splitlines() if ln.strip()])
                if ok_sources
                else 0
            )
            aec = "echo-cancel" in sources_out or "echo_cancel" in sources_out
            add(
                "audio",
                "ok",
                f"{server}; sources={source_count}; aec_source={'yes' if aec else 'no'}",
                "" if aec else "AEC not loaded; half-duplex remains default (A7 opt-in)",
            )

    # Assistant extras (A2 voice installed; others deferred)
    piper_bin = Path.home() / ".local/share/rei/tools/piper/venv/bin/piper"
    extras = {
        "sounddevice": _module_available("sounddevice"),
        "faster_whisper": _module_available("faster_whisper"),
        "piper_isolated": piper_bin.exists(),
        "PySide6": _module_available("PySide6"),
        "jeepney": _module_available("jeepney"),
        "keyring": _module_available("keyring"),
        "playwright": _module_available("playwright"),
    }
    installed = [name for name, present in extras.items() if present]
    missing_extras = [name for name, present in extras.items() if not present]
    add(
        "extras",
        "info",
        f"installed={', '.join(installed) or 'none'}; "
        f"not installed={', '.join(missing_extras) or 'none'}",
        "" if not missing_extras else "extras are optional and require approval (A2/A3)",
    )

    # Voice assets lock & offline enforcement check
    voice_lock = Path("docs/assistant/voice_assets.lock.json")
    if voice_lock.exists():
        try:
            from ..voice.models import verify_assets_report

            v_ok, v_issues, v_reports = verify_assets_report(voice_lock)
            if v_ok:
                upstream = sum(1 for i in v_reports if i["status"] == "upstream-verified")
                tofu = sum(1 for i in v_reports if i["status"] == "TOFU")
                add(
                    "voice_assets",
                    "ok",
                    f"all locked voice assets verified ({voice_lock}; "
                    f"{upstream} upstream-verified, {tofu} TOFU)",
                )
            else:
                add(
                    "voice_assets",
                    "warn",
                    f"voice asset issues: {'; '.join(v_issues[:4])}",
                    "run: rei-assistant models fetch <asset-id>",
                )
        except Exception as exc:  # noqa: BLE001 - doctor must not crash
            add("voice_assets", "warn", f"voice asset verify error: {exc}")
    else:
        add(
            "voice_assets",
            "info",
            "no voice_assets.lock.json present yet",
            "run: rei-assistant models fetch whisper-base whisper-small piper-kristin",
        )

    add(
        "piper_tool",
        "ok" if piper_bin.exists() else "info",
        f"isolated GPL tool binary: {piper_bin}" if piper_bin.exists() else "not installed",
        "" if piper_bin.exists() else "install piper-tts in ~/.local/share/rei/tools/piper/venv",
    )

    hf_offline = env_map.get("HF_HUB_OFFLINE", "")
    add(
        "offline_guard",
        "ok",
        f"local_files_only=True enforced in STT; HF_HUB_OFFLINE={hf_offline or '(set lazily)'}",
    )

    # Models and residency policy interface
    llm = config.llm
    residency = config.model_residency
    add(
        "models",
        "info",
        f"llm.provider={llm.provider} model={llm.model}; "
        f"residency interface defined (idle_unload_seconds="
        f"{residency.idle_unload_seconds:g}, keep_warm={residency.keep_warm}); "
        "no models required in A1",
        "model implementations arrive in A3 after explicit approval",
    )

    # Keyring / secrets
    keyring_ok = _module_available("keyring")
    secret_tool = which_fn("secret-tool")
    if keyring_ok:
        add("keyring", "ok", "python keyring module present")
    else:
        add(
            "keyring",
            "info",
            f"keyring module not installed; secret-tool={'present' if secret_tool else 'missing'}",
            "use environment variables or install the approved keyring extra",
        )

    # /dev/uinput access
    uinput = Path("/dev/uinput")
    if uinput.exists() and os.access(uinput, os.R_OK | os.W_OK):
        add("uinput", "ok", "/dev/uinput is readable/writable (not used in A1)")
    else:
        add(
            "uinput",
            "info",
            "/dev/uinput not accessible",
            "only needed for synthetic input helpers in A4/A7",
        )

    # AT-SPI bus and system-python helper availability
    atspi_bus = env_map.get("AT_SPI_BUS_ADDRESS") or env_map.get(
        "DBUS_SESSION_BUS_ADDRESS", ""
    )
    system_python = Path("/usr/bin/python3")
    helper = "system python helper unavailable"
    if system_python.exists():
        ok, out = _run_safe(
            [
                str(system_python),
                "-c",
                (
                    "import gi; gi.require_version('Atspi','2.0'); "
                    "from gi.repository import Atspi; print('gi+Atspi ok')"
                ),
            ],
            run=run,
        )
        helper = out[:120] if ok else "system python lacks gi/Atspi"
    if atspi_bus:
        add(
            "atspi",
            "info",
            f"bus={'present' if atspi_bus else 'missing'}; {helper}",
            "AT-SPI runs out-of-process via system Python in A4 (not the venv)",
        )
    else:
        add(
            "atspi",
            "info",
            f"bus=missing; {helper}",
            "AT-SPI helper is deferred to A4",
        )

    # Desktop / sandbox tools
    tools = [
        "niri",
        "grim",
        "slurp",
        "playerctl",
        "wl-paste",
        "bwrap",
        "gio",
        "gtk-launch",
    ]
    present = [tool for tool in tools if which_fn(tool)]
    absent = [tool for tool in tools if tool not in present]
    add(
        "desktop_tools",
        "info",
        f"present={', '.join(present) or 'none'}; missing={', '.join(absent) or 'none'}",
        "desktop adapters arrive in A4",
    )

    # Memory DB and audit log
    memory_path = paths.memory_db_path
    if not memory_path.exists():
        add(
            "memory",
            "info",
            f"memory DB not created yet ({memory_path})",
            "created on first daemon start or memory command",
        )
    else:
        mode = memory_path.stat().st_mode & 0o777
        if mode & 0o077:
            add(
                "memory",
                "warn",
                f"memory DB mode {oct(mode)} is too open",
                "chmod 600 the memory database",
            )
        else:
            add("memory", "ok", f"{memory_path} (mode 600)")

    audit_path = paths.audit_log_path
    if not audit_path.exists():
        add(
            "audit",
            "info",
            f"audit log not created yet ({audit_path})",
            "created on first tool decision or daemon start",
        )
    else:
        mode = audit_path.stat().st_mode & 0o777
        status = "ok"
        detail = f"{audit_path} (mode {oct(mode)})"
        fix = ""
        if mode & 0o077:
            status = "warn"
            detail += " permissions too open"
            fix = "chmod 600 the audit log"
        try:
            from ..audit.log import AuditLog

            chain = AuditLog(audit_path).verify()
            if not chain.ok:
                status = "fail"
                detail += (
                    f"; chain broken at entry {chain.first_bad_index}: {chain.reason}"
                )
                fix = "tampering detected; preserve the log and investigate"
            else:
                detail += f"; chain OK ({chain.count} entries)"
        except Exception as exc:  # noqa: BLE001 - doctor must not crash
            status = "warn"
            detail += f"; verify failed: {exc}"
        add("audit", status, detail, fix)

    if clock_now is None:
        import time

        clock_now = time.time()
    return DoctorReport(
        checks=checks,
        ram_available_mb=available_mb,
        min_available_ram_mb=threshold,
        generated_at=clock_now,
    )
