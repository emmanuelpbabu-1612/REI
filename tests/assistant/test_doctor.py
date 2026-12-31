"""Acceptance 10: doctor capability report and RAM threshold warning."""

from __future__ import annotations

import subprocess
from pathlib import Path

from rei.assistant.config.schema import AssistantConfig, DoctorConfig
from rei.assistant.core.residency import (
    ModelResidencyPolicy,
    ModelUse,
    ResidencyDecision,
)
from rei.assistant.observability.doctor import (
    CheckResult,
    run_doctor,
)


def _fake_proc(tmp_path: Path, available_mb: float) -> Path:
    proc = tmp_path / "proc"
    proc.mkdir(exist_ok=True)
    (proc / "meminfo").write_text(
        f"MemTotal: 16000000 kB\nMemFree: 100000 kB\n"
        f"MemAvailable: {int(available_mb * 1024)} kB\n",
        encoding="utf-8",
    )
    return proc


def _env(tmp_path: Path) -> dict[str, str]:
    root = tmp_path / "xdg"
    return {
        "HOME": str(root / "home"),
        "XDG_CONFIG_HOME": str(root / "config"),
        "XDG_DATA_HOME": str(root / "data"),
        "XDG_CACHE_HOME": str(root / "cache"),
        "XDG_STATE_HOME": str(root / "state"),
        "XDG_RUNTIME_DIR": str(root / "run"),
        "XDG_SESSION_TYPE": "wayland",
        "XDG_CURRENT_DESKTOP": "Niri",
        "WAYLAND_DISPLAY": "wayland-1",
        "NIRI_SOCKET": "/run/user/1000/niri.sock",
    }


def _fake_run(argv: list[str], **kwargs):
    del kwargs
    if argv[:2] == ["pactl", "info"]:
        return subprocess.CompletedProcess(
            argv, 0, "Server Name: PulseAudio (on PipeWire 1.0)\n", ""
        )
    if argv[:3] == ["pactl", "list", "short"]:
        return subprocess.CompletedProcess(
            argv,
            0,
            "0\talsa_output.pci\tmodule\tfloat32le 2ch\necho-cancel-source\talsa_input\tmodule\ts16le\n",
            "",
        )
    if argv and argv[0] == "/usr/bin/python3":
        return subprocess.CompletedProcess(argv, 0, "gi+Atspi ok\n", "")
    return subprocess.CompletedProcess(argv, 1, "", "not found")


def test_doctor_report_sections_and_ram_ok(
    tmp_path: Path, monkeypatch
) -> None:
    # Keep optional module checks deterministic.
    monkeypatch.setattr(
        "rei.assistant.observability.doctor._module_available",
        lambda name: name in {"keyring"},
    )
    env = _env(tmp_path)
    which = lambda name: "/usr/bin/pactl" if name == "pactl" else None
    report = run_doctor(
        AssistantConfig(),
        env=env,
        proc=_fake_proc(tmp_path, 4096.0),
        which=which,
        run=_fake_run,
        clock_now=123.0,
    )
    names = {check.name for check in report.checks}
    assert {
        "python",
        "config",
        "xdg",
        "network",
        "ram",
        "session",
        "audio",
        "extras",
        "models",
        "keyring",
        "uinput",
        "atspi",
        "desktop_tools",
        "memory",
        "audit",
    } <= names
    assert report.ok is True
    assert report.generated_at == 123.0
    assert report.ram_available_mb == 4096.0
    assert report.min_available_ram_mb == 1024
    ram = report.get("ram")
    assert ram is not None and ram.status == "ok"
    audio = report.get("audio")
    assert audio is not None and "aec_source=yes" in audio.detail
    session = report.get("session")
    assert session is not None and session.status == "ok"
    models = report.get("models")
    assert models is not None
    assert "residency interface defined" in models.detail
    assert "idle_unload_seconds=600" in models.detail
    extras = report.get("extras")
    assert extras is not None and "keyring" in extras.detail
    rendered = report.render()
    assert "REI Assistant Doctor" in rendered
    assert "RAM available: 4096.0 MiB (threshold 1024 MiB)" in rendered
    assert "Result: OK" in rendered
    data = report.to_dict()
    assert data["ok"] is True
    assert data["ram_available_mb"] == 4096.0
    assert isinstance(report.get("atspi"), CheckResult)


def test_doctor_ram_threshold_warns(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        "rei.assistant.observability.doctor._module_available", lambda name: False
    )
    config = AssistantConfig(doctor=DoctorConfig(min_available_ram_mb=2048))
    report = run_doctor(
        config,
        env=_env(tmp_path),
        proc=_fake_proc(tmp_path, 512.0),
        which=lambda name: None,
        run=_fake_run,
    )
    ram = report.get("ram")
    assert ram is not None
    assert ram.status == "warn"
    assert "below threshold 2048" in ram.detail
    assert ram.fix
    # Threshold warning does not make overall report fail.
    assert report.ok is True
    assert "WARN" in report.render()


def test_doctor_missing_proc_and_commands_do_not_crash(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(
        "rei.assistant.observability.doctor._module_available", lambda name: False
    )
    env = {
        **_env(tmp_path),
        "XDG_SESSION_TYPE": "",
    }
    report = run_doctor(
        AssistantConfig(),
        env=env,
        proc=tmp_path / "no-proc",
        which=lambda name: None,
        run=_fake_run,
    )
    assert report.ram_available_mb is None
    ram = report.get("ram")
    assert ram is not None and ram.status == "warn"
    assert "MemAvailable" in ram.detail
    session = report.get("session")
    assert session is not None and session.status == "warn"
    audio = report.get("audio")
    assert audio is not None and audio.status == "info"
    assert audio.fix
    assert report.ok is True


def test_doctor_audio_failure_reports_fix(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        "rei.assistant.observability.doctor._module_available", lambda name: False
    )

    def failing_run(argv, **kwargs):
        del kwargs
        return subprocess.CompletedProcess(argv, 1, "", "connection refused")

    report = run_doctor(
        AssistantConfig(),
        env=_env(tmp_path),
        proc=_fake_proc(tmp_path, 2048.0),
        which=lambda name: "/usr/bin/pactl" if name == "pactl" else None,
        run=failing_run,
    )
    audio = report.get("audio")
    assert audio is not None and audio.status == "warn"
    assert "failed" in audio.detail
    assert audio.fix


def test_doctor_network_open_warn_and_missing_dirs_warn(tmp_path: Path) -> None:
    config = AssistantConfig()
    from dataclasses import replace

    from rei.assistant.config.schema import NetworkConfig
    from rei.assistant.core.network import NetworkMode

    config = replace(config, network=NetworkConfig(mode=NetworkMode.OPEN))
    report = run_doctor(
        config,
        env=_env(tmp_path),
        proc=_fake_proc(tmp_path, 2048.0),
        which=lambda name: None,
        run=_fake_run,
    )
    network = report.get("network")
    assert network is not None and network.status == "warn"
    xdg = report.get("xdg")
    assert xdg is not None and xdg.status == "warn"
    assert "missing directories" in xdg.detail


def test_doctor_existing_audit_and_bad_chain(tmp_path: Path) -> None:
    from rei.assistant.audit.log import AuditEvent, AuditLog
    from rei.assistant.config.paths import XdgPaths

    env = _env(tmp_path)
    paths = XdgPaths.resolve(env)
    paths.ensure_dirs()
    log = AuditLog(paths.audit_log_path)
    log.append(AuditEvent(trace_id="t", tool="demo"))
    report = run_doctor(
        AssistantConfig(),
        env=env,
        proc=_fake_proc(tmp_path, 2048.0),
        which=lambda name: None,
        run=_fake_run,
    )
    assert report.get("audit").status == "ok"
    text = paths.audit_log_path.read_text(encoding="utf-8")
    paths.audit_log_path.write_text(text.replace("demo", "evil"), encoding="utf-8")
    report = run_doctor(
        AssistantConfig(),
        env=env,
        proc=_fake_proc(tmp_path, 2048.0),
        which=lambda name: None,
        run=_fake_run,
    )
    audit = report.get("audit")
    assert audit.status == "fail"
    assert "chain broken" in audit.detail
    assert report.ok is False


def test_model_residency_interface_is_defined() -> None:
    use = ModelUse(provider="fake", model="fake", kind="llm", at=10.0)
    decision = ResidencyDecision(allowed=True, unload=("stt",), reason="idle")
    assert use.kind == "llm"
    assert decision.allowed and decision.unload == ("stt",)
    for method in ("on_request", "on_complete", "should_unload", "keep_warm"):
        assert hasattr(ModelResidencyPolicy, method)
