"""Render (never install) a hardened systemd user unit for the daemon."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path.home() / "Projects" / "REI-assistant"


def render_user_unit(
    *,
    repo_root: Path = REPO_ROOT,
    workspace: Path | None = None,
) -> str:
    """Return a systemd --user unit for ``rei-assistant daemon``.

    This function only formats text; it never writes unit files or calls
    systemctl. Hardening options are the audited baseline: NoNewPrivileges,
    PrivateTmp, ProtectSystem=strict with explicit ReadWritePaths, and
    UMask=0077. Assistant-owned directories must exist before start (for
    example via ``rei-assistant doctor --fix-permissions``) because
    ProtectSystem=strict makes the rest of the filesystem read-only.
    """
    root = Path(repo_root)
    ws = root if workspace is None else Path(workspace)
    executable = root / ".venv" / "bin" / "rei-assistant"

    return "\n".join(
        [
            "[Unit]",
            "Description=REI Assistant local daemon",
            "After=graphical-session.target pipewire.service",
            "Wants=pipewire.service",
            "",
            "[Service]",
            "Type=simple",
            f"WorkingDirectory={root}",
            f"ExecStart={executable} daemon --workspace {ws}",
            "Restart=on-failure",
            "RestartSec=3",
            "TimeoutStopSec=10",
            "",
            "# Hardening (only assistant-owned paths are writable).",
            "UMask=0077",
            "NoNewPrivileges=yes",
            "PrivateTmp=yes",
            "ProtectSystem=strict",
            "ReadWritePaths=%h/.local/share/rei",
            "ReadWritePaths=%h/.local/state/rei",
            "ReadWritePaths=%h/.cache/rei",
            "ReadWritePaths=%t/rei-assistant",
            "# Add a workspace root here (one path per ReadWritePaths= line) if",
            "# write-capable workspace tools are enabled for the daemon.",
            "",
            "[Install]",
            "WantedBy=default.target",
            "",
        ]
    )
