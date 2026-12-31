"""XDG path resolution for the assistant."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


def ensure_private_dir(path: Path | str, mode: int = 0o700) -> Path:
    """Create an assistant-owned directory and enforce private permissions on it.

    Only the leaf directory is chmod-ed; parent directories (such as
    ``~/.local/share``) belong to the user/XDG layout and are not modified.
    """
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    os.chmod(directory, mode)
    return directory


@dataclass(frozen=True)
class XdgPaths:
    config_dir: Path
    data_dir: Path
    cache_dir: Path
    state_dir: Path
    runtime_dir: Path

    @classmethod
    def resolve(
        cls,
        env: Mapping[str, str] | None = None,
        home: str | Path | None = None,
    ) -> XdgPaths:
        env = os.environ if env is None else env
        home_path = Path(home) if home is not None else Path(env.get("HOME", "~"))
        home_path = home_path.expanduser()

        def base(var: str, default: Path) -> Path:
            value = env.get(var)
            return Path(value).expanduser() if value else default

        config_home = base("XDG_CONFIG_HOME", home_path / ".config")
        data_home = base("XDG_DATA_HOME", home_path / ".local" / "share")
        cache_home = base("XDG_CACHE_HOME", home_path / ".cache")
        state_home = base("XDG_STATE_HOME", home_path / ".local" / "state")
        runtime_base = base("XDG_RUNTIME_DIR", state_home / "runtime")
        return cls(
            config_dir=config_home / "rei",
            data_dir=data_home / "rei",
            cache_dir=cache_home / "rei",
            state_dir=state_home / "rei",
            runtime_dir=runtime_base / "rei-assistant",
        )

    def ensure_dirs(self, mode: int = 0o700) -> None:
        for directory in (
            self.config_dir,
            self.data_dir,
            self.cache_dir,
            self.state_dir,
            self.runtime_dir,
        ):
            ensure_private_dir(directory, mode)

    @property
    def config_file(self) -> Path:
        return self.config_dir / "assistant.toml"

    @property
    def audit_log_path(self) -> Path:
        return self.state_dir / "audit.jsonl"

    @property
    def memory_db_path(self) -> Path:
        return self.data_dir / "memory.db"

    @property
    def socket_path(self) -> Path:
        return self.runtime_dir / "assistant.sock"
