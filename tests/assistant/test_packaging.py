"""Acceptance 11: packaging metadata and unchanged existing CLI."""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_pyproject_has_assistant_script_and_markers() -> None:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["scripts"]["rei-assistant"] == "rei.assistant.cli:main"
    markers = data["tool"]["pytest"]["ini_options"]["markers"]
    joined = "\n".join(markers)
    for marker in ("hardware:", "realmodel:", "ui:"):
        assert marker in joined
    # A1 introduces no new runtime dependencies.
    assert data["project"]["dependencies"] == [
        "numpy>=2.0",
        "scipy>=1.14",
        "soundfile>=0.13",
        "webrtcvad-wheels>=2.0.14.post1",
    ]


def test_existing_rei_cli_and_core_imports_unchanged() -> None:
    from rei import assistant, cli

    assert hasattr(cli, "main") or hasattr(cli, "build_parser")
    assert assistant.__version__


def test_rei_imported_from_this_repository_root() -> None:
    import rei
    import rei.assistant

    rei_path = Path(rei.__file__).resolve()
    assistant_path = Path(rei.assistant.__file__).resolve()
    assert rei_path.is_relative_to(ROOT), f"rei imported from outside repo: {rei_path}"
    assert assistant_path.is_relative_to(ROOT), (
        f"rei.assistant imported from outside repo: {assistant_path}"
    )


def test_import_assistant_does_not_pull_heavy_modules() -> None:
    import subprocess
    import sys

    code = (
        "import sys; import rei.assistant; import rei.assistant.cli; "
        "heavy = [m for m in ('numpy','scipy','soundfile','webrtcvad',"
        "'faster_whisper','sounddevice','PySide6','torch','onnxruntime') "
        "if m in sys.modules]; print(','.join(heavy))"
    )
    env = {
        "PYTHONPATH": str(ROOT / "src"),
        "PATH": "/usr/bin:/bin",
    }
    completed = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == ""
