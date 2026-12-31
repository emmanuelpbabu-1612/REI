"""Acceptance 1: import boundaries and stdlib-only assistant runtime."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "rei"
TESTS = ROOT / "tests"
ASSISTANT = SRC / "assistant"


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.level:
                # Relative imports stay inside the current package.
                found.add("." * node.level + node.module)
            else:
                found.add(node.module)
    return found


def _all_modules(modules: set[str]) -> set[str]:
    expanded: set[str] = set()
    for name in modules:
        if name.startswith("."):
            expanded.add(name)
            continue
        parts = name.split(".")
        for index in range(1, len(parts) + 1):
            expanded.add(".".join(parts[:index]))
    return expanded


def test_existing_rei_never_imports_assistant() -> None:
    offenders: list[str] = []
    for path in SRC.rglob("*.py"):
        if ASSISTANT in path.parents:
            continue
        modules = _all_modules(_imported_modules(path))
        if "rei.assistant" in modules:
            offenders.append(str(path.relative_to(ROOT)))
    assert offenders == []


def test_existing_tests_never_import_assistant() -> None:
    offenders: list[str] = []
    for path in TESTS.rglob("*.py"):
        if (TESTS / "assistant") in path.parents:
            continue
        modules = _all_modules(_imported_modules(path))
        if "rei.assistant" in modules:
            offenders.append(str(path.relative_to(ROOT)))
    assert offenders == []


def test_assistant_never_imports_rei_evaluation_or_old_pipeline() -> None:
    offenders: list[str] = []
    for path in ASSISTANT.rglob("*.py"):
        modules = _all_modules(_imported_modules(path))
        for module in modules:
            if module in {"rei.evaluation", "rei.pipeline", "rei.cli"} or module.startswith(
                ("rei.evaluation.", "rei.pipeline.")
            ):
                offenders.append(f"{path.relative_to(ROOT)}: {module}")
    assert offenders == []


def test_assistant_runtime_uses_stdlib_only() -> None:
    allowed = set(sys.stdlib_module_names) | {"rei", "keyring", "numpy", "scipy", "soundfile"}
    offenders: list[str] = []
    for path in ASSISTANT.rglob("*.py"):
        # Voice adapters lazily import optional approved deps inside methods.
        if (ASSISTANT / "voice") in path.parents:
            continue
        for module in _imported_modules(path):
            if module.startswith("."):
                continue
            top = module.split(".")[0]
            if top not in allowed:
                offenders.append(f"{path.relative_to(ROOT)}: {module}")
    assert offenders == []


def test_no_piper_import_anywhere_in_rei() -> None:
    """GPL isolation: piper must only ever run across a subprocess boundary."""
    offenders: list[str] = []
    for path in SRC.rglob("*.py"):
        modules = _all_modules(_imported_modules(path))
        if "piper" in modules:
            offenders.append(str(path.relative_to(ROOT)))
    assert offenders == []
