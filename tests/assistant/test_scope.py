"""Acceptance 3 (scope part): path scope, traversal, symlinks, deny list."""

from __future__ import annotations

from pathlib import Path

import pytest

from rei.assistant.policy.scope import (
    DeniedPath,
    PathEscape,
    ScopeError,
    check_domain,
    check_scope,
    is_within,
    resolve_scoped_path,
)


def test_relative_and_absolute_paths_within_root(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    file = root / "notes" / "a.txt"
    file.parent.mkdir()
    file.write_text("ok", encoding="utf-8")
    assert resolve_scoped_path("notes/a.txt", [root]) == file.resolve()
    assert resolve_scoped_path(file, [root]) == file.resolve()
    assert is_within(file.resolve(), [root.resolve()])
    assert check_scope(["notes/a.txt"], [root]) == [file.resolve()]


def test_traversal_and_absolute_outside_are_rejected(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    other = tmp_path / "other"
    root.mkdir()
    other.mkdir()
    outside = other / "secret.txt"
    outside.write_text("no", encoding="utf-8")
    with pytest.raises(PathEscape):
        resolve_scoped_path("../other/secret.txt", [root])
    with pytest.raises(PathEscape):
        resolve_scoped_path(outside, [root])
    with pytest.raises(PathEscape):
        resolve_scoped_path("notes/a.txt", [])
    with pytest.raises(ScopeError):
        resolve_scoped_path("/etc/passwd", [root])


def test_symlink_escape_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    outside = tmp_path / "outside.txt"
    root.mkdir()
    outside.write_text("secret", encoding="utf-8")
    link = root / "link.txt"
    link.symlink_to(outside)
    with pytest.raises(PathEscape):
        resolve_scoped_path("link.txt", [root])
    nested = root / "dir"
    nested.mkdir()
    dir_link = nested / "escape"
    dir_link.symlink_to(outside.parent)
    with pytest.raises(PathEscape):
        resolve_scoped_path("dir/escape/outside.txt", [root])


def test_symlink_within_root_is_allowed(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    target = root / "real.txt"
    target.write_text("ok", encoding="utf-8")
    link = root / "alias.txt"
    link.symlink_to(target)
    assert resolve_scoped_path("alias.txt", [root]) == target.resolve()


@pytest.mark.parametrize(
    "relative",
    [
        ".ssh/id_rsa",
        "home/.ssh/config",
        ".env",
        "sub/.env.local",
        ".aws/credentials",
        ".gnupg/secring",
        ".config/google-chrome/Default/Cookies",
        ".config/chromium/Default/Login Data",
        ".local/share/passwords/db",
        "token.json",
        "credentials.json",
        ".netrc",
    ],
)
def test_deny_listed_paths_are_rejected_even_inside_root(
    tmp_path: Path, relative: str
) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    with pytest.raises(DeniedPath):
        resolve_scoped_path(relative, [root])


def test_custom_deny_pattern_and_lexical_check(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    nested = root / "private"
    nested.mkdir()
    with pytest.raises(DeniedPath):
        resolve_scoped_path("private/file.txt", [root], denied_patterns=("private",))
    # A symlink outside to a denied location is still rejected.
    outside = tmp_path / ".env"
    outside.write_text("TOKEN=x", encoding="utf-8")
    link = root / "innocent.txt"
    link.symlink_to(outside)
    with pytest.raises(DeniedPath):
        resolve_scoped_path("innocent.txt", [root])


def test_domain_matching() -> None:
    assert check_domain("api.example.com", ["example.com"])
    assert check_domain("example.com", ["EXAMPLE.COM."])
    assert check_domain("sub.deep.example.com", ["example.com"])
    assert not check_domain("evil-example.com", ["example.com"])
    assert not check_domain("example.com.evil.test", ["example.com"])
    assert not check_domain(None, ["example.com"])
    assert not check_domain("api.example.com", [])
    assert not check_domain("api.example.com", [""])
