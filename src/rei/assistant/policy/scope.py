"""Path scope checks with symlink-escape and deny-list protection."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from ..config.schema import DEFAULT_DENY_PATHS


class ScopeError(PermissionError):
    """Base class for scope violations."""


class PathEscape(ScopeError):
    """Path resolves outside allowed workspace roots."""


class DeniedPath(ScopeError):
    """Path matches a deny-listed sensitive location."""


def _is_denied(path: Path, denied_patterns: Iterable[str]) -> bool:
    candidate = path.as_posix().lower()
    parts = [part.lower() for part in path.parts]
    for raw_pattern in denied_patterns:
        pattern = raw_pattern.strip().lower().strip("/")
        if not pattern:
            continue
        if "/" in pattern:
            if candidate == pattern or candidate.endswith("/" + pattern):
                return True
            if ("/" + pattern + "/") in ("/" + candidate + "/"):
                return True
        elif pattern in parts:
            return True
    return False


def is_within(path: Path, roots: Iterable[Path]) -> bool:
    for root in roots:
        try:
            path.relative_to(root)
            return True
        except ValueError:
            continue
    return False


def resolve_scoped_path(
    path: str | Path,
    roots: Iterable[Path],
    denied_patterns: Iterable[str] = DEFAULT_DENY_PATHS,
) -> Path:
    """Resolve *path* and verify it is inside *roots* and not deny-listed."""
    root_list = [Path(root).expanduser().resolve(strict=False) for root in roots]
    if not root_list:
        raise PathEscape("no workspace roots configured")
    raw = Path(path).expanduser()
    if not raw.is_absolute():
        raw = root_list[0] / raw
    # Check both the lexical path and the symlink-resolved path.
    for candidate in (raw, raw.resolve(strict=False)):
        if _is_denied(candidate, denied_patterns):
            raise DeniedPath(f"path is deny-listed: {path}")
    resolved = raw.resolve(strict=False)
    if not is_within(resolved, root_list):
        raise PathEscape(f"path escapes workspace roots: {path}")
    return resolved


def check_scope(
    paths: Iterable[str | Path],
    roots: Iterable[Path],
    denied_patterns: Iterable[str] = DEFAULT_DENY_PATHS,
) -> list[Path]:
    return [
        resolve_scoped_path(path, roots, denied_patterns) for path in paths
    ]


def check_domain(domain: str | None, allowed_domains: Iterable[str]) -> bool:
    if not domain:
        return False
    domain_l = domain.strip().lower().rstrip(".")
    for allowed in allowed_domains:
        allowed_l = allowed.strip().lower().rstrip(".")
        if not allowed_l:
            continue
        if domain_l == allowed_l or domain_l.endswith("." + allowed_l):
            return True
    return False
