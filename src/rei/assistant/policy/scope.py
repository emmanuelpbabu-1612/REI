"""Path scope checks with symlink-escape and deny-list protection."""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable
from pathlib import Path

from ..config.schema import DEFAULT_DENY_PATHS


class ScopeError(PermissionError):
    """Base class for scope violations."""


class PathEscape(ScopeError):
    """Path resolves outside allowed workspace roots."""


class DeniedPath(ScopeError):
    """Path matches a deny-listed sensitive location."""


def _norm_segment(segment: str) -> str:
    """Normalize unicode, case, and trailing dots/spaces for deny-list matching."""
    norm = unicodedata.normalize("NFC", segment).lower()
    # Strip trailing dots (Windows/trick variants like ".env.") while preserving bare "."/".."
    if norm not in (".", ".."):
        norm = norm.rstrip(".")
    return norm


def _is_denied(path: Path, denied_patterns: Iterable[str]) -> bool:
    norm_parts = [_norm_segment(part) for part in path.parts]
    candidate = "/".join(p.strip("/") for p in norm_parts if p not in ("", "/"))
    for raw_pattern in denied_patterns:
        pattern = unicodedata.normalize("NFC", raw_pattern).strip().lower().strip("/")
        if not pattern:
            continue
        if "/" in pattern:
            pat_parts = [_norm_segment(p) for p in pattern.split("/") if p]
            pat_norm = "/".join(pat_parts)
            if candidate == pat_norm or candidate.endswith("/" + pat_norm):
                return True
            if ("/" + pat_norm + "/") in ("/" + candidate + "/"):
                return True
        else:
            pat_norm = _norm_segment(pattern)
            if pat_norm in norm_parts:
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
    path_str = str(path)
    if "\x00" in path_str:
        raise DeniedPath("path contains embedded NUL byte")
    if len(path_str) > 4096:
        raise PathEscape("path exceeds maximum allowed length")

    try:
        root_list = [Path(root).expanduser().resolve(strict=False) for root in roots]
    except (OSError, RuntimeError, ValueError) as exc:
        raise PathEscape(f"invalid workspace root: {exc}") from exc
    if not root_list:
        raise PathEscape("no workspace roots configured")

    try:
        raw = Path(path_str).expanduser()
        if not raw.is_absolute():
            raw = root_list[0] / raw
        resolved = raw.resolve(strict=False)
    except (OSError, RuntimeError, ValueError) as exc:
        raise PathEscape(f"path could not be safely resolved: {exc}") from exc

    # Check both the lexical path and the symlink-resolved path.
    for candidate in (raw, resolved):
        if _is_denied(candidate, denied_patterns):
            raise DeniedPath(f"path is deny-listed: {path}")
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
