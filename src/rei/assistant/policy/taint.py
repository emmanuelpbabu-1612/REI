"""Provenance and taint tracking for untrusted content."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from enum import StrEnum
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .tiers import RiskTier


class Provenance(StrEnum):
    USER_SPEECH = "user_speech"
    USER_TYPED = "user_typed"
    UNTRUSTED_WEB = "untrusted_web"
    UNTRUSTED_FILE = "untrusted_file"
    UNTRUSTED_OCR = "untrusted_ocr"
    UNTRUSTED_CLIPBOARD = "untrusted_clipboard"
    UNTRUSTED_TOOL_OUTPUT = "untrusted_tool_output"
    MEMORY_APPROVED = "memory_approved"


UNTRUSTED: frozenset[Provenance] = frozenset(
    {
        Provenance.UNTRUSTED_WEB,
        Provenance.UNTRUSTED_FILE,
        Provenance.UNTRUSTED_OCR,
        Provenance.UNTRUSTED_CLIPBOARD,
        Provenance.UNTRUSTED_TOOL_OUTPUT,
    }
)

TaintSet = frozenset[Provenance]


def is_tainted(provenance: Iterable[Provenance]) -> bool:
    return any(item in UNTRUSTED for item in provenance)


def merge_taint(*sets: Iterable[Provenance]) -> TaintSet:
    merged: set[Provenance] = set()
    for item in sets:
        merged.update(item)
    return frozenset(merged)


def escalate(tier: RiskTier, provenance: Iterable[Provenance]) -> RiskTier:
    from .tiers import RiskTier as _RiskTier

    if not is_tainted(provenance):
        return _RiskTier(tier)
    return _RiskTier(min(int(tier) + 1, int(_RiskTier.T3)))


def derive_argument_taint(
    args: Mapping[str, Any],
    taint_map: Mapping[str, Iterable[Provenance]] | None = None,
    default: Iterable[Provenance] = (),
) -> TaintSet:
    """Collect provenance for every argument from a field-to-provenance map."""
    collected: set[Provenance] = set(default)
    if not taint_map:
        return frozenset(collected)
    for key in args:
        for provenance in taint_map.get(key, ()):  # type: ignore[arg-type]
            collected.add(provenance)
    return frozenset(collected)
