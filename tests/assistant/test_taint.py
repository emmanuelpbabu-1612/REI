"""Acceptance 3 (taint part): provenance tracking and escalation."""

from __future__ import annotations

from rei.assistant.policy.taint import (
    UNTRUSTED,
    Provenance,
    derive_argument_taint,
    escalate,
    is_tainted,
    merge_taint,
)
from rei.assistant.policy.tiers import RiskTier


def test_provenance_values_and_untrusted_classification() -> None:
    expected = {
        "user_speech",
        "user_typed",
        "untrusted_web",
        "untrusted_file",
        "untrusted_ocr",
        "untrusted_clipboard",
        "untrusted_tool_output",
        "memory_approved",
    }
    assert {item.value for item in Provenance} == expected
    assert is_tainted({Provenance.UNTRUSTED_WEB})
    assert is_tainted({Provenance.USER_TYPED, Provenance.UNTRUSTED_FILE})
    assert not is_tainted({Provenance.USER_TYPED, Provenance.USER_SPEECH})
    assert not is_tainted({Provenance.MEMORY_APPROVED})
    assert not is_tainted(set())
    assert f"{Provenance.UNTRUSTED_TOOL_OUTPUT}" in {str(p) for p in UNTRUSTED}


def test_escalate_table_and_cap() -> None:
    assert escalate(RiskTier.T0, {Provenance.USER_TYPED}) is RiskTier.T0
    assert escalate(RiskTier.T1, {Provenance.USER_TYPED}) is RiskTier.T1
    assert escalate(RiskTier.T0, {Provenance.UNTRUSTED_OCR}) is RiskTier.T1
    assert escalate(RiskTier.T1, {Provenance.UNTRUSTED_FILE}) is RiskTier.T2
    assert escalate(RiskTier.T2, {Provenance.UNTRUSTED_WEB}) is RiskTier.T3
    assert escalate(RiskTier.T3, {Provenance.UNTRUSTED_WEB}) is RiskTier.T3


def test_merge_and_argument_taint_mapping() -> None:
    merged = merge_taint(
        {Provenance.USER_TYPED},
        {Provenance.UNTRUSTED_FILE},
    )
    assert merged == frozenset({Provenance.USER_TYPED, Provenance.UNTRUSTED_FILE})
    args = {"path": "notes/a.txt", "content": "hello"}
    taint_map = {
        "path": [Provenance.USER_TYPED],
        "content": [Provenance.UNTRUSTED_FILE],
    }
    taint = derive_argument_taint(args, taint_map)
    assert Provenance.UNTRUSTED_FILE in taint
    assert is_tainted(taint)
    taint_only_for_missing_field = derive_argument_taint(
        {"other": "x"},
        {"content": [Provenance.UNTRUSTED_FILE]},
        default={Provenance.USER_TYPED},
    )
    assert taint_only_for_missing_field == frozenset({Provenance.USER_TYPED})
