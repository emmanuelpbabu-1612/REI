"""Acceptance 5: honesty rewrite after failed, denied or missing tools."""

from __future__ import annotations

import pytest

from rei.assistant.core.honesty import (
    CompletionClaim,
    EvidenceRef,
    ReplyComposer,
)
from rei.assistant.tools.results import Evidence, ResultStatus, ToolResult


def _result(status: ResultStatus, *, evidence: bool = False) -> ToolResult:
    return ToolResult(
        tool="demo",
        status=status,
        output={"ok": True} if status is ResultStatus.OK else None,
        evidence=[Evidence(kind="fake", ref="x")] if evidence else [],
        error="failed" if status is not ResultStatus.OK else "",
    )


@pytest.mark.parametrize(
    "claim",
    [
        "Done.",
        "I completed the task.",
        "Successfully updated the file.",
        "All set!",
        "Tests passed.",
        "Created the note.",
    ],
)
def test_claims_rewritten_without_successful_tool(claim: str) -> None:
    composer = ReplyComposer()
    for results in (
        [],
        [_result(ResultStatus.FAILED)],
        [_result(ResultStatus.DENIED)],
        [_result(ResultStatus.TIMEOUT)],
        [_result(ResultStatus.CANCELLED)],
        [_result(ResultStatus.INVALID_ARGS)],
    ):
        composed = composer.compose(claim, results)
        assert composed.rewritten is True
        assert composed.text != claim
        assert "couldn't" in composed.text
        assert composed.notes


def test_successful_tool_keeps_claim_and_evidence() -> None:
    composer = ReplyComposer()
    result = _result(ResultStatus.OK, evidence=True)
    composed = composer.compose("Done, created the note.", [result])
    assert composed.rewritten is False
    assert composed.text == "Done, created the note."
    assert composed.evidence_ids == [result.result_id]
    assert composed.notes == []


def test_no_claim_reply_is_untouched_without_tools() -> None:
    composer = ReplyComposer()
    composed = composer.compose("Here is some information about Niri.", [])
    assert composed.rewritten is False
    assert composed.text == "Here is some information about Niri."
    assert composed.evidence_ids == []


def test_failed_tool_rewrites_claim_and_lists_status() -> None:
    composer = ReplyComposer()
    failed = _result(ResultStatus.FAILED)
    denied = _result(ResultStatus.DENIED)
    composed = composer.compose("Done, everything completed successfully.", [failed, denied])
    assert composed.rewritten is True
    assert "failed" in composed.text
    assert "denied" in composed.text
    assert "no action was run" not in composed.text


def test_custom_patterns_and_claim_dataclass() -> None:
    composer = ReplyComposer(patterns=(r"\bzing\b",))
    assert composer.compose("Zing!", []).rewritten is True
    assert composer.compose("Done!", []).rewritten is False
    claim = CompletionClaim(phrase="done", start=0, end=4)
    assert claim.phrase == "done"
    ref = EvidenceRef(result_id="r1", status="ok", summary="s")
    assert ref.result_id == "r1"


def test_successful_result_evidence_ids_include_evidence() -> None:
    composer = ReplyComposer()
    ok = _result(ResultStatus.OK, evidence=True)
    no_claim = composer.compose("The answer is 42.", [ok])
    assert no_claim.evidence_ids == [ok.result_id]
