"""Honesty composer: completion claims require successful tool evidence."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ..tools.results import ResultStatus, ToolResult


@dataclass(frozen=True)
class EvidenceRef:
    result_id: str
    status: ResultStatus | str
    summary: str = ""


@dataclass(frozen=True)
class CompletionClaim:
    phrase: str
    start: int
    end: int


_DEFAULT_PATTERNS: tuple[str, ...] = (
    r"\bdone\b",
    r"\bcompleted\b",
    r"\bsuccess(?:fully)?\b",
    r"\b(?:created|saved|updated|deleted|removed|opened|sent|wrote|fixed)\b",
    r"\btests?\s+pass(?:ed)?\b",
    r"\ball set\b",
)


@dataclass
class ReplyComposer:
    patterns: tuple[str, ...] = field(default_factory=lambda: _DEFAULT_PATTERNS)

    def _detect_claims(self, text: str) -> list[CompletionClaim]:
        claims: list[CompletionClaim] = []
        for pattern in self.patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                claims.append(
                    CompletionClaim(
                        phrase=match.group(0),
                        start=match.start(),
                        end=match.end(),
                    )
                )
        claims.sort(key=lambda c: c.start)
        return claims

    @staticmethod
    def _coerce_result(result: ToolResult | Any) -> ToolResult | Any:
        return result

    def compose(
        self, llm_text: str, tool_results: list[ToolResult] | None = None
    ) -> ComposedReply:
        results = list(tool_results or [])
        claims = self._detect_claims(llm_text)
        successful = [r for r in results if r.status is ResultStatus.OK]
        evidence_ids = [
            r.result_id
            for r in results
            if getattr(r, "evidence", None) or r.status is ResultStatus.OK
        ]
        if not claims:
            return ComposedReply(
                text=llm_text,
                rewritten=False,
                evidence_ids=evidence_ids,
                notes=[],
            )
        if successful:
            # A successful result backs the completion claim.
            return ComposedReply(
                text=llm_text,
                rewritten=False,
                evidence_ids=evidence_ids,
                notes=[],
            )
        if results:
            failed_statuses = ", ".join(
                sorted({str(r.status.value) for r in results})
            )
            rewritten = (
                "I couldn't do that: the action did not complete successfully "
                f"({failed_statuses}). No success is claimed."
            )
            notes = ["completion claim had no successful tool result"]
        else:
            rewritten = (
                "I couldn't do that: no action was run, so I cannot claim it "
                "is complete."
            )
            notes = ["completion claim had no tool result"]
        return ComposedReply(
            text=rewritten,
            rewritten=True,
            evidence_ids=evidence_ids,
            notes=notes,
        )


@dataclass
class ComposedReply:
    text: str
    rewritten: bool = False
    evidence_ids: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
