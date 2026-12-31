"""Secret detection and redaction for memory, logs and audit records."""

from __future__ import annotations

import math
import re
from collections import Counter

_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private_key",
        re.compile(
            r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY-----"
            r"[\s\S]*?-----END (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY-----"
        ),
    ),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    (
        "bearer",
        re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{16,}", re.IGNORECASE),
    ),
    (
        "assignment",
        re.compile(
            r"(?i)\b(?:password|passwd|pwd|secret|api[_-]?key|access[_-]?token"
            r"|auth[_-]?token|token)\s*[:=]\s*[\"']?([^\s\"',;]{4,})"
        ),
    ),
)
_HIGH_ENTROPY_RE = re.compile(r"[A-Za-z0-9+/=_-]{32,}")
_SENSITIVE_KEY_RE = re.compile(
    r"(?i)(?:^|[_-])(?:password|passwd|pwd|secret|token|api[_-]?key|"
    r"authorization|credentials?)(?:$|[_-])|^(?:password|passwd|pwd|secret|"
    r"token|api[_-]?key|authorization|credentials?)$"
)
_REDACTED = "[REDACTED]"


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum(
        (count / length) * math.log2(count / length) for count in counts.values()
    )


class SecretDetector:
    """Pattern and entropy based detector for credentials."""

    def __init__(self, entropy_threshold: float = 4.2, min_length: int = 32) -> None:
        self.entropy_threshold = entropy_threshold
        self.min_length = min_length

    def _looks_high_entropy(self, token: str) -> bool:
        if len(token) < self.min_length:
            return False
        # Filesystem paths (e.g. /tmp/pytest-.../workspace) are not secrets.
        if token.startswith(("/", "~")) or token.count("/") >= 2:
            return False
        if not any(ch.isdigit() for ch in token) or not any(
            ch.isalpha() for ch in token
        ):
            return False
        return _shannon_entropy(token) >= self.entropy_threshold

    def iter_secret_spans(self, text: str) -> list[tuple[int, int]]:
        spans: list[tuple[int, int]] = []
        for _, pattern in _PATTERNS:
            for match in pattern.finditer(text):
                start, end = match.span()
                if pattern.groups:
                    start, end = match.span(1)
                spans.append((start, end))
        for match in _HIGH_ENTROPY_RE.finditer(text):
            token = match.group(0)
            if self._looks_high_entropy(token):
                spans.append(match.span())
        spans.sort()
        merged: list[tuple[int, int]] = []
        for start, end in spans:
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        return merged

    def contains_secret(self, text: str) -> bool:
        return bool(self.iter_secret_spans(text))

    def redact(self, text: str) -> str:
        if not text:
            return text
        spans = self.iter_secret_spans(text)
        if not spans:
            return text
        parts: list[str] = []
        cursor = 0
        for start, end in spans:
            parts.append(text[cursor:start])
            parts.append(_REDACTED)
            cursor = end
        parts.append(text[cursor:])
        return "".join(parts)

    def redact_value(self, value: object) -> object:
        if isinstance(value, str):
            return self.redact(value)
        if isinstance(value, list):
            return [self.redact_value(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self.redact_value(item) for item in value)
        if isinstance(value, dict):
            redacted: dict[object, object] = {}
            for key, item in value.items():
                redacted_key = self.redact(str(key)) if isinstance(key, str) else key
                if isinstance(key, str) and _SENSITIVE_KEY_RE.search(key):
                    redacted[redacted_key] = _REDACTED
                else:
                    redacted[redacted_key] = self.redact_value(item)
            return redacted
        return value
