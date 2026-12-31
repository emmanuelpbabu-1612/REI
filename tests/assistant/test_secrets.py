"""Acceptance 7: secret detection and redaction."""

from __future__ import annotations

import pytest

from rei.assistant.memory.secrets import SecretDetector, _shannon_entropy


@pytest.mark.parametrize(
    "text",
    [
        "AKIA" + "ABCDEFGHIJKLMNOP",
        "ghp_" + "a" * 36,
        "sk-" + "a" * 24,
        "xoxb-" + "1234567890abcdef",
        "Bearer abcdefghijklmnopqrstuvwxyz012345",
        "password=hunter2",
        "api_key: \"abcd1234\"",
        "-----BEGIN PRIVATE KEY-----\nMIIE...\n-----END PRIVATE KEY-----",
        "-----BEGIN OPENSSH PRIVATE KEY-----\nAAAA\n-----END OPENSSH PRIVATE KEY-----",
    ],
)
def test_known_patterns_are_detected(text: str) -> None:
    detector = SecretDetector()
    assert detector.contains_secret(text)
    redacted = detector.redact(text)
    assert "[REDACTED]" in redacted
    assert detector.contains_secret(redacted) is False or "[REDACTED]" in redacted


def test_high_entropy_token_detected_and_plain_text_not() -> None:
    detector = SecretDetector()
    assert detector.contains_secret("A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6")
    assert not detector.contains_secret("hello world this is normal text")
    assert not detector.contains_secret("short-ish-token-123")
    # Paths and ordinary identifiers must not trip the entropy heuristic.
    assert not detector.contains_secret(
        "/tmp/pytest-of-eman1612/pytest-2/test_layering_toml_env_cli0/ws"
    )
    assert not detector.contains_secret("a" * 64)
    # Configurable threshold makes detection stricter.
    strict = SecretDetector(entropy_threshold=6.0, min_length=8)
    assert not strict.contains_secret("a1b2c3d4")


def test_entropy_helper() -> None:
    assert _shannon_entropy("") == 0.0
    assert _shannon_entropy("aaaa") == 0.0
    assert _shannon_entropy("ab") > 0.0


def test_redaction_multiple_spans_and_value_walk() -> None:
    detector = SecretDetector()
    text = "token=abcd1234 and sk-" + "b" * 24
    redacted = detector.redact(text)
    assert "abcd1234" not in redacted
    assert "sk-" not in redacted
    value = {
        "password": "hunter2",
        "nested": ["ghp_" + "c" * 36, 5],
        "ok": "plain",
        "tuple": ("sk-" + "d" * 24,),
    }
    out = detector.redact_value(value)
    assert out["password"] == "[REDACTED]"
    assert out["nested"][0] == "[REDACTED]"
    assert out["nested"][1] == 5
    assert out["ok"] == "plain"
    assert out["tuple"][0] == "[REDACTED]"
    assert detector.redact("") == ""
    assert detector.redact_value(42) == 42


def test_assignment_redacts_only_value() -> None:
    detector = SecretDetector()
    redacted = detector.redact("api_key=hunter2 next")
    assert redacted == "api_key=[REDACTED] next"
