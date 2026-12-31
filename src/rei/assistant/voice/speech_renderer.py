"""Speech renderer: strips markdown/code/tables and lints spoken persona style."""

from __future__ import annotations

import re

_CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$", re.MULTILINE)
_HEADER_RE = re.compile(r"^#{1,6}\s+", re.MULTILINE)
_BOLD_ITALIC_RE = re.compile(r"[*_~]+")
_PATH_RE = re.compile(r"(?:/[A-Za-z0-9._-]+){2,}")

_UNIT_MAP = {
    "ms": "milliseconds",
    "MiB": "mebibytes",
    "GiB": "gibibytes",
    "MB": "megabytes",
    "GB": "gigabytes",
    "kHz": "kilohertz",
    "Hz": "hertz",
    "dBFS": "decibels full scale",
}
_UNIT_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(" + "|".join(_UNIT_MAP.keys()) + r")\b"
)


def render_for_speech(text: str, *, max_chars: int = 320) -> str:
    """Convert markdown/technical reply text into natural, concise spoken prose."""
    had_code = bool(_CODE_BLOCK_RE.search(text))
    had_table = len(_TABLE_ROW_RE.findall(text)) >= 2

    out = _CODE_BLOCK_RE.sub(" (code omitted, details are on screen) ", text)
    if had_table:
        out = _TABLE_ROW_RE.sub("", out)
        out += " Table details are on screen."

    out = _MD_LINK_RE.sub(r"\1", out)
    out = _INLINE_CODE_RE.sub(r"\1", out)
    out = _HEADER_RE.sub("", out)
    out = _BOLD_ITALIC_RE.sub("", out)

    def _expand_path(m: re.Match[str]) -> str:
        name = m.group(0).rstrip("/").split("/")[-1]
        return f"file {name}"

    out = _PATH_RE.sub(_expand_path, out)
    out = _UNIT_RE.sub(lambda m: f"{m.group(1)} {_UNIT_MAP[m.group(2)]}", out)
    out = re.sub(r"\s+", " ", out).strip()

    if len(out) > max_chars:
        cut = out[:max_chars].rsplit(" ", 1)[0].rstrip(",;:")
        out = f"{cut}. Full details are on screen."
    elif had_code and "details are on screen" not in out:
        out += " Details are on screen."
    return out


def split_sentences(text: str) -> list[str]:
    """Split spoken text into short chunks so TTS plays the first sentence quickly."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p.strip()]
    return parts if parts else ([text.strip()] if text.strip() else [])


def lint_spoken_text(text: str) -> list[str]:
    """Return persona/safety style warnings for rendered spoken output."""
    issues: list[str] = []
    if "```" in text:
        issues.append("contains raw code fence")
    if "`" in text:
        issues.append("contains backticks")
    if re.search(r"^\s*\|.*\|\s*$", text, re.MULTILINE):
        issues.append("contains markdown table row")
    if len(text) > 400:
        issues.append(f"too long for speech ({len(text)} chars > 400)")
    return issues
