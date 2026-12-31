"""Single shared text normalisation for spoken-command WER evaluation.

Rules (frozen in configs/stt_benchmark_protocol.json):
- Unicode NFKC and lowercase.
- Strip punctuation; ``. _ - /`` separate tokens.
- Spoken symbols: standalone ``dot`` and ``underscore`` are treated as
  punctuation separators (dropped) so "pyproject dot toml" matches
  "pyproject.toml" and "sprint underscore plan" matches "sprint_plan".
- Fixed number rule: English number words (and ``point`` decimals) are
  converted to canonical decimal digits; Arabic digit tokens are canonicalised
  with leading zeros removed; decimal numbers are emitted as separate digit
  tokens.
"""

from __future__ import annotations

import re
import unicodedata

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")

_ONES = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_TENS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_SCALES = {"thousand": 1000, "million": 1_000_000}
_NUMBER_START = set(_ONES) | set(_TENS)
_DIGIT_WORDS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}


def _consume_number_token(tokens: list[str], start: int) -> tuple[list[str], int] | None:
    token = tokens[start]
    if token.isdigit():
        major = str(int(token))
        j = start + 1
    elif token in _NUMBER_START and token != "point":
        total = 0
        current = 0
        consumed_any = False
        j = start
        while j < len(tokens):
            word = tokens[j]
            if word in _ONES:
                current += _ONES[word]
            elif word in _TENS:
                current += _TENS[word]
            elif word == "hundred":
                current = (current or 1) * 100
            elif word in _SCALES:
                total += (current or 1) * _SCALES[word]
                current = 0
            else:
                break
            consumed_any = True
            j += 1
        if not consumed_any:
            return None
        major = str(total + current)
    else:
        return None

    frac: list[str] = []
    if j < len(tokens) and tokens[j] == "point":
        k = j + 1
        digits: list[str] = []
        while k < len(tokens) and tokens[k] in _DIGIT_WORDS:
            digits.append(_DIGIT_WORDS[tokens[k]])
            k += 1
        if digits:
            frac = digits
            j = k
    return [major, *frac], j


def normalize_for_wer(text: str) -> str:
    """Return canonical space-separated tokens used by every WER metric."""
    raw = unicodedata.normalize("NFKC", str(text)).lower()
    tokens = _TOKEN_RE.findall(raw)
    out: list[str] = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token in {"dot", "underscore"}:
            i += 1
            continue
        if "." in token:
            major, frac = token.split(".", 1)
            if major.isdigit() and frac.isdigit():
                out.extend([str(int(major)), str(int(frac))])
                i += 1
                continue
        consumed = _consume_number_token(tokens, i)
        if consumed is not None:
            parts, next_i = consumed
            out.extend(parts)
            i = next_i
            continue
        out.append(token)
        i += 1
    return " ".join(part for part in out if part)


def normalize_for_wer_tokens(text: str) -> list[str]:
    normalized = normalize_for_wer(text)
    return normalized.split() if normalized else []


def edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    """Levenshtein distance over token sequences."""
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference
    previous = list(range(len(hypothesis) + 1))
    for i, ref_tok in enumerate(reference, start=1):
        current = [i]
        for j, hyp_tok in enumerate(hypothesis, start=1):
            cost = 0 if ref_tok == hyp_tok else 1
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + cost,
                )
            )
        previous = current
    return previous[-1]


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Word error rate after the shared normalisation."""
    ref = normalize_for_wer_tokens(reference)
    hyp = normalize_for_wer_tokens(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)


def _contains_subsequence(haystack: list[str], needle: list[str]) -> bool:
    if not needle:
        return True
    n = len(needle)
    return any(haystack[i : i + n] == needle for i in range(len(haystack) - n + 1))


def keyword_accuracy(
    reference: str,
    hypothesis: str,
    entity_tokens: list[str],
) -> float:
    """Fraction of listed entity tokens present in the normalised hypothesis."""
    del reference  # entity list is the reference contract for this phrase
    if not entity_tokens:
        return 1.0
    hyp_tokens = normalize_for_wer_tokens(hypothesis)
    hits = sum(
        1
        for entity in entity_tokens
        if _contains_subsequence(hyp_tokens, normalize_for_wer_tokens(entity))
    )
    return hits / len(entity_tokens)


def critical_word_error_rate(
    reference: str,
    hypothesis: str,
    critical_words: list[str],
) -> float:
    """Fraction of listed critical verb+object tokens missing from the hypothesis."""
    del reference
    if not critical_words:
        return 0.0
    hyp_tokens = normalize_for_wer_tokens(hypothesis)
    errors = sum(
        1
        for word in critical_words
        if not _contains_subsequence(hyp_tokens, normalize_for_wer_tokens(word))
    )
    return errors / len(critical_words)


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile (p in [0, 100]); returns 0.0 for empty input."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, min(len(ordered), int((p / 100.0) * len(ordered) + 0.999999)))
    return float(ordered[rank - 1])


def bootstrap_wer_ci(
    reference_by_phrase: list[str],
    hypothesis_by_phrase: list[str],
    *,
    iterations: int = 2000,
    seed: int = 20261231,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Bootstrap WER confidence interval over phrases (not over takes)."""
    import random

    if len(reference_by_phrase) != len(hypothesis_by_phrase):
        raise ValueError("reference and hypothesis must have equal phrase counts")
    n = len(reference_by_phrase)
    if n == 0:
        raise ValueError("cannot bootstrap over zero phrases")
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(iterations):
        total_err = 0.0
        total_words = 0
        for _ in range(n):
            idx = rng.randrange(n)
            ref_tokens = normalize_for_wer_tokens(reference_by_phrase[idx])
            hyp_tokens = normalize_for_wer_tokens(hypothesis_by_phrase[idx])
            total_words += len(ref_tokens)
            total_err += edit_distance(ref_tokens, hyp_tokens)
        samples.append(total_err / total_words if total_words else 0.0)
    samples.sort()
    alpha = (1.0 - confidence) / 2.0
    lo_idx = int(alpha * iterations)
    hi_idx = min(iterations - 1, int((1.0 - alpha) * iterations))
    return samples[lo_idx], samples[hi_idx]


def uncertainty_warning(n_phrases: int) -> str | None:
    """Warn when the test phrase count yields wide bootstrap intervals."""
    if n_phrases < 20:
        return (
            f"n={n_phrases} phrases yields wide bootstrap confidence intervals; "
            "interpret test WER cautiously"
        )
    return None
