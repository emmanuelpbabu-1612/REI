"""STT benchmark split, protocol validation and shared metrics helpers."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .record_set import COMMAND_PHRASES, CommandPhrase
from .text_norm import (
    bootstrap_wer_ci,
    critical_word_error_rate,
    keyword_accuracy,
    normalize_for_wer,
    normalize_for_wer_tokens,
    percentile,
    uncertainty_warning,
    word_error_rate,
)

DEFAULT_PROTOCOL_PATH = Path("configs/stt_benchmark_protocol.json")
PROTOCOL_SPLIT_SEED = 20261231
TEST_PHRASE_COUNT = 16
TUNING_PHRASE_COUNT = 24
VOCAB_PROMPT = (
    "Vocabulary hints: REI, Niri, PipeWire, Waybar, Alacritty, Firefox, "
    "Obsidian, VS Code, pytest, ruff, Git, Python, Rust, Bengaluru, "
    "Hyderabad, Kochi, Rohan, TOML, CSV, JSON, milliseconds."
)
MIN_DECISION_TESTS = {"small_wer_improvement_points": 3.0, "small_keyword_improvement_points": 5.0}
WARM_P95_LIMIT_MS = 800.0
WARM_UTTERANCE_MAX_S = 3.0
OTHER_PROCESS_CPU_LIMIT = 0.25


def make_stratified_split(
    phrases: Sequence[CommandPhrase] = COMMAND_PHRASES,
    *,
    test_count: int = TEST_PHRASE_COUNT,
    seed: int = PROTOCOL_SPLIT_SEED,
) -> tuple[list[str], list[str]]:
    """Seeded stratified sampling by category; deterministic and order-independent."""
    by_category: dict[str, list[str]] = {}
    for phrase in phrases:
        by_category.setdefault(phrase.category, []).append(phrase.phrase_id)
    category_names = sorted(by_category)
    for ids in by_category.values():
        ids.sort()
    total = len(phrases)
    quotas: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    for category in category_names:
        exact = len(by_category[category]) * test_count / total
        base = math.floor(exact)
        quotas[category] = base
        remainders.append((exact - base, category))
    assigned = sum(quotas.values())
    remainders.sort(key=lambda item: (-item[0], item[1]))
    for _rem, category in remainders[: test_count - assigned]:
        quotas[category] += 1
    rng = random.Random(seed)
    test_ids: list[str] = []
    tuning_ids: list[str] = []
    for category in category_names:
        ids = by_category[category]
        shuffled = ids[:]
        rng.shuffle(shuffled)
        test_ids.extend(shuffled[: quotas[category]])
        tuning_ids.extend(shuffled[quotas[category] :])
    order = {phrase.phrase_id: idx for idx, phrase in enumerate(phrases)}
    test_ids.sort(key=order.__getitem__)
    tuning_ids.sort(key=order.__getitem__)
    return tuning_ids, test_ids


def protocol_sha256(path: Path = DEFAULT_PROTOCOL_PATH) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_protocol(path: Path = DEFAULT_PROTOCOL_PATH) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_protocol(
    protocol: dict[str, Any],
    phrases: Sequence[CommandPhrase] = COMMAND_PHRASES,
) -> list[str]:
    """Return a list of protocol-consistency problems (empty means valid)."""
    issues: list[str] = []
    split = protocol.get("dataset", {}).get("split", {})
    tuning_ids = split.get("tuning_ids", [])
    test_ids = split.get("test_ids", [])
    known = {p.phrase_id: p for p in phrases}
    if split.get("method") != "seeded stratified sampling by category":
        issues.append("split method must be seeded stratified sampling by category")
    if split.get("seed") != PROTOCOL_SPLIT_SEED:
        issues.append("split seed mismatch")
    if len(tuning_ids) != TUNING_PHRASE_COUNT:
        issues.append(f"expected {TUNING_PHRASE_COUNT} tuning phrases")
    if len(test_ids) != TEST_PHRASE_COUNT:
        issues.append(f"expected {TEST_PHRASE_COUNT} test phrases")
    if set(tuning_ids) & set(test_ids):
        issues.append("tuning and test splits overlap")
    if set(tuning_ids) | set(test_ids) != set(known):
        issues.append("split does not cover all phrase ids")
    expected_tuning, expected_test = make_stratified_split(phrases)
    if tuning_ids != expected_tuning or test_ids != expected_test:
        issues.append("stored split does not match deterministic stratified sampling")
    if split.get("same_split_across_conditions") is not True:
        issues.append("split must be identical across conditions")
    if split.get("test_split_used_for_settings") is not False:
        issues.append("test split must not be used for settings")

    prompt = protocol.get("vocabulary_prompt", {}).get("text", "")
    if not prompt.strip():
        issues.append("vocabulary prompt missing")
    prompt_lower = prompt.lower()
    for phrase in phrases:
        if phrase.text.lower() in prompt_lower:
            issues.append(f"full phrase appears verbatim in prompt: {phrase.phrase_id}")
    for phrase_id in test_ids:
        phrase = known.get(phrase_id)
        if phrase and phrase.text.lower() in prompt_lower:
            issues.append(f"test phrase appears verbatim in prompt: {phrase_id}")

    grid = protocol.get("tuning_grid", {})
    if grid.get("models") != ["base", "small"]:
        issues.append("grid models must be base, small")
    if grid.get("beam_sizes") != [1, 5]:
        issues.append("grid beam_sizes must be 1, 5")
    if grid.get("vocab_prompt") != [False, True]:
        issues.append("grid vocab_prompt must be off/on")
    if grid.get("cpu_threads") != [4, 8, "auto"]:
        issues.append("grid cpu_threads must be 4, 8, auto")
    fixed = grid.get("fixed", {})
    if fixed.get("compute_type") != "int8":
        issues.append("compute_type must be fixed to int8")
    if fixed.get("vad_filter") is not False:
        issues.append("vad_filter must be fixed false")
    if fixed.get("condition_on_previous_text") is not False:
        issues.append("condition_on_previous_text must be fixed false")
    expected_grid = 2 * 2 * 2 * 3
    if grid.get("grid_size") != expected_grid:
        issues.append(f"grid_size must be {expected_grid}")

    metrics = protocol.get("metrics", {})
    for required in (
        "wer",
        "keyword_accuracy",
        "critical_word_error_rate",
        "rtf",
        "latency",
        "peak_rss",
    ):
        if required not in metrics:
            issues.append(f"missing metric definition: {required}")
    entities = metrics.get("keyword_accuracy", {}).get("entity_tokens_by_phrase", {})
    critical = metrics.get("critical_word_error_rate", {}).get(
        "critical_words_by_phrase", {}
    )
    for phrase in phrases:
        if not entities.get(phrase.phrase_id):
            issues.append(f"missing entity tokens for {phrase.phrase_id}")
        if not critical.get(phrase.phrase_id):
            issues.append(f"critical words missing for {phrase.phrase_id}")

    decision = protocol.get("decision_rule", {})
    choose = decision.get("choose_small_if_all", {})
    if decision.get("default_winner") != "base":
        issues.append("default decision winner must be base")
    if choose.get("small_wer_improvement_points") != MIN_DECISION_TESTS[
        "small_wer_improvement_points"
    ]:
        issues.append("WER decision threshold mismatch")
    if choose.get("small_keyword_improvement_points") != MIN_DECISION_TESTS[
        "small_keyword_improvement_points"
    ]:
        issues.append("keyword decision threshold mismatch")
    if choose.get("warm_p95_limit_ms") != WARM_P95_LIMIT_MS:
        issues.append("warm p95 limit mismatch")
    if choose.get("warm_p95_utterance_max_seconds") != WARM_UTTERANCE_MAX_S:
        issues.append("warm p95 utterance limit mismatch")
    uncertainty = protocol.get("uncertainty", {})
    if "not takes" not in uncertainty.get("method", ""):
        issues.append("bootstrap uncertainty must resample phrases not takes")
    if uncertainty.get("n_test_phrases") != TEST_PHRASE_COUNT:
        issues.append("uncertainty test phrase count mismatch")
    change_rule = protocol.get("change_rule", "")
    if "v2" not in change_rule or "immutable" not in change_rule.lower():
        issues.append("change rule must state immutability and v2")
    if protocol.get("contamination", {}).get("other_process_cpu_limit_fraction") != (
        OTHER_PROCESS_CPU_LIMIT
    ):
        issues.append("contamination CPU threshold mismatch")
    if protocol.get("contamination", {}).get(
        "refuse_contaminated_runs_for_latency_decision"
    ) is not True:
        issues.append("contaminated runs must be refused for latency decisions")
    return issues


__all__ = [
    "DEFAULT_PROTOCOL_PATH",
    "MIN_DECISION_TESTS",
    "PROTOCOL_SPLIT_SEED",
    "TEST_PHRASE_COUNT",
    "TUNING_PHRASE_COUNT",
    "VOCAB_PROMPT",
    "WARM_P95_LIMIT_MS",
    "bootstrap_wer_ci",
    "critical_word_error_rate",
    "keyword_accuracy",
    "load_protocol",
    "make_stratified_split",
    "normalize_for_wer",
    "normalize_for_wer_tokens",
    "percentile",
    "protocol_sha256",
    "uncertainty_warning",
    "validate_protocol",
    "word_error_rate",
]
