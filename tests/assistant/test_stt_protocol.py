"""Tests for the frozen STT benchmark protocol and shared WER normalisation."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from rei.assistant.voice.benchmark import (
    DEFAULT_PROTOCOL_PATH,
    MIN_DECISION_TESTS,
    TEST_PHRASE_COUNT,
    TUNING_PHRASE_COUNT,
    WARM_P95_LIMIT_MS,
    bootstrap_wer_ci,
    critical_word_error_rate,
    keyword_accuracy,
    load_protocol,
    make_stratified_split,
    normalize_for_wer,
    normalize_for_wer_tokens,
    percentile,
    protocol_sha256,
    uncertainty_warning,
    validate_protocol,
    word_error_rate,
)
from rei.assistant.voice.record_set import COMMAND_PHRASES


def test_normalisation_rules_lower_punctuation_symbols_numbers() -> None:
    assert normalize_for_wer("Open Firefox.") == "open firefox"
    assert normalize_for_wer("What time is it?") == "what time is it"
    assert normalize_for_wer("sprint_plan") == "sprint plan"
    assert normalize_for_wer("sprint underscore plan") == "sprint plan"
    assert normalize_for_wer("pyproject.toml") == "pyproject toml"
    assert normalize_for_wer("pyproject dot toml") == "pyproject toml"
    assert normalize_for_wer("report_2026_final.csv") == "report 2026 final csv"
    assert normalize_for_wer("fifty milliseconds") == "50 milliseconds"
    assert normalize_for_wer("50 milliseconds") == "50 milliseconds"
    assert normalize_for_wer("twenty five minutes") == "25 minutes"
    assert normalize_for_wer("25 minutes") == "25 minutes"
    assert normalize_for_wer("version two point four") == "version 2 4"
    assert normalize_for_wer("version 2.4") == "version 2 4"
    assert normalize_for_wer("ten AM") == "10 am"
    assert normalize_for_wer("007 agents") == "7 agents"
    assert normalize_for_wer_tokens("Stop speaking.") == ["stop", "speaking"]


def test_metrics_all_use_shared_normalisation() -> None:
    assert word_error_rate("Open Firefox.", "open firefox") == 0.0
    assert word_error_rate("fifty milliseconds", "50 milliseconds") == 0.0
    assert word_error_rate("version two point four", "version 2.4") == 0.0
    assert word_error_rate("open firefox", "open chrome") == 0.5
    assert keyword_accuracy(
        "Create a note called sprint_plan.",
        "create a note called sprint underscore plan",
        ["sprint_plan"],
    ) == 1.0
    assert keyword_accuracy(
        "Show the contents of pyproject dot toml.",
        "show contents of pyproject toml",
        ["pyproject dot toml"],
    ) == 1.0
    assert keyword_accuracy(
        "Find the next train to Hyderabad.",
        "find the next train to Bengaluru",
        ["Hyderabad"],
    ) == 0.0
    assert keyword_accuracy("Book a cab to Kochi.", "book a cab to Kochi", ["Kochi"]) == 1.0
    assert critical_word_error_rate(
        "Cancel the current command.",
        "cancel the current command",
        ["cancel", "current command"],
    ) == 0.0
    assert critical_word_error_rate(
        "Cancel the current command.",
        "keep the current command",
        ["cancel", "current command"],
    ) == 0.5


def test_bootstrap_over_phrases_and_uncertainty_warning() -> None:
    refs = ["open firefox"] * 16
    hyps = ["open firefox"] * 16
    lo, hi = bootstrap_wer_ci(refs, hyps, iterations=200, seed=7)
    assert lo == 0.0 and hi == 0.0
    hyps_bad = ["open chrome"] * 16
    lo2, hi2 = bootstrap_wer_ci(refs, hyps_bad, iterations=200, seed=7)
    assert lo2 == 0.5 and hi2 == 0.5
    doc = bootstrap_wer_ci.__doc__.lower()
    assert "over phrases" in doc and "takes" in doc
    assert uncertainty_warning(16) is not None
    assert uncertainty_warning(20) is None
    assert percentile([10.0, 20.0, 30.0, 40.0], 50) == 20.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 95) == 40.0


def test_stratified_split_is_stable_and_covers_all_phrases() -> None:
    tuning, test = make_stratified_split()
    tuning2, test2 = make_stratified_split()
    assert tuning == tuning2 and test == test2
    assert len(tuning) == TUNING_PHRASE_COUNT == 24
    assert len(test) == TEST_PHRASE_COUNT == 16
    all_ids = {p.phrase_id for p in COMMAND_PHRASES}
    assert set(tuning) | set(test) == all_ids
    assert not (set(tuning) & set(test))
    by_id = {p.phrase_id: p for p in COMMAND_PHRASES}
    cat_counts = Counter(by_id[i].category for i in test)
    assert len(cat_counts) >= 5
    assert max(cat_counts.values()) - min(cat_counts.values()) <= 1


def test_protocol_file_frozen_content_and_prompt_independence() -> None:
    protocol_path = Path(DEFAULT_PROTOCOL_PATH)
    assert protocol_path.exists()
    raw_hash = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    assert protocol_sha256(protocol_path) == raw_hash
    protocol = load_protocol(protocol_path)
    assert protocol["protocol_id"] == "rei.stt_benchmark/1"
    assert protocol["status"] == "frozen-before-results"
    assert validate_protocol(protocol) == []

    split = protocol["dataset"]["split"]
    tuning, test = make_stratified_split()
    assert split["tuning_ids"] == tuning and split["test_ids"] == test
    assert split["same_split_across_conditions"] is True
    assert split["test_split_used_for_settings"] is False

    prompt = protocol["vocabulary_prompt"]["text"]
    prompt_lower = prompt.lower()
    by_id = {p.phrase_id: p for p in COMMAND_PHRASES}
    for phrase in COMMAND_PHRASES:
        assert phrase.text.lower() not in prompt_lower, phrase.phrase_id
    for pid in test:
        assert by_id[pid].text.lower() not in prompt_lower
    assert "not derived from recordings" in protocol["vocabulary_prompt"]["origin"]

    grid = protocol["tuning_grid"]
    assert grid["models"] == ["base", "small"]
    assert grid["beam_sizes"] == [1, 5]
    assert grid["vocab_prompt"] == [False, True]
    assert grid["cpu_threads"] == [4, 8, "auto"]
    assert grid["fixed"] == {
        "compute_type": "int8",
        "vad_filter": False,
        "condition_on_previous_text": False,
    }
    assert grid["grid_size"] == 24

    decision = protocol["decision_rule"]
    assert decision["default_winner"] == "base"
    choose = decision["choose_small_if_all"]
    assert choose["small_wer_improvement_points"] == 3.0
    assert choose["small_keyword_improvement_points"] == 5.0
    assert choose["warm_p95_limit_ms"] == WARM_P95_LIMIT_MS == 800.0
    assert choose["warm_p95_utterance_max_seconds"] == 3.0
    assert decision["winner_evaluated_once_on_test"] is True
    assert decision["runner_up_reported_on_test_only_for_transparency"] is True

    metrics = protocol["metrics"]
    assert metrics["latency"]["cold_load_reported_separately"] is True
    assert "not takes" in protocol["uncertainty"]["method"]
    assert protocol["uncertainty"]["n_test_phrases"] == 16
    assert "wide" in protocol["uncertainty"]["warning"]
    contamination = protocol["contamination"]
    assert contamination["other_process_cpu_limit_fraction"] == 0.25
    assert contamination["refuse_contaminated_runs_for_latency_decision"] is True
    assert set(contamination["log_before_and_during"]) == {
        "load average",
        "top CPU consumers",
    }
    assert "v2" in protocol["change_rule"]
    assert "immutable" in protocol["change_rule"].lower()
    # Every phrase has listed entity tokens and critical verb+object words.
    entity_map = metrics["keyword_accuracy"]["entity_tokens_by_phrase"]
    critical_map = metrics["critical_word_error_rate"]["critical_words_by_phrase"]
    for phrase in COMMAND_PHRASES:
        assert entity_map[phrase.phrase_id]
        assert critical_map[phrase.phrase_id]
    assert MIN_DECISION_TESTS["small_wer_improvement_points"] == 3.0
    # Protocol JSON round-trips.
    assert json.loads(protocol_path.read_text(encoding="utf-8")) == protocol
