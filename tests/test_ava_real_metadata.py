"""Opt-in integration tests against local real AVA-Speech metadata."""

from pathlib import Path

import pytest

from rei.evaluation.datasets.ava_manifest import (
    DEFAULT_FILE_NAMES_TXT,
    DEFAULT_LABELS_CSV,
    DEFAULT_SUBSET_CONFIG_PATH,
    build_ava_manifest,
    load_subset_config,
)
from rei.evaluation.datasets.ava_speech import check_known_issues, parse_ava_speech


@pytest.mark.realdata
def test_real_ava_metadata_facts_and_subset():
    if not DEFAULT_LABELS_CSV.exists() or not DEFAULT_FILE_NAMES_TXT.exists():
        pytest.skip("Real AVA-Speech metadata files not present locally.")

    res = parse_ava_speech(DEFAULT_LABELS_CSV, DEFAULT_FILE_NAMES_TXT)
    assert res.total_rows == 39874
    assert res.valid_rows == 39873
    assert res.invalid_rows == 1
    assert len(res.videos) == 160
    assert len(res.file_names) == 160
    assert res.source_hashes["labels_csv"]["md5"] == "f89913958471bad6cdbc643ac2bf4fdf"
    assert res.source_hashes["file_names_txt"]["md5"] == "1219c8217eca67f0ef72e2a357a4eb09"

    tripwire = check_known_issues(res.issues)
    assert tripwire.passed is True
    assert len(tripwire.matched) == 1
    assert tripwire.matched[0].video_id == "uPJPNPbWMFk"
    assert tripwire.matched[0].line_no == 17263

    cfg = load_subset_config(Path(DEFAULT_SUBSET_CONFIG_PATH))
    manifest = build_ava_manifest(res, cfg)
    sub = manifest["validation_summary"]["subset"]
    assert sub["video_count"] == 8
    assert sub["development_count"] == 4
    assert sub["held_out_count"] == 4
    assert sub["valid_intervals"] == 2138
    assert sub["speech_ratio"] == pytest.approx(0.5091, abs=1e-3)
