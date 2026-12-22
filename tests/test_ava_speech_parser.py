"""Tests for AVA-Speech CSV parser, validation codes, timestamp conversion, and tripwire."""

from pathlib import Path

import pytest

from rei.evaluation.datasets.ava_speech import (
    KnownIssueKey,
    TimestampRangeError,
    ava_video_to_eval_item,
    check_known_issues,
    parse_ava_speech,
    to_relative,
)
from rei.evaluation.diagnostics import (
    BLANK_LINES_SKIPPED,
    CONFLICTING_LABEL,
    DUPLICATE_RECORD,
    GAP,
    OUTSIDE_WINDOW,
    OVERLAP,
    ROW_BAD_TIMESTAMP,
    ROW_COLUMN_COUNT,
    ROW_EMPTY_VIDEO_ID,
    ROW_NEGATIVE_DURATION,
    ROW_NON_FINITE,
    ROW_UNKNOWN_LABEL,
    ROW_ZERO_DURATION,
    VIDEO_NOT_IN_FILE_LIST,
)


def _write(path: Path, text: str, *, encoding: str = "utf-8", newline: str = "\n") -> Path:
    path.write_text(text, encoding=encoding, newline=newline)
    return path


def test_parse_valid_bom_crlf_and_blank_lines(tmp_path):
    fn = _write(tmp_path / "files.txt", "vidA.mkv\n\nvidB.mp4\n", encoding="utf-8-sig", newline="\r\n")
    csv_file = _write(
        tmp_path / "labels.csv",
        "\n"
        " vidA , 900 , 910.5 , CLEAN_SPEECH \n"
        "vidA,910.5,920.0,NO_SPEECH\n"
        "\n"
        "vidB,900,1800,SPEECH_WITH_MUSIC\n",
        encoding="utf-8-sig",
        newline="\r\n",
    )
    res = parse_ava_speech(csv_file, fn)
    assert res.total_rows == 3
    assert res.valid_rows == 3
    assert res.invalid_rows == 0
    assert res.blank_lines == 2
    assert res.file_names_blank_lines == 1
    assert set(res.videos) == {"vidA", "vidB"}
    # Original 1-based line numbers preserved (line 1 was blank, line 2 is first data row).
    assert res.videos["vidA"].annotations[0].line_no == 2
    assert res.videos["vidA"].annotations[0].start == 900.0
    assert res.videos["vidA"].annotations[0].end == 910.5
    assert res.videos["vidA"].annotations[0].is_speech is True
    assert res.videos["vidA"].annotations[1].is_speech is False
    assert any(i.code == BLANK_LINES_SKIPPED for i in res.issues)


def test_parse_reports_every_validation_issue_code(tmp_path):
    fn = _write(tmp_path / "files.txt", "vidA.mkv\n")
    csv_file = _write(
        tmp_path / "labels.csv",
        "badcol,900,910\n"
        ",900,910,NO_SPEECH\n"
        "vidA,abc,910,NO_SPEECH\n"
        "vidA,nan,910,NO_SPEECH\n"
        "vidA,920,920,NO_SPEECH\n"
        "vidA,930,920,NO_SPEECH\n"
        "vidA,900,910,UNKNOWN\n"
        "vidGhost,900,910,CLEAN_SPEECH\n"
        "vidA,899,910,CLEAN_SPEECH\n"
        "vidA,899,910,CLEAN_SPEECH\n"
        "vidA,899,910,NO_SPEECH\n"
        "vidA,905,920,SPEECH_WITH_NOISE\n"
        "vidA,950,960,NO_SPEECH\n",
    )
    res = parse_ava_speech(csv_file, fn)
    codes = {i.code for i in res.issues}
    assert {
        ROW_COLUMN_COUNT,
        ROW_EMPTY_VIDEO_ID,
        ROW_BAD_TIMESTAMP,
        ROW_NON_FINITE,
        ROW_ZERO_DURATION,
        ROW_NEGATIVE_DURATION,
        ROW_UNKNOWN_LABEL,
        VIDEO_NOT_IN_FILE_LIST,
        OUTSIDE_WINDOW,
        DUPLICATE_RECORD,
        CONFLICTING_LABEL,
        OVERLAP,
        GAP,
    }.issubset(codes)


def test_to_relative_conversion_and_out_of_range_raises(tmp_path):
    fn = _write(tmp_path / "files.txt", "vidA.mkv\n")
    csv_file = _write(
        tmp_path / "labels.csv",
        "vidA,900,950,CLEAN_SPEECH\nvidA,950,1800,NO_SPEECH\n",
    )
    res = parse_ava_speech(csv_file, fn)
    rel = to_relative(res.videos["vidA"].annotations, offset_s=900.0, duration_s=900.0)
    assert rel[0].start == 0.0 and rel[0].end == 50.0
    assert rel[1].start == 50.0 and rel[1].end == 900.0
    item = ava_video_to_eval_item(res.videos["vidA"], split="development")
    assert item.audio_path is None
    assert item.expected_duration_s == 900.0
    assert item.metadata["container"] == "mkv"

    with pytest.raises(TimestampRangeError) as exc_info:
        to_relative(res.videos["vidA"].annotations, offset_s=910.0, duration_s=900.0)
    assert len(exc_info.value.offenders) == 1


def test_known_issue_tripwire_detects_new_and_vanished(tmp_path):
    fn = _write(tmp_path / "files.txt", "uPJPNPbWMFk.mkv\n")
    known = frozenset(
        {
            KnownIssueKey(
                code=ROW_ZERO_DURATION,
                video_id="uPJPNPbWMFk",
                line_no=1,
                raw_fields=("uPJPNPbWMFk", "1140", "1140", "NO_SPEECH"),
            )
        }
    )

    # Exact match -> pass
    exact_csv = _write(tmp_path / "exact.csv", "uPJPNPbWMFk,1140,1140,NO_SPEECH\n")
    tw_ok = check_known_issues(parse_ava_speech(exact_csv, fn).issues, known_issues=known)
    assert tw_ok.passed is True
    assert len(tw_ok.matched) == 1

    # Vanished known issue -> fail
    clean_csv = _write(tmp_path / "clean.csv", "uPJPNPbWMFk,900,1800,NO_SPEECH\n")
    tw_miss = check_known_issues(parse_ava_speech(clean_csv, fn).issues, known_issues=known)
    assert tw_miss.passed is False
    assert len(tw_miss.missing) == 1

    # Unexpected extra issue -> fail
    extra_csv = _write(
        tmp_path / "extra.csv",
        "uPJPNPbWMFk,1140,1140,NO_SPEECH\nuPJPNPbWMFk,1200,1200,NO_SPEECH\n",
    )
    tw_new = check_known_issues(parse_ava_speech(extra_csv, fn).issues, known_issues=known)
    assert tw_new.passed is False
    assert len(tw_new.unexpected) == 1
