import json

import numpy as np
import soundfile as sf

from rei.cli import main


def create_audio(tmp_path):
    audio_path = tmp_path / "sample.wav"
    samples = np.zeros(16000, dtype=np.float32)
    sf.write(audio_path, samples, 16000)
    return audio_path


def test_cli_human_readable_output(tmp_path, capsys):
    audio_path = create_audio(tmp_path)

    exit_code = main([str(audio_path)])

    captured = capsys.readouterr()

    assert exit_code == 0
    assert "REI - Voice Activity Detection" in captured.out
    assert "Frames processed: 50" in captured.out
    assert "No speech detected." in captured.out


def test_cli_json_output(tmp_path, capsys):
    audio_path = create_audio(tmp_path)

    exit_code = main([str(audio_path), "--json"])

    captured = capsys.readouterr()
    result = json.loads(captured.out)

    assert exit_code == 0
    assert result["total_frames"] == 50
    assert result["speech_frame_count"] == 0
    assert result["speech_segments"] == []


def test_cli_saves_json_report(tmp_path, capsys):
    audio_path = create_audio(tmp_path)
    report_path = tmp_path / "reports" / "result.json"

    exit_code = main([
        str(audio_path),
        "--json-output",
        str(report_path),
    ])

    assert exit_code == 0
    assert report_path.exists()

    result = json.loads(report_path.read_text(encoding="utf-8"))

    assert result["sample_rate"] == 16000
    assert result["total_frames"] == 50


def test_cli_missing_audio_returns_error(tmp_path, capsys):
    missing_path = tmp_path / "missing.wav"

    exit_code = main([str(missing_path)])

    captured = capsys.readouterr()

    assert exit_code == 1
    assert "REI error:" in captured.err


def test_cli_custom_frame_duration(tmp_path, capsys):
    audio_path = create_audio(tmp_path)

    exit_code = main([
        str(audio_path),
        "--frame-ms",
        "10",
    ])

    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Frame duration: 10 ms" in captured.out
    assert "Frames processed: 100" in captured.out


def test_cli_rejects_negative_minimum_duration(tmp_path):
    audio_path = create_audio(tmp_path)

    try:
        main([
            str(audio_path),
            "--min-segment-duration",
            "-1",
        ])
    except SystemExit as error:
        assert error.code == 2
    else:
        raise AssertionError("Expected argparse to reject negative duration")


def test_cli_selects_webrtc_engine(tmp_path, capsys):
    audio_path = create_audio(tmp_path)

    exit_code = main([
        str(audio_path),
        "--engine",
        "webrtc",
    ])

    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Engine: webrtc" in captured.out


def test_cli_webrtc_json_output(tmp_path, capsys):
    audio_path = create_audio(tmp_path)

    exit_code = main([
        str(audio_path),
        "--engine",
        "webrtc",
        "--json",
    ])

    captured = capsys.readouterr()
    result = json.loads(captured.out)

    assert exit_code == 0
    assert result["engine"] == "webrtc"
    assert result["total_frames"] == 50


def test_cli_rejects_invalid_engine(tmp_path):
    audio_path = create_audio(tmp_path)

    try:
        main([str(audio_path), "--engine", "invalid"])
    except SystemExit as error:
        assert error.code == 2
    else:
        raise AssertionError("Expected argparse to reject invalid engine")
