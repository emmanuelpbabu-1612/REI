"""Tests for Message 1 completion: permissions, TTS/STT, assets, recorder, protocol."""

from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from rei.assistant.config.paths import XdgPaths, ensure_private_dir
from rei.assistant.config.schema import AssistantConfig
from rei.assistant.observability.doctor import fix_assistant_permissions, run_doctor
from rei.assistant.voice.models import (
    UpstreamEvidence,
    git_blob_oid,
    sha256_file,
    verify_assets_report,
)
from rei.assistant.voice.record_set import (
    COMMAND_PHRASES,
    MEDIA_KINDS,
    VoiceCommandRecorder,
    analyze_take_quality,
    format_phrase_table,
    load_manifest,
    resolve_input_device,
)
from rei.assistant.voice.stt import FasterWhisperStt
from rei.assistant.voice.tts import IsolatedPiperTts

SR = 16000


def _speech(duration_s: float = 0.6, amp: float = 0.2) -> np.ndarray:
    t = np.arange(int(duration_s * SR), dtype=np.float32) / SR
    return (amp * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)


def _utterance(lead_s: float = 0.1, speech_s: float = 0.6, tail_s: float = 0.9) -> np.ndarray:
    # Tiny non-zero background keeps the dropout/zero-run check meaningful.
    t = np.arange(int((lead_s + tail_s) * SR), dtype=np.float32) / SR
    floor = (1e-5 * np.sin(2.0 * np.pi * 100.0 * t)).astype(np.float32)
    return np.concatenate(
        [
            floor[: int(lead_s * SR)],
            _speech(speech_s),
            floor[: int(tail_s * SR)],
        ]
    )


class _SequenceCaptureFactory:
    def __init__(self, recordings: list[np.ndarray]) -> None:
        self.recordings = list(recordings)
        self.created = 0

    def __call__(self):
        from rei.assistant.voice.capture import FakeCapture

        if not self.recordings:
            raise AssertionError("capture requested more times than expected")
        arr = self.recordings.pop(0)
        self.created += 1
        return FakeCapture(arr, sample_rate=SR, block_size=320)


class _FakePlayer:
    def __init__(self) -> None:
        self.played: list[tuple[np.ndarray, int]] = []

    def __call__(self, samples: np.ndarray, sample_rate: int) -> None:
        self.played.append((np.asarray(samples).copy(), sample_rate))


class _FakePcmPlayer:
    def __init__(self) -> None:
        self.chunks: list[bytes] = []
        self.finished = False
        self.terminated = False

    def write(self, chunk: bytes) -> None:
        self.chunks.append(bytes(chunk))

    def finish(self) -> None:
        self.finished = True

    def terminate(self) -> None:
        self.terminated = True


class _Inputs:
    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if not self.responses:
            raise AssertionError(f"unexpected input prompt: {prompt}")
        return self.responses.pop(0)


# --------------------------------------------------------------- permissions
def test_ensure_private_dir_creates_and_tightens(tmp_path: Path) -> None:
    parent = tmp_path / "share"
    parent.mkdir(mode=0o755)
    target = parent / "rei"
    target.mkdir()
    os.chmod(target, 0o755)
    result = ensure_private_dir(target)
    assert result == target
    assert target.stat().st_mode & 0o777 == 0o700
    # Parent belongs to user layout and must not be modified.
    assert parent.stat().st_mode & 0o777 == 0o755

    created = ensure_private_dir(tmp_path / "deep" / "new")
    assert created.exists()
    assert created.stat().st_mode & 0o777 == 0o700


def test_xdg_paths_ensure_dirs_all_private(tmp_path: Path) -> None:
    env = {
        "HOME": str(tmp_path / "home"),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_DATA_HOME": str(tmp_path / "data"),
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "XDG_RUNTIME_DIR": str(tmp_path / "run"),
    }
    paths = XdgPaths.resolve(env, home=env["HOME"])
    paths.ensure_dirs()
    for directory in (
        paths.config_dir,
        paths.data_dir,
        paths.cache_dir,
        paths.state_dir,
        paths.runtime_dir,
    ):
        assert directory.exists()
        assert directory.stat().st_mode & 0o777 == 0o700


def test_doctor_fix_permissions_only_touches_rei_dirs(tmp_path: Path) -> None:
    env = {
        "HOME": str(tmp_path / "home"),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_DATA_HOME": str(tmp_path / "data"),
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
        "XDG_STATE_HOME": str(tmp_path / "state"),
        "XDG_RUNTIME_DIR": str(tmp_path / "run"),
    }
    paths = XdgPaths.resolve(env, home=env["HOME"])
    for directory in (
        paths.config_dir,
        paths.data_dir,
        paths.cache_dir,
        paths.state_dir,
        paths.runtime_dir,
    ):
        directory.mkdir(parents=True)
        os.chmod(directory, 0o755)
    unrelated = tmp_path / "data" / "rei-other"
    unrelated.mkdir(parents=True)
    os.chmod(unrelated, 0o755)
    sibling = tmp_path / "data" / "someone-else"
    sibling.mkdir(parents=True)
    os.chmod(sibling, 0o755)

    voice_dir = paths.data_dir / "voice_commands"
    voice_dir.mkdir()
    os.chmod(voice_dir, 0o755)
    wav = voice_dir / "001_test_clean_take1.wav"
    wav.write_bytes(b"RIFF")
    os.chmod(wav, 0o644)
    audit = paths.audit_log_path
    audit.write_text("", encoding="utf-8")
    os.chmod(audit, 0o644)

    changes = fix_assistant_permissions(env)
    assert changes
    for directory in (
        paths.config_dir,
        paths.data_dir,
        paths.cache_dir,
        paths.state_dir,
        paths.runtime_dir,
        voice_dir,
    ):
        assert directory.stat().st_mode & 0o777 == 0o700
    assert wav.stat().st_mode & 0o777 == 0o600
    assert audit.stat().st_mode & 0o777 == 0o600
    # Unrelated sibling directories are untouched.
    assert unrelated.stat().st_mode & 0o777 == 0o755
    assert sibling.stat().st_mode & 0o777 == 0o755

    # After fix, doctor reports xdg ok.
    report = run_doctor(
        AssistantConfig(),
        env={**env, "XDG_SESSION_TYPE": "wayland"},
        which=lambda name: None,
        run=lambda argv, **kw: types.SimpleNamespace(returncode=1, stdout="", stderr=""),
    )
    xdg = report.get("xdg")
    assert xdg is not None and xdg.status == "ok"


def test_cli_doctor_fix_permissions(tmp_path: Path, monkeypatch, capsys) -> None:
    from rei.assistant.cli import main

    root = tmp_path / "xdg"
    env = {
        "HOME": str(root / "home"),
        "XDG_CONFIG_HOME": str(root / "config"),
        "XDG_DATA_HOME": str(root / "data"),
        "XDG_CACHE_HOME": str(root / "cache"),
        "XDG_STATE_HOME": str(root / "state"),
        "XDG_RUNTIME_DIR": str(root / "run"),
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    paths = XdgPaths.resolve(env, home=env["HOME"])
    for directory in (
        paths.config_dir,
        paths.data_dir,
        paths.cache_dir,
        paths.state_dir,
        paths.runtime_dir,
    ):
        directory.mkdir(parents=True)
        os.chmod(directory, 0o755)
    assert main(["doctor", "--fix-permissions"]) in (0, 1)
    out = capsys.readouterr().out
    assert "fixed: chmod 700" in out
    assert paths.data_dir.stat().st_mode & 0o777 == 0o700


# ---------------------------------------------------------- persistent Piper
@pytest.fixture
def fake_piper(tmp_path: Path):
    script = tmp_path / "fake_piper.py"
    script.write_text(
        """#!/usr/bin/env python3
import os, sys, time
args = sys.argv[1:]
model = args[args.index("--model") + 1]
if "--output-raw" not in args:
    sys.exit(3)
with open(os.environ["FAKE_PIPER_LOG"], "a", encoding="utf-8") as fh:
    fh.write(f"{os.getpid()} {model}\\n")
time.sleep(float(os.environ.get("FAKE_PIPER_STARTUP_S", "0")))
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    sys.stdout.buffer.write(bytes([17, 34]) * (len(line) * 10))
    sys.stdout.buffer.flush()
""",
        encoding="utf-8",
    )
    script.chmod(0o755)
    log = tmp_path / "piper_spawns.log"
    os.environ["FAKE_PIPER_LOG"] = str(log)
    os.environ["FAKE_PIPER_STARTUP_S"] = "0.3"
    model = tmp_path / "fake.onnx"
    model.write_bytes(b"not a real model")
    yield script, model, log
    os.environ.pop("FAKE_PIPER_LOG", None)
    os.environ.pop("FAKE_PIPER_STARTUP_S", None)


def test_persistent_piper_streams_pcm_and_spawns_once(
    fake_piper, tmp_path: Path
) -> None:
    script, model, log = fake_piper
    players: list[_FakePcmPlayer] = []

    def factory(rate: int) -> _FakePcmPlayer:
        del rate
        player = _FakePcmPlayer()
        players.append(player)
        return player

    tts = IsolatedPiperTts(
        model,
        piper_bin=script,
        output_sample_rate=SR,
        idle_timeout_s=0.06,
        startup_timeout_s=5.0,
        player_factory=factory,
    )
    try:
        cold_ttfa = tts.speak("Hello there.")
        warm_ttfa = tts.speak("Second utterance.")
        assert tts.spawn_count == 1
        assert len(players) == 2
        assert players[0].chunks and players[1].chunks
        # Streaming: the first sentence is chunked to player before idling.
        chunks = players[0].chunks
        assert all(len(chunk) > 0 for chunk in chunks)
        assert b"".join(chunks) == bytes([17, 34]) * (len("Hello there.") * 10)
        assert players[0].finished and players[1].finished
        # Resident model makes the warm request much faster than cold start.
        assert cold_ttfa >= 0.25
        assert warm_ttfa < cold_ttfa
        lines = log.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1

        wav_path = tmp_path / "out.wav"
        elapsed = tts.synthesize_wav("Sprint_plan", wav_path)
        assert elapsed >= 0.0
        assert tts.spawn_count == 1
        import wave

        with wave.open(str(wav_path), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == SR
            assert wf.getnframes() == len("Sprint_plan") * 10
        assert wav_path.stat().st_mode & 0o777 == 0o600
        assert len(log.read_text(encoding="utf-8").splitlines()) == 1
    finally:
        tts.close()


def test_persistent_piper_stop_terminates_and_respawns(fake_piper) -> None:
    script, model, log = fake_piper
    os.environ["FAKE_PIPER_STARTUP_S"] = "0"
    tts = IsolatedPiperTts(
        model,
        piper_bin=script,
        output_sample_rate=SR,
        idle_timeout_s=0.05,
        play_audio=False,
    )
    try:
        tts.speak("First.")
        assert tts.spawn_count == 1
        stop_latency = tts.stop()
        assert stop_latency >= 0.0
        tts.speak("After stop.")
        assert tts.spawn_count == 2
        assert len(log.read_text(encoding="utf-8").splitlines()) == 2
    finally:
        tts.close()


# ------------------------------------------------------------- Whisper warm
def test_whisper_warm_runs_dummy_decode_once_and_reuses_model(
    tmp_path: Path, monkeypatch
) -> None:
    model_dir = tmp_path / "whisper-base"
    model_dir.mkdir()
    instances: list[object] = []

    class _Segment:
        text = " hello"
        no_speech_prob = 0.1
        avg_logprob = -0.2

    class _Info:
        language = "en"

    class FakeWhisperModel:
        def __init__(self, path, **kwargs):
            self.path = path
            self.init_kwargs = kwargs
            self.calls: list[tuple[np.ndarray, dict]] = []
            instances.append(self)

        def transcribe(self, audio, **kwargs):
            self.calls.append((np.asarray(audio).copy(), dict(kwargs)))
            return iter([_Segment()]), _Info()

    fake_mod = types.SimpleNamespace(WhisperModel=FakeWhisperModel)
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_mod)
    monkeypatch.setattr(
        "rei.assistant.voice.stt._read_available_ram_mb", lambda *a, **k: 4096.0
    )
    stt = FasterWhisperStt(model_dir, beam_size=1)
    assert not stt.is_loaded
    warm_s = stt.warm()
    assert warm_s >= 0.0
    assert stt.last_warm_elapsed_s == warm_s
    assert stt.is_loaded
    assert len(instances) == 1
    fake = instances[0]
    assert len(fake.calls) == 1
    warm_audio, warm_kwargs = fake.calls[0]
    assert warm_audio.shape == (1600,)
    assert float(np.max(np.abs(warm_audio))) == 0.0
    assert warm_kwargs["condition_on_previous_text"] is False
    assert warm_kwargs["vad_filter"] is False
    assert warm_kwargs["beam_size"] == 1

    result = stt.transcribe(np.zeros(1600, dtype=np.float32))
    assert result.text == "hello"
    assert len(instances) == 1
    assert len(fake.calls) == 2
    assert fake.calls[1][1]["condition_on_previous_text"] is False
    assert fake.init_kwargs["local_files_only"] is True
    assert fake.init_kwargs["compute_type"] == "int8"


# ------------------------------------------------------------------- assets
def test_verify_assets_report_marks_upstream_and_tofu(tmp_path: Path) -> None:
    lfs = tmp_path / "weights.bin"
    lfs.write_bytes(b"model weights bytes")
    git_file = tmp_path / "config.json"
    git_file.write_text('{"x": 1}\n', encoding="utf-8")
    tofu = tmp_path / "vocab.txt"
    tofu.write_text("hello\n", encoding="utf-8")
    lock = {
        "schema_version": "rei.voice_assets_lock/1",
        "assets": {
            "demo": {
                "files": [
                    {"path": str(lfs), "sha256": sha256_file(lfs)},
                    {"path": str(git_file), "sha256": sha256_file(git_file)},
                    {"path": str(tofu), "sha256": sha256_file(tofu)},
                ]
            }
        },
    }
    lock_path = tmp_path / "lock.json"
    lock_path.write_text(json.dumps(lock), encoding="utf-8")
    evidence = {
        "demo": {
            "weights.bin": UpstreamEvidence(
                "lfs_sha256", sha256_file(lfs), "rev1"
            ),
            "config.json": UpstreamEvidence(
                "git_blob_oid", git_blob_oid(git_file), "rev1"
            ),
        }
    }
    ok, issues, reports = verify_assets_report(lock_path, evidence=evidence)
    assert ok is True and issues == []
    statuses = {item["file"]: item["status"] for item in reports}
    assert statuses == {
        "weights.bin": "upstream-verified",
        "config.json": "upstream-verified",
        "vocab.txt": "TOFU",
    }
    for item in reports:
        if item["status"] == "upstream-verified":
            assert item["upstream_observed"] == item["upstream_expected"]

    bad_evidence = {
        "demo": {
            "weights.bin": UpstreamEvidence("lfs_sha256", "0" * 64, "rev1"),
        }
    }
    ok2, issues2, reports2 = verify_assets_report(lock_path, evidence=bad_evidence)
    assert ok2 is False
    assert any("upstream" in issue for issue in issues2)
    assert {i["file"]: i["status"] for i in reports2}["weights.bin"] == "mismatch"


def test_cli_models_verify_prints_labels(monkeypatch, capsys) -> None:
    from rei.assistant.cli import main
    from rei.assistant.voice import models

    reports = [
        {
            "asset_id": "whisper-base",
            "file": "model.bin",
            "status": "upstream-verified",
            "upstream_kind": "lfs_sha256",
            "upstream_observed": "abc",
            "upstream_expected": "abc",
            "upstream_revision": "rev",
        },
        {
            "asset_id": "piper-kristin",
            "file": "other.bin",
            "status": "TOFU",
            "sha256": "def",
        },
    ]
    monkeypatch.setattr(
        models, "verify_assets_report", lambda *_a, **_k: (True, [], reports)
    )
    assert main(["models", "verify"]) == 0
    out = capsys.readouterr().out
    assert "model.bin: upstream-verified" in out
    assert "other.bin: TOFU" in out
    assert "voice assets OK: 1 upstream-verified, 1 TOFU" in out


# ---------------------------------------------------------------- record set
def test_phrase_list_requirements() -> None:
    assert len(COMMAND_PHRASES) == 40
    assert len({p.phrase_id for p in COMMAND_PHRASES}) == 40
    assert all("clean" in p.conditions for p in COMMAND_PHRASES)
    bg = [p for p in COMMAND_PHRASES if "background_media" in p.conditions]
    assert len([p for p in bg if p.background_media_kind == "instrumental_music"]) >= 6
    assert len([p for p in bg if p.background_media_kind == "speech_heavy"]) >= 6
    assert all(p.background_media_kind in MEDIA_KINDS for p in bg)
    assert sum("distance_2m" in p.conditions for p in COMMAND_PHRASES) >= 8
    texts = {p.text for p in COMMAND_PHRASES}
    for control in (
        "Stop speaking.",
        "Cancel the current command.",
        "Mute the microphone.",
    ):
        assert control in texts
    joined = " ".join(texts)
    for name in ("Bengaluru", "Hyderabad", "Kochi", "Rohan"):
        assert name in joined
    assert "report_2026_final.csv" in joined
    assert "two point four" in joined
    assert "fifty milliseconds" in joined
    table = format_phrase_table()
    assert "instrumental_music" in table and "speech_heavy" in table


def test_quality_checks_branches_and_override(tmp_path: Path) -> None:
    def failed(samples: np.ndarray, code: str, sr: int = SR) -> bool:
        checks = analyze_take_quality(samples, sr)
        match = [c for c in checks if c["code"] == code]
        assert match, code
        if not match[0]["passed"]:
            assert match[0]["advice"]
        return not match[0]["passed"]

    assert failed(np.zeros(0, dtype=np.float32), "empty_or_too_short")
    assert failed(np.zeros(100, dtype=np.float32), "empty_or_too_short")
    assert failed(_speech(9.0), "too_long")
    assert failed(np.ones(SR, dtype=np.float32), "clipping")
    assert failed(np.full(SR, 1e-5, dtype=np.float32), "quiet_rms")
    dropout = np.concatenate(
        [_speech(0.3), np.zeros(int(0.03 * SR), dtype=np.float32), _speech(0.3)]
    )
    assert failed(dropout, "dropout_zero_runs")
    good = _speech(1.0)
    assert all(c["passed"] for c in analyze_take_quality(good, SR))

    # Recorder warns but still allows the user to override and accept.
    factory = _SequenceCaptureFactory([np.zeros(100, dtype=np.float32)])
    out: list[str] = []
    inputs = _Inputs(["a"])
    rec = VoiceCommandRecorder(
        record_dir=tmp_path / "rec",
        phrases=COMMAND_PHRASES[:1],
        capture_factory=factory,
        player=_FakePlayer(),
        input_fn=inputs,
        output_fn=out.append,
        sleep_fn=lambda _s: None,
        countdown_s=0,
        only_condition="clean",
    )
    summary = rec.run()
    assert summary.accepted == 1
    text = "\n".join(out)
    assert "WARN" in text
    assert "empty_or_too_short" in text
    manifest = load_manifest(tmp_path / "rec")
    assert manifest["takes"][0]["quality_ok"] is False


def test_recorder_accept_schema_modes_and_resume(tmp_path: Path) -> None:
    record_dir = tmp_path / "voice_commands"
    record_dir.mkdir(mode=0o755)
    os.chmod(record_dir, 0o755)
    player = _FakePlayer()
    factory = _SequenceCaptureFactory([_utterance()])
    inputs = _Inputs(["a"])
    out: list[str] = []
    rec = VoiceCommandRecorder(
        record_dir=record_dir,
        device_name="fake-mic",
        phrases=COMMAND_PHRASES[:1],
        capture_factory=factory,
        player=player,
        input_fn=inputs,
        output_fn=out.append,
        sleep_fn=lambda _s: None,
        countdown_s=0,
        only_condition="clean",
    )
    summary = rec.run()
    assert summary.accepted == 1
    assert len(player.played) == 1
    assert record_dir.stat().st_mode & 0o777 == 0o700
    manifest_path = record_dir / "manifest.json"
    assert manifest_path.stat().st_mode & 0o777 == 0o600
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "rei.voice_commands/2"
    assert manifest["sample_rate"] == SR
    entry = manifest["takes"][0]
    for key in (
        "id",
        "text",
        "condition",
        "take",
        "device_name",
        "sample_rate",
        "duration_s",
        "rms_dbfs",
        "peak_dbfs",
        "recorded_utc",
        "noise_reference",
        "quality_checks",
    ):
        assert key in entry, key
    assert entry["id"] == COMMAND_PHRASES[0].phrase_id
    assert entry["device_name"] == "fake-mic"
    assert entry["condition"] == "clean"
    assert entry["take"] == 1
    assert entry["recorded_utc"].endswith("+00:00")
    assert entry["noise_reference"] is None
    assert entry["quality_ok"] is True
    assert entry["wav"].startswith("001_")
    wav_path = record_dir / entry["wav"]
    assert wav_path.exists()
    assert wav_path.stat().st_mode & 0o777 == 0o600

    # Resume: already accepted phrase is skipped without touching capture.
    def explode():
        raise AssertionError("resume must not capture accepted phrase")

    out2: list[str] = []
    rec2 = VoiceCommandRecorder(
        record_dir=record_dir,
        device_name="fake-mic",
        phrases=COMMAND_PHRASES[:1],
        capture_factory=explode,
        player=_FakePlayer(),
        input_fn=_Inputs([]),
        output_fn=out2.append,
        sleep_fn=lambda _s: None,
        countdown_s=0,
        only_condition="clean",
    )
    summary2 = rec2.run()
    assert summary2.skipped == 1 and summary2.accepted == 0
    assert any("already accepted" in line for line in out2)

    # Existing accepted take is never overwritten: confirm=no skips; yes adds take 2.
    out3: list[str] = []
    rec3 = VoiceCommandRecorder(
        record_dir=record_dir,
        device_name="fake-mic",
        phrases=COMMAND_PHRASES[:1],
        capture_factory=_SequenceCaptureFactory([_utterance()]),
        player=_FakePlayer(),
        input_fn=_Inputs(["n"]),
        output_fn=out3.append,
        sleep_fn=lambda _s: None,
        countdown_s=0,
        only_condition="clean",
        redo_accepted=True,
    )
    assert rec3.run().skipped == 1

    out4: list[str] = []
    rec4 = VoiceCommandRecorder(
        record_dir=record_dir,
        device_name="fake-mic",
        phrases=COMMAND_PHRASES[:1],
        capture_factory=_SequenceCaptureFactory([_utterance()]),
        player=_FakePlayer(),
        input_fn=_Inputs(["y", "a"]),
        output_fn=out4.append,
        sleep_fn=lambda _s: None,
        countdown_s=0,
        only_condition="clean",
        redo_accepted=True,
    )
    s4 = rec4.run()
    assert s4.redo_requests == 1 and s4.accepted == 1
    manifest2 = load_manifest(record_dir)
    assert len(manifest2["takes"]) == 2
    assert manifest2["takes"][0]["wav"] != manifest2["takes"][1]["wav"]
    assert manifest2["takes"][1]["take"] == 2
    assert (record_dir / manifest2["takes"][0]["wav"]).exists()


def test_recorder_redo_skip_quit_flows(tmp_path: Path) -> None:
    # Redo then accept: first take too short is discarded, second saved.
    out: list[str] = []
    rec = VoiceCommandRecorder(
        record_dir=tmp_path / "redo",
        phrases=COMMAND_PHRASES[:1],
        capture_factory=_SequenceCaptureFactory(
            [np.zeros(100, dtype=np.float32), _utterance()]
        ),
        player=_FakePlayer(),
        input_fn=_Inputs(["r", "a"]),
        output_fn=out.append,
        sleep_fn=lambda _s: None,
        countdown_s=0,
        only_condition="clean",
    )
    assert rec.run().accepted == 1
    assert "Redoing take" in "\n".join(out)
    assert len(load_manifest(tmp_path / "redo")["takes"]) == 1

    # Skip.
    rec_skip = VoiceCommandRecorder(
        record_dir=tmp_path / "skip",
        phrases=COMMAND_PHRASES[:1],
        capture_factory=_SequenceCaptureFactory([_utterance()]),
        player=_FakePlayer(),
        input_fn=_Inputs(["s"]),
        output_fn=lambda _s: None,
        sleep_fn=lambda _s: None,
        countdown_s=0,
        only_condition="clean",
    )
    s = rec_skip.run()
    assert s.skipped == 1 and not (tmp_path / "skip" / "manifest.json").exists()

    # Quit early after first accepted take.
    rec_quit = VoiceCommandRecorder(
        record_dir=tmp_path / "quit",
        phrases=COMMAND_PHRASES[:2],
        capture_factory=_SequenceCaptureFactory([_utterance(), _utterance()]),
        player=_FakePlayer(),
        input_fn=_Inputs(["a", "q"]),
        output_fn=lambda _s: None,
        sleep_fn=lambda _s: None,
        countdown_s=0,
        only_condition="clean",
    )
    sq = rec_quit.run()
    assert sq.quit_early is True and sq.accepted == 1
    assert len(load_manifest(tmp_path / "quit")["takes"]) == 1


def test_recorder_background_media_noise_ref_and_conditions(tmp_path: Path) -> None:
    phrase = next(
        p
        for p in COMMAND_PHRASES
        if p.background_media_kind == "instrumental_music"
    )
    noise = 0.005 * _speech(5.0, amp=1.0)
    out: list[str] = []
    rec = VoiceCommandRecorder(
        record_dir=tmp_path / "bg",
        device_name="usb-mic",
        phrases=[phrase],
        capture_factory=_SequenceCaptureFactory([noise, _utterance()]),
        player=_FakePlayer(),
        input_fn=_Inputs(["", "a"]),
        output_fn=out.append,
        sleep_fn=lambda _s: None,
        countdown_s=0,
        noise_ref_seconds=5.0,
        only_condition="instrumental_music",
    )
    summary = rec.run()
    assert summary.accepted == 1
    text = "\n".join(out)
    assert "instrumental music" in text
    assert "5 s noise-only reference" in text
    manifest = load_manifest(tmp_path / "bg")
    entry = manifest["takes"][0]
    assert entry["condition"] == "background_media"
    assert entry["media_kind"] == "instrumental_music"
    assert entry["noise_reference"] is not None
    ref_path = tmp_path / "bg" / entry["noise_reference"]
    assert ref_path.exists()
    assert ref_path.stat().st_mode & 0o777 == 0o600
    assert entry["snr_estimate_db"] is not None
    import soundfile as sf

    ref_audio, ref_sr = sf.read(ref_path, dtype="float32")
    assert ref_sr == SR and len(ref_audio) == 5 * SR

    speech_phrase = next(
        p for p in COMMAND_PHRASES if p.background_media_kind == "speech_heavy"
    )
    out2: list[str] = []
    rec2 = VoiceCommandRecorder(
        record_dir=tmp_path / "bg2",
        phrases=[speech_phrase],
        capture_factory=_SequenceCaptureFactory([noise, _utterance()]),
        player=_FakePlayer(),
        input_fn=_Inputs(["", "a"]),
        output_fn=out2.append,
        sleep_fn=lambda _s: None,
        countdown_s=0,
        noise_ref_seconds=5.0,
        only_condition="speech_heavy",
    )
    assert rec2.run().accepted == 1
    assert "speech-heavy" in "\n".join(out2)
    assert load_manifest(tmp_path / "bg2")["takes"][0]["media_kind"] == "speech_heavy"


def test_recorder_distance_condition_and_invalid_condition(tmp_path: Path) -> None:
    phrase = next(p for p in COMMAND_PHRASES if "distance_2m" in p.conditions)
    out: list[str] = []
    rec = VoiceCommandRecorder(
        record_dir=tmp_path / "dist",
        phrases=[phrase],
        capture_factory=_SequenceCaptureFactory([_utterance()]),
        player=_FakePlayer(),
        input_fn=_Inputs(["", "a"]),
        output_fn=out.append,
        sleep_fn=lambda _s: None,
        countdown_s=0,
        only_condition="distance_2m",
    )
    assert rec.run().accepted == 1
    assert "2 metres" in "\n".join(out)
    assert load_manifest(tmp_path / "dist")["takes"][0]["condition"] == "distance_2m"

    bad = VoiceCommandRecorder(
        record_dir=tmp_path / "bad",
        only_condition="loud",
        capture_factory=_SequenceCaptureFactory([]),
        input_fn=_Inputs([]),
        output_fn=lambda _s: None,
    )
    with pytest.raises(ValueError, match="only-condition"):
        bad.run()


def test_resolve_input_device_by_name(monkeypatch) -> None:
    fake_sd = types.SimpleNamespace(
        query_devices=lambda: [
            {"name": "HDA Intel", "max_input_channels": 0},
            {"name": "USB Microphone", "max_input_channels": 1},
            {"name": "Webcam", "max_input_channels": 1},
        ]
    )
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)
    assert resolve_input_device("default") == (None, "default")
    idx, name = resolve_input_device("usb mic")
    assert idx == 1 and name == "USB Microphone"
    with pytest.raises(ValueError, match="not found"):
        resolve_input_device("nonexistent")


def test_cli_record_set_run_and_list(tmp_path: Path, monkeypatch, capsys) -> None:
    from rei.assistant.cli import main
    from rei.assistant.voice import record_set

    assert main(["record-set", "list"]) == 0
    out = capsys.readouterr().out
    assert "app_01" in out and "q_06" in out

    captured: dict[str, object] = {}

    class FakeRecorder:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def run(self):
            return record_set.RecorderSummary(
                accepted=1, skipped=2, redo_requests=3, quit_early=False
            )

    monkeypatch.setattr(record_set, "VoiceCommandRecorder", FakeRecorder)
    assert (
        main(
            [
                "record-set",
                "run",
                "--out-dir",
                str(tmp_path / "out"),
                "--device",
                "USB Mic",
                "--only-condition",
                "clean",
                "--countdown",
                "0",
                "--redo-accepted",
            ]
        )
        == 0
    )
    text = capsys.readouterr().out
    assert "accepted=1 skipped=2 redo=3 quit_early=False" in text
    assert captured["device_name"] == "USB Mic"
    assert captured["only_condition"] == "clean"
    assert captured["redo_accepted"] is True
    assert captured["countdown_s"] == 0.0
