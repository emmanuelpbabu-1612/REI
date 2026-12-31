"""Curated 40-phrase command set and resumable local interactive recorder."""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from ..config.paths import ensure_private_dir
from .endpointing import Endpointer, EndpointerConfig, UtteranceEvent
from .streaming_vad import StreamingVAD, StreamingVADConfig


@dataclass(frozen=True)
class CommandPhrase:
    phrase_id: str
    category: str
    text: str
    conditions: tuple[str, ...]  # subset of ("clean", "background_media", "distance_2m")
    background_media_kind: str | None = None  # "instrumental_music" | "speech_heavy"


# 40 curated phrases: apps, files/folders, dev/tests, media, system info, questions.
# Includes Indian-English place/person names, filenames with underscores/digits,
# a spoken version number, and a spoken number+unit. Includes control phrases:
# "Stop speaking.", "Cancel the current command.", "Mute the microphone."
COMMAND_PHRASES: tuple[CommandPhrase, ...] = (
    # Applications (7)
    CommandPhrase(
        "app_01", "applications", "Open Firefox.", ("clean", "background_media"),
        "instrumental_music",
    ),
    CommandPhrase("app_02", "applications", "Launch VS Code.", ("clean", "distance_2m")),
    CommandPhrase("app_03", "applications", "Switch to the terminal workspace.", ("clean",)),
    CommandPhrase("app_04", "applications", "Open the file manager.", ("clean",)),
    CommandPhrase(
        "app_05", "applications", "Close the active browser tab.", ("clean", "background_media"),
        "speech_heavy",
    ),
    CommandPhrase("app_06", "applications", "Start Obsidian notes.", ("clean",)),
    CommandPhrase("app_07", "applications", "Show open windows in Niri.", ("clean", "distance_2m")),
    # Files and folders (7)
    CommandPhrase(
        "file_01", "files", "Create a note called sprint_plan.", ("clean", "background_media"),
        "instrumental_music",
    ),
    CommandPhrase("file_02", "files", "Read the README file.", ("clean",)),
    CommandPhrase("file_03", "files", "List Python files in the src directory.", ("clean", "distance_2m")),
    CommandPhrase("file_04", "files", "Show the contents of pyproject dot toml.", ("clean",)),
    CommandPhrase(
        "file_05", "files", "Search my workspace for PipeWire.", ("clean", "background_media"),
        "speech_heavy",
    ),
    CommandPhrase("file_06", "files", "Delete the temporary draft note.", ("clean",)),
    CommandPhrase("file_07", "files", "Open report_2026_final.csv.", ("clean",)),
    # Development / tests (8)
    CommandPhrase(
        "dev_01", "development", "Run pytest on the assistant tests.", ("clean", "background_media"),
        "instrumental_music",
    ),
    CommandPhrase(
        "dev_02", "development", "Check ruff lint status.", ("clean", "background_media"),
        "speech_heavy",
    ),
    CommandPhrase("dev_03", "development", "Show git status.", ("clean", "distance_2m")),
    CommandPhrase("dev_04", "development", "Inspect the last five git commits.", ("clean",)),
    CommandPhrase("dev_05", "development", "Open the REI evaluation package.", ("clean",)),
    CommandPhrase("dev_06", "development", "Verify the audit log hash chain.", ("clean",)),
    CommandPhrase("dev_07", "development", "Run rei assistant doctor.", ("clean", "distance_2m")),
    CommandPhrase("dev_08", "development", "Upgrade the project to version two point four.", ("clean",)),
    # Media (6)
    CommandPhrase(
        "media_01", "media", "Pause the music.", ("clean", "background_media"),
        "instrumental_music",
    ),
    CommandPhrase(
        "media_02", "media", "Resume playback.", ("clean", "background_media"),
        "instrumental_music",
    ),
    CommandPhrase("media_03", "media", "Skip to the next track.", ("clean", "distance_2m")),
    CommandPhrase(
        "media_04", "media", "Lower the volume by ten percent.", ("clean", "background_media"),
        "speech_heavy",
    ),
    CommandPhrase("media_05", "media", "Mute the microphone.", ("clean",)),
    CommandPhrase("media_06", "media", "What song is playing right now?", ("clean",)),
    # System info (6)
    CommandPhrase(
        "sys_01", "system", "What time is it?", ("clean", "background_media"),
        "speech_heavy",
    ),
    CommandPhrase("sys_02", "system", "Check available RAM.", ("clean", "distance_2m")),
    CommandPhrase("sys_03", "system", "Set a timer for twenty five minutes.", ("clean",)),
    CommandPhrase("sys_04", "system", "Check free disk space on home.", ("clean",)),
    CommandPhrase("sys_05", "system", "Is offline mode enabled?", ("clean",)),
    CommandPhrase(
        "sys_06", "system", "Stop speaking.", ("clean", "background_media"),
        "instrumental_music",
    ),
    # Questions / Indian-English names, acronyms and terms (6)
    CommandPhrase("q_01", "questions", "Book a cab to Kochi.", ("clean",)),
    CommandPhrase("q_02", "questions", "Convert fifty milliseconds to seconds.", ("clean",)),
    CommandPhrase("q_03", "questions", "Schedule a reminder for Bengaluru standup at ten AM.", ("clean", "distance_2m")),
    CommandPhrase("q_04", "questions", "Ask Rohan to review the deployment.", ("clean",)),
    CommandPhrase("q_05", "questions", "Find the next train to Hyderabad.", ("clean",)),
    CommandPhrase(
        "q_06", "questions", "Cancel the current command.", ("clean", "background_media"),
        "speech_heavy",
    ),
)

DEFAULT_RECORD_DIR = Path("data/local/voice_commands")
SAMPLE_RATE = 16000
MEDIA_KINDS = ("instrumental_music", "speech_heavy")


# ----------------------------------------------------------------- quality checks
@dataclass(frozen=True)
class QualityThresholds:
    min_duration_s: float = 0.4
    max_duration_s: float = 8.0
    clip_threshold: float = 0.99
    max_clip_fraction: float = 0.01
    min_rms_dbfs: float = -40.0
    zero_run_ms: float = 20.0


def rms_and_peak_dbfs(samples: np.ndarray) -> tuple[float, float]:
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        return -100.0, -100.0
    rms = float(np.sqrt(np.mean(arr * arr)))
    peak = float(np.max(np.abs(arr)))
    return (
        20.0 * math.log10(max(rms, 1e-5)),
        20.0 * math.log10(max(peak, 1e-5)),
    )


def _longest_zero_run_ms(samples: np.ndarray, sample_rate: int) -> float:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return 0.0
    zero = np.abs(arr) <= 1e-6
    if not bool(np.any(zero)):
        return 0.0
    # Pad with False so run boundaries are detected cleanly.
    padded = np.concatenate(([False], zero, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    longest = int(np.max(ends - starts)) if starts.size else 0
    return 1000.0 * longest / sample_rate if sample_rate else 0.0


def analyze_take_quality(
    samples: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    *,
    thresholds: QualityThresholds | None = None,
) -> list[dict[str, Any]]:
    """Advisory per-take quality checks; all warnings can be overridden."""
    cfg = thresholds or QualityThresholds()
    arr = np.asarray(samples, dtype=np.float32)
    duration = arr.size / sample_rate if sample_rate else 0.0
    rms_db, _peak_db = rms_and_peak_dbfs(arr)
    clip_fraction = (
        float(np.mean(np.abs(arr) >= cfg.clip_threshold)) if arr.size else 0.0
    )
    zero_run = _longest_zero_run_ms(arr, sample_rate)
    empty_or_short = arr.size == 0 or duration < cfg.min_duration_s
    return [
        {
            "code": "empty_or_too_short",
            "passed": not empty_or_short,
            "value": round(duration, 3),
            "threshold": cfg.min_duration_s,
            "advice": (
                "" if not empty_or_short
                else "no/short speech captured; redo and speak the full phrase"
            ),
        },
        {
            "code": "too_long",
            "passed": duration <= cfg.max_duration_s,
            "value": round(duration, 3),
            "threshold": cfg.max_duration_s,
            "advice": (
                "" if duration <= cfg.max_duration_s
                else "take is long; redo and say only the phrase"
            ),
        },
        {
            "code": "clipping",
            "passed": clip_fraction <= cfg.max_clip_fraction,
            "value": round(clip_fraction, 5),
            "threshold": cfg.max_clip_fraction,
            "advice": (
                "" if clip_fraction <= cfg.max_clip_fraction
                else "audio is clipping; move back or lower input gain"
            ),
        },
        {
            "code": "quiet_rms",
            "passed": rms_db >= cfg.min_rms_dbfs,
            "value": round(rms_db, 2),
            "threshold": cfg.min_rms_dbfs,
            "advice": (
                "" if rms_db >= cfg.min_rms_dbfs
                else "recording is very quiet; speak louder or move closer"
            ),
        },
        {
            "code": "dropout_zero_runs",
            "passed": zero_run < cfg.zero_run_ms,
            "value": round(zero_run, 2),
            "threshold": cfg.zero_run_ms,
            "advice": (
                "" if zero_run < cfg.zero_run_ms
                else "found a dropout/zero run; check microphone connection and redo"
            ),
        },
    ]


# ------------------------------------------------------------------- manifest
def _manifest_path(record_dir: Path) -> Path:
    return Path(record_dir) / "manifest.json"


def _write_json_private(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def load_manifest(record_dir: Path = DEFAULT_RECORD_DIR) -> dict:
    mpath = _manifest_path(Path(record_dir))
    if not mpath.exists():
        return {
            "schema_version": "rei.voice_commands/2",
            "sample_rate": SAMPLE_RATE,
            "takes": [],
        }
    return json.loads(mpath.read_text(encoding="utf-8"))


def _phrase_index(phrase: CommandPhrase, index: int | None) -> int:
    if index is not None:
        return index
    for i, item in enumerate(COMMAND_PHRASES, start=1):
        if item.phrase_id == phrase.phrase_id:
            return i
    return 1


def save_take(
    phrase: CommandPhrase,
    condition: str,
    samples: np.ndarray,
    *,
    record_dir: Path = DEFAULT_RECORD_DIR,
    sample_rate: int = SAMPLE_RATE,
    device_name: str = "unknown",
    media_kind: str | None = None,
    noise_ref_samples: np.ndarray | None = None,
    quality_checks: list[dict[str, Any]] | None = None,
    index: int | None = None,
    recorded_utc: str | None = None,
) -> Path:
    """Save one accepted 16 kHz mono WAV take and update manifest.json."""
    out_dir = ensure_private_dir(Path(record_dir))
    manifest = load_manifest(out_dir)
    existing = [
        t
        for t in manifest["takes"]
        if t["id"] == phrase.phrase_id
        and t["condition"] == condition
        and t.get("media_kind") == media_kind
    ]
    take_no = max((int(t.get("take", 0)) for t in existing), default=0) + 1
    number = _phrase_index(phrase, index)
    arr = np.asarray(samples, dtype=np.float32)
    rms_db, peak_db = rms_and_peak_dbfs(arr)
    checks = (
        quality_checks
        if quality_checks is not None
        else analyze_take_quality(arr, sample_rate)
    )
    while True:
        wav_name = f"{number:03d}_{phrase.phrase_id}_{condition}_take{take_no}.wav"
        wav_path = out_dir / wav_name
        if not wav_path.exists():
            break
        take_no += 1
    sf.write(wav_path, arr, sample_rate, subtype="PCM_16")
    os.chmod(wav_path, 0o600)

    noise_name: str | None = None
    snr_db: float | None = None
    if noise_ref_samples is not None:
        noise_arr = np.asarray(noise_ref_samples, dtype=np.float32)
        noise_name = (
            f"{number:03d}_{phrase.phrase_id}_{condition}"
            f"_noise_ref_take{take_no}.wav"
        )
        noise_path = out_dir / noise_name
        sf.write(noise_path, noise_arr, sample_rate, subtype="PCM_16")
        os.chmod(noise_path, 0o600)
        noise_rms, _ = rms_and_peak_dbfs(noise_arr)
        take_rms, _ = rms_and_peak_dbfs(arr)
        snr_db = round(take_rms - noise_rms, 2)

    entry: dict[str, Any] = {
        "id": phrase.phrase_id,
        "index": number,
        "category": phrase.category,
        "text": phrase.text,
        "condition": condition,
        "media_kind": media_kind,
        "take": take_no,
        "wav": wav_name,
        "device_name": device_name,
        "sample_rate": sample_rate,
        "duration_s": round(arr.size / sample_rate, 3),
        "rms_dbfs": round(rms_db, 2),
        "peak_dbfs": round(peak_db, 2),
        "recorded_utc": recorded_utc or datetime.now(UTC).isoformat(),
        "noise_reference": noise_name,
        "snr_estimate_db": snr_db,
        "quality_checks": checks,
        "quality_ok": all(bool(c.get("passed")) for c in checks),
    }
    manifest.setdefault("takes", []).append(entry)
    _write_json_private(_manifest_path(out_dir), manifest)
    return wav_path


def format_phrase_table(phrases: Iterable[CommandPhrase] = COMMAND_PHRASES) -> str:
    lines = [
        f"{'ID':<10} {'Category':<13} {'Conditions':<42} {'Phrase'}",
        "-" * 115,
    ]
    for p in phrases:
        conds = ",".join(p.conditions)
        if p.background_media_kind:
            conds += f"({p.background_media_kind})"
        lines.append(f"{p.phrase_id:<10} {p.category:<13} {conds:<42} {p.text}")
    return "\n".join(lines)


# -------------------------------------------------------------------- recorder
@dataclass
class RecorderSummary:
    accepted: int = 0
    skipped: int = 0
    redo_requests: int = 0
    quit_early: bool = False


def resolve_input_device(name: str) -> tuple[int | None, str]:
    """Resolve a microphone device by name (case-insensitive substring)."""
    cleaned = (name or "").strip()
    if not cleaned or cleaned.lower() == "default":
        return None, "default"
    import sounddevice as sd

    matches: list[tuple[int, str]] = []
    for idx, info in enumerate(sd.query_devices()):
        if int(info.get("max_input_channels", 0)) < 1:
            continue
        dev_name = str(info.get("name", ""))
        if cleaned.lower() in dev_name.lower():
            matches.append((idx, dev_name))
    if not matches:
        raise ValueError(
            f"input device {name!r} not found; query available devices with "
            "`python -c 'import sounddevice as sd; print(sd.query_devices())'`"
        )
    return matches[0]


class VoiceCommandRecorder:
    """Interactive, resumable local recorder for the command phrase set.

    No network calls are made and audio only leaves the capture callback to be
    written into the local git-ignored output directory.
    """

    def __init__(
        self,
        *,
        record_dir: Path = DEFAULT_RECORD_DIR,
        device_name: str = "default",
        phrases: Iterable[CommandPhrase] = COMMAND_PHRASES,
        capture_factory: Callable[[], Any] | None = None,
        player: Callable[[np.ndarray, int], None] | None = None,
        input_fn: Callable[[str], str] = input,
        output_fn: Callable[[str], None] = print,
        sleep_fn: Callable[[float], None] = time.sleep,
        countdown_s: float = 3.0,
        noise_ref_seconds: float = 5.0,
        only_condition: str | None = None,
        redo_accepted: bool = False,
        sample_rate: int = SAMPLE_RATE,
        max_capture_seconds: float = 20.0,
    ) -> None:
        self.record_dir = Path(record_dir)
        self.device_name = device_name
        self.phrases = tuple(phrases)
        self.capture_factory = capture_factory
        self.player = player
        self.input_fn = input_fn
        self.output_fn = output_fn
        self.sleep_fn = sleep_fn
        self.countdown_s = countdown_s
        self.noise_ref_seconds = noise_ref_seconds
        self.only_condition = only_condition
        self.redo_accepted = redo_accepted
        self.sample_rate = sample_rate
        self.max_capture_seconds = max_capture_seconds
        self.endpoint_config = EndpointerConfig(
            sample_rate=sample_rate,
            frame_ms=20,
            pre_roll_ms=300,
            onset_confirm_frames=2,
            trailing_silence_ms=700,
            min_utterance_ms=250,
            max_utterance_ms=15000,
        )
        self.vad_config = StreamingVADConfig(
            engine="energy",
            sample_rate=sample_rate,
            frame_ms=20,
            threshold_db=-35.0,
            smoothing_window=1,
            hangover_frames=0,
            min_segment_duration=0.0,
        )

    # -------------------------------------------------------------- helpers
    def _say(self, message: str) -> None:
        self.output_fn(message)

    def _ask(self, prompt: str) -> str:
        try:
            return self.input_fn(prompt)
        except (EOFError, KeyboardInterrupt):
            return "q"

    def _default_capture(self) -> Any:
        from .capture import MicIndicator, SoundDeviceCapture

        return SoundDeviceCapture(
            sample_rate=self.sample_rate,
            channels=1,
            device=self._device_index,
            indicator=MicIndicator(
                self.record_dir.parent / "mic_state.json", notify=False
            ),
        )

    def _new_capture(self) -> Any:
        factory = self.capture_factory or self._default_capture
        return factory()

    def _record_fixed(self, duration_s: float) -> np.ndarray:
        capture = self._new_capture()
        capture.start()
        chunks: list[np.ndarray] = []
        target = max(1, round(duration_s * self.sample_rate))
        total = 0
        try:
            while total < target:
                block = capture.read_block()
                if block is None:
                    break
                arr = np.asarray(block, dtype=np.float32).reshape(-1)
                chunks.append(arr)
                total += arr.size
        finally:
            capture.stop()
        if not chunks:
            return np.empty(0, dtype=np.float32)
        data = np.concatenate(chunks)
        return data[:target].astype(np.float32, copy=False)

    def _capture_utterance(self) -> UtteranceEvent | None:
        capture = self._new_capture()
        capture.start()
        vad = StreamingVAD(self.vad_config)
        ep = Endpointer(self.endpoint_config)
        frame_samples = self.endpoint_config.frame_samples
        carry = np.empty(0, dtype=np.float32)
        queued: list[np.ndarray] = []
        event: UtteranceEvent | None = None
        total_samples = 0
        max_samples = int(self.max_capture_seconds * self.sample_rate)
        try:
            while event is None and total_samples < max_samples:
                block = capture.read_block()
                if block is None:
                    break
                arr = np.asarray(block, dtype=np.float32).reshape(-1)
                total_samples += arr.size
                data = arr if carry.size == 0 else np.concatenate([carry, arr])
                n_frames = data.size // frame_samples
                for i in range(n_frames):
                    frame = data[i * frame_samples : (i + 1) * frame_samples]
                    queued.append(frame)
                    preds = vad.push(frame)
                    for pred in preds:
                        queued_frame = queued.pop(0)
                        event = ep.push_frame(queued_frame, bool(pred))
                        if event is not None:
                            break
                    if event is not None:
                        break
                carry = data[n_frames * frame_samples :].copy()
                if event is not None:
                    break
            if event is None:
                for pred in vad.flush():
                    if not queued:
                        break
                    queued_frame = queued.pop(0)
                    event = ep.push_frame(queued_frame, bool(pred))
                    if event is not None:
                        break
            if event is None:
                event = ep.flush()
        finally:
            capture.stop()
        return event

    def _countdown(self) -> None:
        if self.countdown_s <= 0:
            return
        seconds = math.ceil(self.countdown_s)
        for remaining in range(seconds, 0, -1):
            self._say(f"  starting in {remaining}...")
            self.sleep_fn(1.0 if seconds == self.countdown_s else self.countdown_s / seconds)

    def _selected_conditions(self) -> list[str]:
        if self.only_condition is None:
            return ["clean", "background_media", "distance_2m"]
        raw = self.only_condition.strip().lower()
        if raw in {"clean", "background_media", "distance_2m"}:
            return [raw]
        if raw in MEDIA_KINDS:
            return ["background_media"]
        raise ValueError(
            "--only-condition must be clean, background_media, distance_2m, "
            f"instrumental_music or speech_heavy (got {self.only_condition!r})"
        )

    def _condition_phrases(self, condition: str) -> list[tuple[int, CommandPhrase]]:
        selected: list[tuple[int, CommandPhrase]] = []
        for index, phrase in enumerate(self.phrases, start=1):
            if condition not in phrase.conditions:
                continue
            if (
                self.only_condition
                and self.only_condition.strip().lower() in MEDIA_KINDS
                and phrase.background_media_kind != self.only_condition.strip().lower()
            ):
                continue
            selected.append((index, phrase))
        return selected

    def _already_accepted(self, phrase: CommandPhrase, condition: str) -> bool:
        manifest_path = _manifest_path(self.record_dir)
        if not manifest_path.exists():
            return False
        manifest = load_manifest(self.record_dir)
        return any(
            t.get("id") == phrase.phrase_id
            and t.get("condition") == condition
            and (
                condition != "background_media"
                or t.get("media_kind") == phrase.background_media_kind
            )
            for t in manifest.get("takes", [])
        )

    def _format_quality(self, checks: list[dict[str, Any]]) -> list[str]:
        lines: list[str] = []
        for check in checks:
            mark = "ok" if check["passed"] else "WARN"
            line = (
                f"  [{mark}] {check['code']}: value={check['value']} "
                f"threshold={check['threshold']}"
            )
            if not check["passed"] and check.get("advice"):
                line += f" — {check['advice']}"
            lines.append(line)
        return lines

    def _playback(self, samples: np.ndarray) -> None:
        if samples.size == 0:
            return
        if self.player is not None:
            self.player(samples, self.sample_rate)
            return
        try:
            import sounddevice as sd

            sd.play(samples, self.sample_rate, blocking=True)
        except Exception as exc:  # noqa: BLE001 - playback is advisory
            self._say(f"  (playback unavailable: {exc})")

    # ------------------------------------------------------------------ flow
    def _record_one(
        self, index: int, phrase: CommandPhrase, condition: str
    ) -> str:
        while True:
            noise_ref: np.ndarray | None = None
            if condition == "background_media":
                kind = phrase.background_media_kind
                if kind == "instrumental_music":
                    self._say(
                        "Start instrumental music playback (no lyrics/speech) now."
                    )
                else:
                    self._say(
                        "Start speech-heavy audio playback (podcast, TV or talk) now."
                    )
                self._ask("Press Enter once the background audio is playing... ")
                self._say(
                    f"Recording {self.noise_ref_seconds:g} s noise-only reference "
                    "(stay quiet)..."
                )
                noise_ref = self._record_fixed(self.noise_ref_seconds)
                self._say("Noise reference recorded. Keep the background audio playing.")
            elif condition == "distance_2m":
                pass

            self._say(
                f"\nPhrase {index:03d} [{phrase.phrase_id}] ({condition}): "
                f"{phrase.text}"
            )
            self._countdown()
            self._say("Speak now...")
            event = self._capture_utterance()
            samples = (
                event.audio
                if event is not None
                else np.empty(0, dtype=np.float32)
            )
            checks = analyze_take_quality(samples, self.sample_rate)
            rms_db, peak_db = rms_and_peak_dbfs(samples)
            duration = samples.size / self.sample_rate
            self._say(
                f"Captured {duration:.2f} s RMS={rms_db:.1f} dBFS "
                f"peak={peak_db:.1f} dBFS reason="
                f"{event.reason if event is not None else 'no_speech'}"
            )
            for line in self._format_quality(checks):
                self._say(line)
            self._playback(samples)
            while True:
                answer = self._ask(
                    "Accept [a], redo [r], skip [s] or quit [q]? "
                ).strip().lower()
                if answer in {"", "a", "accept", "y", "yes"}:
                    save_take(
                        phrase,
                        condition,
                        samples,
                        record_dir=self.record_dir,
                        sample_rate=self.sample_rate,
                        device_name=self.device_name,
                        media_kind=(
                            phrase.background_media_kind
                            if condition == "background_media"
                            else None
                        ),
                        noise_ref_samples=noise_ref,
                        quality_checks=checks,
                        index=index,
                    )
                    self._say(
                        f"Saved take to {self.record_dir} "
                        f"(device={self.device_name})."
                    )
                    return "accepted"
                if answer in {"r", "redo"}:
                    self._say("Redoing take...")
                    break
                if answer in {"s", "skip"}:
                    self._say("Skipped.")
                    return "skipped"
                if answer in {"q", "quit"}:
                    self._say("Quit requested; accepted takes are saved.")
                    return "quit"
                self._say("Please answer a, r, s or q.")
            continue

    def run(self) -> RecorderSummary:
        ensure_private_dir(self.record_dir)
        if self.capture_factory is None:
            self._device_index, resolved_name = resolve_input_device(
                self.device_name
            )
            self.device_name = resolved_name
        else:
            self._device_index = None
        self._say(format_phrase_table(self.phrases))
        summary = RecorderSummary()
        conditions = self._selected_conditions()
        for condition in conditions:
            selected = self._condition_phrases(condition)
            if not selected:
                self._say(f"No phrases selected for condition {condition}.")
                continue
            if condition == "distance_2m":
                self._say(
                    "\nDistance 2m condition: move about 2 metres away from the "
                    "microphone."
                )
                self._ask("Press Enter when you are at ~2 m and ready... ")
            for index, phrase in selected:
                if self._already_accepted(phrase, condition):
                    if not self.redo_accepted:
                        self._say(
                            f"Skipping {phrase.phrase_id} ({condition}): "
                            "already accepted (resume)."
                        )
                        summary.skipped += 1
                        continue
                    confirm = self._ask(
                        f"Existing accepted take for {phrase.phrase_id} "
                        f"({condition}). Record another take without overwriting? "
                        "[y/N] "
                    ).strip().lower()
                    if confirm not in {"y", "yes"}:
                        summary.skipped += 1
                        continue
                    summary.redo_requests += 1
                outcome = self._record_one(index, phrase, condition)
                if outcome == "accepted":
                    summary.accepted += 1
                elif outcome == "skipped":
                    summary.skipped += 1
                else:
                    summary.quit_early = True
                    return summary
        return summary
