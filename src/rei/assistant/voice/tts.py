"""Isolated-process Piper TTS adapter (no `import piper` anywhere in src/rei/)."""

from __future__ import annotations

import os
import select
import shutil
import subprocess
import threading
import time
import wave
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Protocol

from ..config.paths import ensure_private_dir
from .speech_renderer import render_for_speech, split_sentences

DEFAULT_PIPER_BIN = Path.home() / ".local/share/rei/tools/piper/venv/bin/piper"
DEFAULT_VOICE_DIR = Path.home() / ".local/share/rei/models/piper"


class TtsAdapter(Protocol):
    def speak(self, text: str) -> float: ...
    def stop(self) -> float: ...


class FakeTts:
    """Hardware-free TTS stub recording spoken sentences."""

    def __init__(self) -> None:
        self.spoken: list[str] = []
        self.stopped = False

    def speak(self, text: str) -> float:
        self.stopped = False
        rendered = render_for_speech(text)
        for sent in split_sentences(rendered):
            self.spoken.append(sent)
        return 0.001

    def stop(self) -> float:
        self.stopped = True
        return 0.001


class _PcmPlayer(Protocol):
    def write(self, chunk: bytes) -> None: ...
    def finish(self) -> None: ...
    def terminate(self) -> None: ...


class _PwPlayPlayer:
    """Streams raw s16le mono PCM to PipeWire's ``pw-play``."""

    def __init__(self, sample_rate: int) -> None:
        pw_play = shutil.which("pw-play")
        if not pw_play:
            raise FileNotFoundError("pw-play not found")
        self._proc = subprocess.Popen(
            [
                pw_play,
                "--rate",
                str(sample_rate),
                "--channels",
                "1",
                "--format",
                "s16",
                "-",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def write(self, chunk: bytes) -> None:
        proc = self._proc
        if proc.poll() is not None or proc.stdin is None:
            return
        try:
            proc.stdin.write(chunk)
            proc.stdin.flush()
        except (BrokenPipeError, OSError):
            return

    def finish(self) -> None:
        proc = self._proc
        try:
            if proc.stdin is not None and not proc.stdin.closed:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            self.terminate()

    def terminate(self) -> None:
        proc = self._proc
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=0.25)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=0.1)


class _SoundDevicePlayer:
    """Fallback streaming player using a raw sounddevice output stream."""

    def __init__(self, sample_rate: int) -> None:
        import sounddevice as sd

        self._stream = sd.RawOutputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="int16",
        )
        self._stream.start()

    def write(self, chunk: bytes) -> None:
        self._stream.write(chunk)

    def finish(self) -> None:
        try:
            self._stream.stop()
            self._stream.close()
        except Exception:  # noqa: BLE001 - best effort audio cleanup
            self._stream = None

    def terminate(self) -> None:
        self.finish()


PlayerFactory = Callable[[int], _PcmPlayer]


class IsolatedPiperTts:
    """Resident Piper subprocess across a stdin/stdout boundary (GPL isolation).

    The voice model is loaded once per process lifetime. Input text is written
    line-by-line to stdin; raw PCM (s16le mono) is read from stdout and streamed
    to the audio sink as it arrives instead of spawning one Piper process per
    utterance.
    """

    def __init__(
        self,
        model_onnx: Path,
        *,
        piper_bin: Path = DEFAULT_PIPER_BIN,
        output_sample_rate: int = 22050,
        idle_timeout_s: float = 0.20,
        startup_timeout_s: float = 60.0,
        play_audio: bool = True,
        player_factory: PlayerFactory | None = None,
    ) -> None:
        self.model_onnx = Path(model_onnx)
        self.piper_bin = Path(piper_bin)
        self.output_sample_rate = output_sample_rate
        self.idle_timeout_s = idle_timeout_s
        self.startup_timeout_s = startup_timeout_s
        self.play_audio = play_audio
        self._player_factory = player_factory
        self._cancel = threading.Event()
        self._proc: subprocess.Popen[bytes] | None = None
        self._proc_lock = threading.Lock()
        self._request_lock = threading.Lock()
        self._player_lock = threading.Lock()
        self._player: _PcmPlayer | None = None
        self._stderr_tail: list[str] = []
        self._stderr_thread: threading.Thread | None = None
        self.spawn_count = 0

    # ------------------------------------------------------------- lifecycle
    def _check_prereqs(self) -> None:
        if not self.piper_bin.exists():
            raise FileNotFoundError(
                f"Isolated Piper binary not found at {self.piper_bin}."
            )
        if not self.model_onnx.exists():
            raise FileNotFoundError(
                f"Piper voice model not found at {self.model_onnx}. "
                "Run: rei-assistant models fetch piper-kristin"
            )

    def _drain_stderr(self, proc: subprocess.Popen[bytes]) -> None:
        stream = proc.stderr
        if stream is None:
            return
        for raw in iter(stream.readline, b""):
            line = raw.decode("utf-8", "replace").rstrip()
            if line:
                self._stderr_tail.append(line)
                del self._stderr_tail[:-20]

    def _ensure_process(self) -> subprocess.Popen[bytes]:
        with self._proc_lock:
            proc = self._proc
            if proc is not None and proc.poll() is None:
                return proc
            self._check_prereqs()
            self._stderr_tail.clear()
            proc = subprocess.Popen(
                [
                    str(self.piper_bin),
                    "--model",
                    str(self.model_onnx),
                    "--output-raw",
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
            )
            self._proc = proc
            self.spawn_count += 1
            self._stderr_thread = threading.Thread(
                target=self._drain_stderr,
                args=(proc,),
                daemon=True,
                name="rei-piper-stderr",
            )
            self._stderr_thread.start()
            return proc

    def _terminate_process(self) -> None:
        with self._proc_lock:
            proc = self._proc
            self._proc = None
        if proc is None:
            return
        for stream in (proc.stdin, proc.stdout):
            try:
                if stream is not None:
                    stream.close()
            except OSError:
                pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=0.2)

    def close(self) -> None:
        """Terminate the resident Piper process."""
        self._cancel.set()
        self._terminate_player()
        self._terminate_process()

    # --------------------------------------------------------------- process
    def _error_tail(self) -> str:
        return " | ".join(self._stderr_tail[-4:]) or "no stderr output"

    def _send_line(self, proc: subprocess.Popen[bytes], text: str) -> None:
        if proc.stdin is None:
            raise RuntimeError("Piper stdin is unavailable")
        try:
            proc.stdin.write((text.strip() + "\n").encode("utf-8"))
            proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise RuntimeError(
                f"Piper rejected input (rc={proc.poll()}): {self._error_tail()}"
            ) from exc

    def _read_response(self, proc: subprocess.Popen[bytes]) -> Iterator[bytes]:
        """Yield raw PCM chunks for one input line until Piper becomes idle."""
        if proc.stdout is None:
            raise RuntimeError("Piper stdout is unavailable")
        fd = proc.stdout.fileno()
        got_any = False
        start = time.monotonic()
        last_data = start
        while not self._cancel.is_set():
            now = time.monotonic()
            if not got_any:
                wait = min(0.05, max(0.0, self.startup_timeout_s - (now - start)))
                if now - start >= self.startup_timeout_s:
                    raise TimeoutError(
                        f"Piper produced no audio within {self.startup_timeout_s:g}s"
                    )
            else:
                idle_left = self.idle_timeout_s - (now - last_data)
                if idle_left <= 0:
                    return
                wait = min(0.05, idle_left)
            ready, _, _ = select.select([fd], [], [], wait)
            if not ready:
                continue
            try:
                chunk = os.read(fd, 65536)
            except OSError:
                chunk = b""
            if not chunk:
                rc = proc.poll()
                if rc is not None:
                    if rc != 0 and not got_any:
                        raise RuntimeError(
                            f"Piper failed (rc={rc}): {self._error_tail()}"
                        )
                    return
                # No data yet but process still alive: keep waiting.
                if got_any:
                    time.sleep(0.01)
                continue
            got_any = True
            last_data = time.monotonic()
            yield chunk

    # ---------------------------------------------------------------- player
    def _make_player(self) -> _PcmPlayer | None:
        if not self.play_audio:
            return None
        with self._player_lock:
            if self._player_factory is not None:
                self._player = self._player_factory(self.output_sample_rate)
            elif shutil.which("pw-play"):
                self._player = _PwPlayPlayer(self.output_sample_rate)
            else:
                self._player = _SoundDevicePlayer(self.output_sample_rate)
            return self._player

    def _write_player(self, chunk: bytes) -> None:
        with self._player_lock:
            player = self._player
        if player is not None:
            player.write(chunk)

    def _finish_player(self) -> None:
        with self._player_lock:
            player = self._player
            self._player = None
        if player is not None:
            player.finish()

    def _terminate_player(self) -> None:
        with self._player_lock:
            player = self._player
            self._player = None
        if player is not None:
            player.terminate()

    # ------------------------------------------------------------- public API
    def synthesize_wav(self, text: str, out_wav: Path) -> float:
        """Synthesize text to a 16-bit mono WAV using the resident process."""
        out_wav = Path(out_wav)
        ensure_private_dir(out_wav.parent)
        t0 = time.perf_counter()
        with self._request_lock:
            self._cancel.clear()
            proc = self._ensure_process()
            self._send_line(proc, text)
            pcm = bytearray()
            for chunk in self._read_response(proc):
                pcm.extend(chunk)
                if self._cancel.is_set():
                    self._terminate_process()
                    break
        with wave.open(str(out_wav), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(self.output_sample_rate)
            wav.writeframes(bytes(pcm))
        os.chmod(out_wav, 0o600)
        return time.perf_counter() - t0

    def speak(self, text: str) -> float:
        """Stream speech; returns time-to-first-audio in seconds."""
        self._cancel.clear()
        rendered = render_for_speech(text)
        sentences = split_sentences(rendered)
        if not sentences:
            return 0.0
        t0 = time.perf_counter()
        first_audio_s = 0.0
        got_first = False
        with self._request_lock:
            try:
                proc = self._ensure_process()
                self._make_player()
                for sentence in sentences:
                    if self._cancel.is_set():
                        break
                    self._send_line(proc, sentence)
                    for chunk in self._read_response(proc):
                        if self._cancel.is_set():
                            break
                        if not got_first:
                            first_audio_s = time.perf_counter() - t0
                            got_first = True
                        self._write_player(chunk)
                    if self._cancel.is_set():
                        break
            finally:
                self._finish_player()
                if self._cancel.is_set():
                    self._terminate_process()
        return first_audio_s

    def stop(self) -> float:
        """Interrupt active playback and return stop-to-silence latency in seconds."""
        t0 = time.perf_counter()
        self._cancel.set()
        self._terminate_player()
        if self._proc is not None:
            self._terminate_process()
        return time.perf_counter() - t0
