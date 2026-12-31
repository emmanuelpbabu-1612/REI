"""Audio capture, stereo downmix, stateful polyphase resampler, and mic indicator."""

from __future__ import annotations

import json
import math
import os
import queue
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from ..config.paths import ensure_private_dir


def downmix_to_mono(samples: np.ndarray) -> np.ndarray:
    """Downmix mono or stereo/multichannel audio to float32 mono."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 1:
        return arr.copy()
    if arr.ndim == 2:
        if arr.shape[1] == 0:
            raise ValueError("audio has zero channels")
        if arr.shape[1] == 1:
            return arr[:, 0].copy()
        return np.mean(arr, axis=1, dtype=np.float32)
    raise ValueError(f"unsupported audio ndim: {arr.ndim}")


class StreamingResampler:
    """Block-size-invariant streaming polyphase resampler (rational rate ratio)."""

    def __init__(self, orig_rate: int, target_rate: int) -> None:
        if orig_rate <= 0 or target_rate <= 0:
            raise ValueError("sample rates must be positive")
        self.orig_rate = orig_rate
        self.target_rate = target_rate
        g = math.gcd(orig_rate, target_rate)
        self.up = target_rate // g
        self.down = orig_rate // g
        # Store exact whole-block multiples of ``down`` samples to guarantee block invariance.
        self._buf = np.empty(0, dtype=np.float32)

    def reset(self) -> None:
        self._buf = np.empty(0, dtype=np.float32)

    def process(self, chunk: np.ndarray) -> np.ndarray:
        arr = downmix_to_mono(chunk)
        if arr.size == 0:
            return np.empty(0, dtype=np.float32)
        if self.orig_rate == self.target_rate:
            return arr
        combined = arr if self._buf.size == 0 else np.concatenate([self._buf, arr])
        usable = (combined.size // self.down) * self.down
        if usable == 0:
            self._buf = combined
            return np.empty(0, dtype=np.float32)
        head = combined[:usable]
        self._buf = combined[usable:].copy()
        return np.asarray(resample_poly(head, self.up, self.down), dtype=np.float32)


@dataclass
class MicIndicator:
    """Writes live-mic state file and sends desktop notifications on start/stop."""

    state_file: Path
    notify: bool = True

    def _send_notification(self, title: str, body: str) -> None:
        if not self.notify or not shutil.which("notify-send"):
            return
        try:
            subprocess.run(
                ["notify-send", "-a", "rei-assistant", title, body],
                capture_output=True,
                timeout=2,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            pass

    def set_live(self, live: bool, *, muted: bool = False) -> None:
        ensure_private_dir(self.state_file.parent)
        payload = {"mic_live": bool(live), "muted": bool(muted)}
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.chmod(tmp, 0o600)
        os.replace(tmp, self.state_file)
        if live and not muted:
            self._send_notification("REI Assistant", "Microphone is LIVE")
        elif muted:
            self._send_notification("REI Assistant", "Microphone MUTED")
        else:
            self._send_notification("REI Assistant", "Microphone stopped")


class FakeCapture:
    """Hardware-free capture adapter feeding arrays in fixed-size blocks."""

    def __init__(self, samples: np.ndarray, sample_rate: int = 16000, block_size: int = 320) -> None:
        self.samples = downmix_to_mono(samples)
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.cursor = 0
        self.overflow_count = 0
        self.is_open = False
        self.muted = False

    def start(self) -> None:
        if self.muted:
            raise RuntimeError("microphone is hard-muted")
        self.is_open = True

    def stop(self) -> None:
        self.is_open = False

    def mute(self) -> None:
        self.muted = True
        self.stop()

    def unmute(self) -> None:
        self.muted = False

    def read_block(self) -> np.ndarray | None:
        if not self.is_open or self.cursor >= self.samples.size:
            return None
        end = min(self.cursor + self.block_size, self.samples.size)
        blk = self.samples[self.cursor : end].copy()
        self.cursor = end
        return blk


class SoundDeviceCapture:
    """Low-overhead sounddevice capture with non-allocating ring-buffer callback."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        channels: int = 1,
        block_size: int = 320,
        device: str | int | None = None,
        queue_maxsize: int = 128,
        indicator: MicIndicator | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self.block_size = block_size
        self.device = device
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=queue_maxsize)
        self._ring = np.zeros((queue_maxsize, block_size), dtype=np.float32)
        self._ring_idx = 0
        self.overflow_count = 0
        self.muted = False
        self._stream = None
        self.indicator = indicator

    def _callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        del time_info
        if status:
            self.overflow_count += 1
        slot = self._ring[self._ring_idx]
        n = min(frames, slot.shape[0])
        if indata.ndim == 2 and indata.shape[1] > 1:
            np.mean(indata[:n], axis=1, out=slot[:n])
        else:
            slot[:n] = indata[:n, 0] if indata.ndim == 2 else indata[:n]
        self._ring_idx = (self._ring_idx + 1) % self._ring.shape[0]
        try:
            self._queue.put_nowait(slot[:n])
        except queue.Full:
            self.overflow_count += 1

    def start(self) -> None:
        if self.muted:
            raise RuntimeError("microphone is hard-muted")
        import sounddevice as sd

        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            blocksize=self.block_size,
            dtype="float32",
            device=self.device,
            callback=self._callback,
        )
        self._stream.start()
        if self.indicator:
            self.indicator.set_live(True, muted=False)

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None
        if self.indicator:
            self.indicator.set_live(False, muted=self.muted)

    def mute(self) -> None:
        self.muted = True
        self.stop()

    def unmute(self) -> None:
        self.muted = False

    def read_block(self, timeout: float = 0.2) -> np.ndarray | None:
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None
