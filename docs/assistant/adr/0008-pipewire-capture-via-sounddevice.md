# ADR-0008: Audio capture/playback through sounddevice on PipeWire/PortAudio

- Status: Proposed (Stage 1; measure in A2)
- Date: 2026-12-22

## Context

The audited machine runs PipeWire 1.6.12 with WirePlumber 0.5.19 and the Pulse compatibility layer active (`pactl info`: "PulseAudio (on PipeWire 1.6.12)"). Default source is a 48 kHz stereo digital microphone; default sink is an Intel HDA speaker. `portaudio 19.7` is installed system-wide; `sounddevice` is not. The daemon needs low-jitter capture, device selection by stable name, hot-plug/device-loss detection, and fast stop for TTS playback (≤300 ms).

## Options

1. `sounddevice` (PortAudio) via `pipewire-pulse`; callback API; Python package (pure Python, system PortAudio).
2. Native `pw-record`/`pw-play` subprocesses parsing raw PCM.
3. Direct ALSA (`arecord`) — bypasses PipeWire routing/echo-cancel/volume.
4. Native PipeWire bindings (pyo/PipeWire C bindings) — extra C dependency/build.

## Decision

Recommended: `sounddevice` behind `AudioCapture`/`AudioOutput` ports (lazy `voice` extra), using PortAudio's Pulse backend to PipeWire. Device resolved by stable `node.name`/description with fallback to default, configurable; 16 kHz mono internal format (PipeWire resamples or streaming resampler); callback thread only writes to a preallocated bounded ring buffer; daemon loop consumes frames; device-loss triggers an event and recovery. Fallback if wheel/latency issues: `pw-record`/`pw-play` subprocess adapter (pure stdlib). Measure callback jitter, start/stop latency, and device naming on this machine in A2 before locking.

## Consequences

- Easy device enumeration and callback API; one extra pip package + existing system PortAudio.
- Half-duplex gating can be implemented by reading/writing streams; AEC requires PipeWire virtual source, not PortAudio itself.
- `sounddevice` wheel availability on 3.13 pending (pure-Python package likely fine).

## Evidence

`pactl info`: PipeWire 1.6.12 pulse server, default spec 48 kHz; `pactl list sources`: `alsa_input...HiFi__Mic1__source` ("Digital Microphone", s32le 2ch 48000Hz); `pacman -Q portaudio` -> 19.7.0-4.1; `command -v sounddevice` not applicable, `python3.13 -c "import sounddevice"` -> ModuleNotFoundError.
