# ADR-0002: Target Python 3.13 for the assistant, with per-package 3.12 fallback

- Status: Accepted (user decision 2026-12-27; wheel metadata verified)
- Date: 2026-12-22

## Context

The repo declares `requires-python = ">=3.11"` and ruff `target-version = "py311"`; the project `.venv` is CPython 3.13.17; system Python is 3.14.10; 3.12.15 is also installed via uv. The brief states the project targets 3.13. Candidate audio/ML wheels may lag 3.13.

## Options

1. Keep everything on one Python 3.13 venv and require cp313 wheels for all extras.
2. Raise project `requires-python` to `>=3.13`.
3. Allow uv to manage a separate 3.12 environment for assistant extras that lack cp313 wheels, keeping existing VAD core unchanged.
4. Pin the whole project to 3.12.

## Decision

Use Python 3.13 for the primary/assistant venv. Do not change `requires-python` or ruff target in A1 without explicit approval. If the (pending) PyPI metadata query shows missing cp313 wheels for a required package, decide per package whether to (a) use a pure-Python fallback, (b) use a uv-managed 3.12 assistant environment, or (c) defer that feature. Never downgrade the existing VAD core's compatibility.

## Consequences

- Single interpreter preferred; fallback introduces a second environment and test matrix.
- Wheel availability is unverified until network permission (Open Question 1); offline cache had no candidate metadata and no candidate packages installed.
- Offline test runs use `--offline` to prevent hidden network access.

## Resolution (user decision, 2026-12-27)

Keep `requires-python >=3.11` for the VAD core; decide the assistant environment after the wheel matrix; a uv-managed 3.12 fallback env is allowed. The completed wheel matrix (§3 of `03_tech_evaluation.md`) shows cp313-compatible x86_64 Linux wheels for all A2 candidates (`sounddevice`, `faster-whisper` and its dependency chain, `piper-tts`), so a single Python 3.13 assistant environment remains viable for A2. The 3.12 fallback remains documented and allowed if a future package (e.g. A7 `openwakeword`'s `tflite-runtime` dependency) lacks a cp313 wheel. No change to `pyproject.toml`'s `requires-python` is made in A1.

## Evidence

`pyproject.toml`: `requires-python = ">=3.11"`, ruff `target-version = "py311"`. `.venv/pyvenv.cfg`: CPython 3.13.17. `python --version`: 3.14.10. `uv python list --only-installed`: 3.12.15, 3.13.17, 3.14.10. Offline dry-runs of candidates failed: "network was disabled". Read-only PyPI JSON metadata queried 2026-12-27 (no installs/downloads): cp313 wheels verified for `ctranslate2`, `onnxruntime`, `numpy`, `scipy`, `greenlet`; abi3 wheels verified for `tokenizers` (cp311-abi3), `av` (cp312-abi3), `piper-tts` (cp39-abi3), `PySide6` packages (cp310-abi3); pure-Python wheels for `faster-whisper`, `sounddevice`, `openwakeword`, `jeepney`, `dbus-next`, `keyring`, `playwright`.
