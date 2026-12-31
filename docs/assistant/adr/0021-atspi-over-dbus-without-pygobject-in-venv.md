# ADR-0021: AT-SPI via pure-Python D-Bus in the 3.13 venv; system Python helper fallback

- Status: Proposed (Stage 1)
- Date: 2026-12-22

## Context

AT-SPI accessibility can read/act on named UI elements without pixels (preferred over vision). Audited: AT-SPI bus exists (`org.a11y.Bus`, `org.freedesktop.a11y.Manager` on niri); system `/usr/bin/python3` (3.14) has `gi` and `Atspi` (`Atspi OK`); the project `.venv` (3.13) does **not** import `gi`; `python-gobject` from pacman targets system Python only; `pyatspi`/PyGObject wheels in 3.13 are uncertain.

## Options

1. Depend on PyGObject/pyatspi in the 3.13 venv — needs C build deps/wheels, likely breaks or pins Python.
2. Talk AT-SPI D-Bus protocol directly from Python using a pure-Python D-Bus client (`jeepney` or `dbus-next`) on the a11y bus (`AT_SPI_BUS` address from `org.a11y.Bus.GetAddress`).
3. Spawn a helper subprocess using system `/usr/bin/python3` with `gi`/`Atspi` (JSON protocol to daemon).
4. Use `dbus-send`/`gdbus` CLI subprocesses.

## Decision

Option 2 as primary: implement the small AT-SPI client (Accessible tree queries/actions, events) over D-Bus with a pure-Python client (jeepney recommended, fallback dbus-next; both need wheel verification). This avoids C dependencies in the venv and keeps the adapter behind the `Desktop` port. Option 3 is the fallback helper (system Python 3.14 has working `gi`/`Atspi`) if direct D-Bus proves insufficient or a pure-Python wheel is unavailable. Feature lives in A4 [P1], A8 expands it. System `python-gobject` is already installed, so no install required for fallback.

## Consequences

- No PyGObject build in the project venv; works with system Python unaffected by venv.
- Implementing AT-SPI object paths/interfaces is some work; test on fakes and opt-in real apps; coverage per app reported by `doctor`.
- Helper subprocess adds a process boundary but is reliable fallback.

## Evidence

Audit: `/usr/bin/python3 -c "import gi; gi.require_version('Atspi','2.0'); from gi.repository import Atspi"` -> `Atspi OK`; `/usr/bin/python3.13 -c "import gi"` -> `ModuleNotFoundError`; `busctl --user list` shows `org.a11y.Bus` and `org.freedesktop.a11y.Manager`; `pacman -Q python-gobject` present; `Atspi-2.0.typelib` present.
