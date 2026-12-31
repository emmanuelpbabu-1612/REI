# ADR-0021: AT-SPI via out-of-process helper using system Python (not the venv)

- Status: Accepted (user decision 2026-12-27)
- Date: 2026-12-22

## Context

AT-SPI accessibility can read/act on named UI elements without pixels (preferred over vision). Audited: AT-SPI bus exists (`org.a11y.Bus`, `org.freedesktop.a11y.Manager` on niri); system `/usr/bin/python3` (3.14) has `gi` and `Atspi` (`Atspi OK`); the project `.venv` (3.13) does **not** import `gi`; `python-gobject` from pacman targets system Python only; `pyatspi`/PyGObject wheels in 3.13 are uncertain.

## Options

1. Depend on PyGObject/pyatspi in the 3.13 venv — needs C build deps/wheels, likely breaks or pins Python.
2. Talk AT-SPI D-Bus protocol directly from Python using a pure-Python D-Bus client (`jeepney` or `dbus-next`) on the a11y bus (`AT_SPI_BUS` address from `org.a11y.Bus.GetAddress`).
3. Spawn a helper subprocess using system `/usr/bin/python3` with `gi`/`Atspi` (JSON protocol to daemon).
4. Use `dbus-send`/`gdbus` CLI subprocesses.

## Decision

**Option 3 (user decision, 2026-12-27): AT-SPI runs in an out-of-process helper launched with system Python (`/usr/bin/python3`, 3.14) that has working `gi`/`Atspi` — not inside the project 3.13 venv and not relying on venv PyGObject.** The helper speaks a small JSON-lines protocol over stdio/pipes to the daemon and sits behind the `Desktop` port; the daemon side has fakes for tests. This avoids C dependencies and pyatspi wheel risk in the venv. Option 2 (pure-Python D-Bus in venv) is not the A4 path; Option 1 (PyGObject in 3.13 venv) is rejected. Feature lives in A4 [P1], A8 expands it. System `python-gobject` is already installed, so no install is required for the helper.

## Consequences

- No PyGObject build or `jeepney` requirement merely for AT-SPI in the project venv; works with system Python unaffected by venv.
- Helper subprocess adds a process boundary; helper lifecycle, timeouts and crash handling must be tested; coverage per app reported by `doctor`.
- `doctor` already reports AT-SPI helper/system Python availability as a capability check.

## Evidence

Audit: `/usr/bin/python3 -c "import gi; gi.require_version('Atspi','2.0'); from gi.repository import Atspi"` -> `Atspi OK`; `/usr/bin/python3.13 -c "import gi"` -> `ModuleNotFoundError`; `busctl --user list` shows `org.a11y.Bus` and `org.freedesktop.a11y.Manager`; `pacman -Q python-gobject` present; `Atspi-2.0.typelib` present. A1 `doctor` check uses `/usr/bin/python3` and reports `gi+Atspi` availability.
