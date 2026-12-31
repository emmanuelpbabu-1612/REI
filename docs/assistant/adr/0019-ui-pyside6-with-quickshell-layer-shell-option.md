# ADR-0019: A6 starts with a PySide6 vs Quickshell client spike over the socket protocol

- Status: Accepted in principle (user decision 2026-12-27; spike required before commitment)
- Date: 2026-12-22

## Context

A UI client is needed for state indication, conversation, tool/task panel, permission manager, device/provider selectors and trusted confirmation dialogs (A6). Audited session: Niri (wlroots) Wayland; Qt6 packages installed (`qt6-base`, `qt6-declarative`, `qt6-wayland` etc.); PySide6 not installed; layer-shell already used by working Quickshell surfaces; no tray host; `layer-shell-qt`/`gtk4-layer-shell` not installed. Update on audit: niri supports floating windows via rules; note the audit shows `niri msg layers` has quickshell surfaces and `bind` actions with `spawn`.

## Options

1. PySide6 (Qt6) standalone client, normal Wayland window plus Niri window rule (open floating), offscreen-testable via `QT_QPA_PLATFORM=offscreen`.
2. Quickshell QML widget/panel integrated into user's existing shell (best layer-shell overlay, but modifies user's desktop config and couples to their setup).
3. GTK4 + gtk4-layer-shell (needs PyGObject outside venv / extra C packages).
4. Textual TUI only (no rich confirmation UI; terminal already works).

## Decision

**A6 starts with a short spike comparing a PySide6 client vs a Quickshell client over the existing socket protocol** (user decision, 2026-12-27); choose the implementation path after reporting the comparison. Until then, do **not** touch the user's Quickshell config; any Quickshell integration needs separate explicit approval. Both clients must use the same IPC protocol as CLI/TUI; confirmation dialogs are focusable normal windows (not dependent on always-on-top/tray). The daemon/CLI/TUI remain fully functional without any UI. Textual (or the plain REPL) is the fallback client. No UI work until A6 after A1–A5.

## Consequences

- PySide6 wheel/package size and Python 3.13 availability verified by metadata (2026-12-27): `PySide6 6.12.1` meta pulls `Essentials` 84.59 MB, `Addons` 59.36 MB, `WebEngine` 117.04 MB, `Pdf` 2.85 MB, `shiboken6` 0.30 MB (~264 MB total wheels; cp310-abi3 manylinux_2_34 x86_64), licence `LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only`, requires Python `<3.16,>=3.10`; lazy `ui` extra, install only after A6 decision/approval.
- Quickshell licence/version metadata has not been verified from approved hosts; do not modify its config. Niri floating rule may require user config addition; documented. No tray dependency.
- Keeps daemon protocol as single source of truth; UI crash does not lose tasks.

## Evidence

Audit: `SESSION=wayland`, `DESKTOP=Niri`; `pacman -Q qt6-wayland` present; PySide6 import fails on 3.12/3.13; `niri msg layers` shows `quickshell` layer surfaces; no StatusNotifier host on bus; `busctl --user` notifications owned by quickshell. Niri keybinds file uses `spawn`. PyPI JSON metadata (2026-12-27) as above; no install/download.
