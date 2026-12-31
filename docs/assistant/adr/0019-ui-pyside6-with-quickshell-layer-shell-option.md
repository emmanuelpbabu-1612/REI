# ADR-0019: PySide6 desktop client first; optional Quickshell layer-shell panel later

- Status: Proposed (Stage 1)
- Date: 2026-12-22

## Context

A UI client is needed for state indication, conversation, tool/task panel, permission manager, device/provider selectors and trusted confirmation dialogs (A6). Audited session: Niri (wlroots) Wayland; Qt6 packages installed (`qt6-base`, `qt6-declarative`, `qt6-wayland` etc.); PySide6 not installed; layer-shell already used by working Quickshell surfaces; no tray host; `layer-shell-qt`/`gtk4-layer-shell` not installed. Update on audit: niri supports floating windows via rules; note the audit shows `niri msg layers` has quickshell surfaces and `bind` actions with `spawn`.

## Options

1. PySide6 (Qt6) standalone client, normal Wayland window plus Niri window rule (open floating), offscreen-testable via `QT_QPA_PLATFORM=offscreen`.
2. Quickshell QML widget/panel integrated into user's existing shell (best layer-shell overlay, but modifies user's desktop config and couples to their setup).
3. GTK4 + gtk4-layer-shell (needs PyGObject outside venv / extra C packages).
4. Textual TUI only (no rich confirmation UI; terminal already works).

## Decision

Primary UI client in PySide6 behind the same IPC protocol as CLI/TUI, with Niri window rule for floating placement; confirmation dialogs are focusable normal windows (not dependent on always-on-top/tray). Layer-shell overlay via an optional Quickshell panel/widget is [P1/P2] only with explicit user approval to modify their Quickshell config; the daemon/CLI/TUI remain fully functional without any UI. Textual (or the plain REPL) is the fallback client. No UI work until A6 after A1–A5.

## Consequences

- PySide6 wheel/package size and Python 3.13 availability must be verified; lazy `ui` extra.
- Niri floating rule may require user config addition; documented. No tray dependency.
- Keeps daemon protocol as single source of truth; UI crash does not lose tasks.

## Evidence

Audit: `SESSION=wayland`, `DESKTOP=Niri`; `pacman -Q qt6-wayland` present; PySide6 import fails on 3.12/3.13; `niri msg layers` shows `quickshell` layer surfaces; no StatusNotifier host on bus; `busctl --user` notifications owned by quickshell. Niri keybinds file uses `spawn`.
