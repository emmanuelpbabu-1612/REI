# ADR-0012: Niri desktop automation hierarchy — semantic APIs first, AT-SPI, uinput, vision last

- Status: Proposed (Stage 1)
- Date: 2026-12-22

## Context

The audited desktop is **Niri 26.04 (Wayland)**, not KDE/GNOME/X11. Audit facts:
- `xdg-open`, `gtk-launch`, `gio` present; `notify-send` → quickshell notification daemon; `playerctl`/MPRIS activatable; `wl-paste`/`wl-clipboard` present; `niri msg` provides JSON windows/workspaces/layers/actions.
- `grim` + `slurp` present for screenshots; tesseract 5.5.5 + eng data present.
- AT-SPI bus present (`org.a11y.Bus`, niri a11y manager); system Python 3.14 has `gi`+`Atspi`; 3.13 venv lacks `gi`.
- Portals: `GlobalShortcuts`, `RemoteDesktop`, `ScreenCast`, `Screenshot` interfaces advertised (v2) with gnome/gtk backends only; real backend functionality under Niri unverified.
- `ydotool` absent; `/dev/uinput` is rw for the user; `xdotool` absent and X11 tools unsuitable for native Wayland; `wmctrl` present but X11-only; `kdotool` absent; `spectacle` absent.

## Options

1. Assume X11/KDE/GNOME tools (xdotool/wmctrl/kdotool/spectacle) — incompatible.
2. One synthetic-input approach only — fragile across sessions.
3. Capability-detected semantic-first hierarchy: (1) semantic APIs (desktop entries, `niri msg`, D-Bus/MPRIS/notifications/clipboard, filesystem/process APIs) → (2) AT-SPI accessibility tree for named elements → (3) synthetic input (ydotool/uinput, portal RemoteDesktop/libei if proven) → (4) screenshot + OCR (tesseract) / optional VLM, always with confirmation for actions triggered.
4. Vision-first agent — unsafe, slow, policy-heavy.

## Decision

Option 3. Each backend reports capabilities at startup; `rei doctor` prints them; adapters selected per session (Wayland/Niri, X11, other). Never `shell=True`; launch `.desktop` via `gtk-launch`/`gio`; fuzzy app matching with disambiguation when multiple candidates. Browser: Playwright with isolated profile + per-domain allowlist + sandboxed downloads, page content untrusted. Clipboard untrusted. AT-SPI accessed via pure-Python D-Bus client on the a11y bus (no PyGObject in venv) with system-python helper fallback (ADR-0021). Synthetic input requires prior approval/installation; screenshots via `grim` with visible capture indication, no default persistence, confirmed before acting on vision-derived targets.

## Consequences

- Works on the actual Niri session with minimal assumptions; some capabilities (global shortcuts via portal, remote input portal) remain unverified and are not depended on.
- AT-SPI coverage varies by app; vision fallback adds risk, mitigated by policy confirmation.
- No reliance on tray or X11 tools; Wayland-specific adapters detected at runtime.

## Evidence

See `01_current_architecture.md` §8.2 and audit outputs: `SESSION: wayland | DESKTOP: Niri`; `niri msg outputs/layers/windows`; `command -v` results; `busctl --user introspect org.freedesktop.portal.Desktop` interfaces list; `getfacl /dev/uinput`; `playerctl -l` -> No players found; `pactl`/`pw-cli` audio stack.
