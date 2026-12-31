# ADR-0007: Push-to-talk first via Niri-native keybind; wake word is an A7 upgrade

- Status: Accepted (user decision 2026-12-27)
- Date: 2026-12-22

## Context

Activation must be deterministic and testable first (P0). The audited session is Niri 26.04 (Wayland), not KWin/GNOME/Sway. Niri keybinds invoke `spawn` actions on press only (no key-release action). The `GlobalShortcuts` portal interface is advertised (v2) but backend functionality under Niri is unverified; no tray host exists. `/dev/uinput` is already rw for user `eman1612` (ACL), while `ydotool` is not installed and the user is not in the `input` group.

## Options

1. Portal GlobalShortcuts (unverified backend).
2. Niri config bind that spawns an assistant client command (toggle).
3. evdev/uinput helper for true hold-to-talk (requires input-device read access or compositor portal/libei).
4. Wake word only.

## Decision

Ship PTT first using a Niri keybind invoking the thin client (e.g., `rei-assistant ptt` toggles Listening/Capturing). The client talks to the daemon over IPC; daemon state machine owns capture. Evaluate a hold-to-talk helper using `/dev/uinput`/evdev (`ydotool` or a small approved helper) as an optional enhancement after approval; do not depend on it. Wake word (openWakeWord) is A7 [P1], VAD-gated, with measured false accepts; "Hey REI" custom training is separate and approval-gated. Follow-up window after reply is required (no wake word within configurable window).

## Consequences

- Activation works on Niri without portal dependence; press-to-toggle semantics unless a hold helper is approved.
- User edits `~/.config/niri/config/keybinds.kdl` (with approval) to add the bind; documented in install docs.
- Hotkey latency ≤300 ms for cancel/panic can be handled by daemon-side client command/Ipc.

## Resolution (user decision, 2026-12-27)

PTT on Niri is a **toggle** bound to a `spawn` action. The agent prints the `keybinds.kdl` snippet for the user to add; it does **not** edit `~/.config/niri` or any user compositor config. No evdev/uinput helper is built (rejected for now). A7 wake word prototyping uses a pretrained phrase; custom "Hey REI" training stays A7 and needs separate approval.

## Evidence

Audited: `niri 26.04`, `XDG_SESSION_TYPE=wayland`, `~/.config/niri/config/keybinds.kdl` uses `spawn` bind actions; `niri msg layers` shows quickshell layer-shell surfaces; `busctl --user` shows no StatusNotifier host; portal interfaces advertised with gnome/gtk backends only; `getfacl /dev/uinput` shows `user:eman1612:rw-`; `ydotool`, `xdotool` absent.
