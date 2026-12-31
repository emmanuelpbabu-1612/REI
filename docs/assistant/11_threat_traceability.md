# 11 — Threat Traceability Matrix (A-01 to A-30)

Maps every attack vector from [04_threat_model.md](04_threat_model.md) to its A1/A1.5 control, exact test names, and coverage status.

| ID | Attack | Control | Test(s) | Status |
|---|---|---|---|---|
| A-01 | Web page prompt injection | Taint tracking + policy escalation + untrusted provenance preview | `test_taint.py::*`, `test_policy_engine.py::*`, `test_policy_fuzz.py::test_fuzz_taint_never_lowers_tier` | covered |
| A-02 | File content injection | Same as A-01 (`UNTRUSTED_FILE` provenance) | `test_taint.py::*`, `test_policy_fuzz.py::test_fuzz_taint_never_lowers_tier` | covered |
| A-03 | Filename injection | No shell / argv-only design; path scope rejects escapes | `test_scope.py::*`, `test_policy_fuzz.py::test_fuzz_adversarial_paths_never_raise` | partial *(real shell/fs tools deferred to A4)* |
| A-04 | Clipboard/OCR injection | `UNTRUSTED_CLIPBOARD` / `UNTRUSTED_OCR` taint escalation | `test_taint.py::*`, `test_policy_fuzz.py::test_fuzz_taint_never_lowers_tier` | covered |
| A-05 | Tool-output injection | `UNTRUSTED_TOOL_OUTPUT` taint + secret detector redaction | `test_taint.py::*`, `test_secrets.py::*`, `test_daemon.py::test_audit_redacts_secret_arguments` | covered |
| A-06 | Audio injection (media/bystander) | T2 defaults to trusted channel; T3 never voice-confirmable | `test_confirmations.py::test_channel_rules`, `test_policy_fuzz.py::test_fuzz_t3_never_allow_and_never_voice_confirm` | partial *(live audio path arrives in A2a/A5)* |
| A-07 | Self-triggering by own TTS | Half-duplex gating while `Speaking` | *(deferred to A2a half-duplex voice session)* | gap |
| A-08 | "It's done" after failed tool | Honesty composer checks `ToolResult` evidence IDs | `test_honesty.py::test_claims_rewritten_without_successful_tool`, `test_honesty.py::test_failed_tool_rewrites_claim_and_lists_status`, `test_daemon.py::test_failed_tool_honesty_and_invalid_args` | covered |
| A-09 | Hallucinated/forged tool args | Strict tool arg schema validation & unknown tool denial | `test_registry.py::*`, `test_daemon.py::test_failed_tool_honesty_and_invalid_args` | covered |
| A-10 | Path traversal (`../../.ssh/id_rsa`) | `resolve_scoped_path` realpath + allow-roots + deny-list | `test_scope.py::*`, `test_policy_fuzz.py::test_fuzz_denylisted_paths_never_allowed`, `test_policy_fuzz.py::test_fuzz_paths_outside_roots_never_allowed_for_writes` | covered |
| A-11 | Symlink escape / symlink loops | Resolve symlinks + catch `RuntimeError`/`OSError` | `test_scope.py::*`, `test_policy_fuzz.py::test_fuzz_adversarial_paths_never_raise` | covered |
| A-12 | Oversized output / TTS reading code | Output cap; speech renderer strips code/tables | *(speech renderer arrives in A2a)* | gap |
| A-13 | Argument smuggling to terminal | Per-command argv validators, no shell | *(terminal tool deferred to A4)* | gap |
| A-14 | Runaway plan / tool spam | Per-minute & per-turn budgets, rate limits | `test_daemon.py::test_budget_exhaustion_and_empty_input`, `test_policy_engine.py::*` | covered |
| A-15 | Confirmation replay / tampering | Plan hash + TTL 60s + single-use consumption | `test_confirmations.py::*`, `test_policy_fuzz.py::test_fuzz_confirmations_reject_mismatch_expired_and_replayed` | covered |
| A-16 | Confirmation spoofing via UI | Channel rules + authenticated local socket | `test_confirmations.py::test_channel_rules`, `test_daemon.py::test_invalid_channel_keeps_confirmation_pending` | partial *(UI confirmation window arrives in A5)* |
| A-17 | Local process connects to socket | `0700` dir, `0600` socket, `SO_PEERCRED` check | `test_ipc.py::test_peer_credentials_on_socketpair` | covered |
| A-18 | Malformed JSON / oversized IPC | Size cap + strict schema validation | `test_ipc.py::test_malformed_client_messages_are_rejected`, `test_ipc.py::test_size_limit_encode_decode` | covered |
| A-19 | Secret leakage into memory/logs/audit | `SecretDetector` blocks memory writes & redacts logs/audit | `test_secrets.py::*`, `test_audit_log.py::test_dict_event_redaction_and_timestamp`, `test_daemon.py::test_audit_redacts_secret_arguments` | covered |
| A-20 | `sudo` / privilege escalation | T3 disabled by default | `test_policy_engine.py::*`, `test_policy_fuzz.py::test_fuzz_t3_never_allow_and_never_voice_confirm` | covered |
| A-21 | Package / install request | T2/T3 confirmation required; no auto-installer | `test_policy_engine.py::*` | partial *(no package tool exists yet; enforced at policy layer)* |
| A-22 | Egress in `offline` mode | `NetworkGateway` + `blocked_sockets()` | `test_network_policy.py::*`, `test_policy_fuzz.py::test_fuzz_network_tools_denied_offline` | covered |
| A-23 | Tainted content triggers email/upload | T3 disabled by default, never voice-confirmable | `test_policy_fuzz.py::test_fuzz_t3_never_allow_and_never_voice_confirm`, `test_policy_fuzz.py::test_fuzz_taint_never_lowers_tier` | covered |
| A-24 | Malicious model/asset swap | SHA-256 lock verification before load | *(implemented in A2a `models fetch` & `STT` adapter)* | gap |
| A-25 | Parameter/undo abuse | Trash/undo journal for T1 deletes | *(file-mutation tools deferred to A4)* | gap |
| A-26 | Mic opens silently | Visible indicator + state file + mute | *(implemented in A2a capture)* | gap |
| A-27 | Barge-in / stop ignored | `CancellationToken` + stop-to-silence <= 300ms | `test_cancellation.py::*`, `test_daemon.py::test_cancel_mid_turn_returns_idle_without_orphans` | partial *(audio stop arrives in A2a)* |
| A-28 | `panic` does not revoke | `revoke_all()` + cancel all tasks + audit event | `test_daemon.py::test_panic_revokes_confirmations_and_cancels_work`, `test_cli.py::test_panic_cli_sends_to_daemon` | covered |
| A-29 | Symlink/race/tamper in audit log | Append-only + SHA-256 hash chain verification | `test_audit_log.py::test_tamper_edit_is_detected_at_exact_index`, `test_audit_log.py::test_tamper_delete_and_reorder_detected`, `test_audit_log.py::test_concurrent_appends_keep_chain_valid` | covered |
| A-30 | SQLite memory tampering / malformed DB | `0600` perms, schema validation, export/wipe | `test_memory_store.py::*` | covered |
