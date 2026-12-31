#!/usr/bin/env python3
# ruff: noqa: ISC004, PLW1510
"""Isolated mutation-testing harness for REI assistant invariants.

Each mutant is applied to a fresh temporary copy of the repository (never the
working tree), syntax-checked, and judged against a targeted pytest selection.
A mutant is KILLED when the selected tests fail or error on the mutated copy.
"""

from __future__ import annotations

import argparse
import json
import os
import py_compile
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON = REPO_ROOT / ".venv" / "bin" / "python"
TMP_ROOT = Path("/tmp/opencode")


@dataclass(frozen=True)
class Mutant:
    mutant_id: str
    file: str
    replacements: tuple[tuple[str, str], ...]
    tests: tuple[str, ...]
    description: str
    area: str = ""
    expected: str = "killed"
    extra_files: tuple[str, ...] = field(default_factory=tuple)


# --------------------------------------------------------------------------
# First round: 26 mutants across policy, confirmations, taint, audit, scope,
# memory, secrets, IPC, daemon, endpointing and speech rendering.
# M13 replaces the earlier script definition that had a syntax typo and could
# not be loaded.
# --------------------------------------------------------------------------
FIRST_ROUND: tuple[Mutant, ...] = (
    Mutant(
        "M01_policy_tainted_no_escalate",
        "src/rei/assistant/policy/engine.py",
        ((
            '        if tainted:\n'
            '            tier = escalate(tier, provenance)\n'
            '            reasons.append("untrusted provenance escalated tier")\n',
            '        if tainted:\n'
            '            reasons.append("untrusted provenance escalated tier")\n',
        ),),
        ("tests/assistant/test_policy_engine.py", "tests/assistant/test_policy_fuzz.py"),
        "Tainted content must escalate tier",
        "policy",
    ),
    Mutant(
        "M02_policy_t3_allowed",
        "src/rei/assistant/policy/engine.py",
        ((
            "        if not self.config.allow_t3:\n",
            "        if False and not self.config.allow_t3:\n",
        ),),
        ("tests/assistant/test_policy_engine.py", "tests/assistant/test_policy_fuzz.py"),
        "T3 must be denied unless explicitly enabled",
        "policy",
    ),
    Mutant(
        "M03_policy_offline_network_allow",
        "src/rei/assistant/policy/engine.py",
        ((
            "        if network and self.network_mode is NetworkMode.OFFLINE:\n",
            "        if False and network and self.network_mode is NetworkMode.OFFLINE:\n",
        ),),
        ("tests/assistant/test_policy_engine.py", "tests/assistant/test_network_policy.py"),
        "Offline mode must deny network-capable tools",
        "policy",
    ),
    Mutant(
        "M04_policy_missing_capability_allow",
        "src/rei/assistant/policy/engine.py",
        (("        if missing:\n", "        if False and missing:\n"),),
        ("tests/assistant/test_policy_engine.py",),
        "Missing capability must deny",
        "policy",
    ),
    Mutant(
        "M05_policy_rate_limit_skip",
        "src/rei/assistant/policy/engine.py",
        ((
            "            if recent >= self.config.max_requests_per_minute:\n",
            "            if False and recent >= self.config.max_requests_per_minute:\n",
        ),),
        ("tests/assistant/test_policy_engine.py",),
        "Per-minute tool-call limit must deny",
        "policy",
    ),
    Mutant(
        "M06_policy_turn_limit_skip",
        "src/rei/assistant/policy/engine.py",
        ((
            "            if rate_state.turn_calls >= self.config.max_tool_calls_per_turn:\n",
            "            if False and rate_state.turn_calls >= self.config.max_tool_calls_per_turn:\n",
        ),),
        ("tests/assistant/test_policy_engine.py",),
        "Per-turn tool-call limit must deny",
        "policy",
    ),
    Mutant(
        "M07_policy_domain_scope_bypass",
        "src/rei/assistant/policy/engine.py",
        ((
            "            if not check_domain(request.domain, self.config.allowed_domains):\n",
            "            if False and not check_domain(request.domain, self.config.allowed_domains):\n",
        ),),
        ("tests/assistant/test_policy_engine.py",),
        "Domain allow-list must be enforced",
        "policy",
    ),
    Mutant(
        "M08_voice_confirm_tainted",
        "src/rei/assistant/policy/engine.py",
        ((
            "            if (\n"
            "                spec.name in self.config.voice_confirmation_tools\n"
            "                and not tainted\n"
            "                and not network\n"
            "            ):\n",
            "            if (\n"
            "                spec.name in self.config.voice_confirmation_tools\n"
            "                and not network\n"
            "            ):\n",
        ),),
        (
            "tests/assistant/test_policy_engine.py::test_voice_channel_only_when_configured_and_untainted",
            "tests/assistant/test_policy_fuzz.py::test_tainted_t2_voice_confirm_tool_requires_trusted_channel",
        ),
        "Tainted T1->T2 tool must never allow voice confirmation",
        "policy",
    ),
    Mutant(
        "M09_confirm_single_use_reuse",
        "src/rei/assistant/policy/confirmations.py",
        ((
            "        # Single use: consume on either approval or denial.\n"
            "        self._pending.pop(plan_hash, None)\n"
            "        self._consumed.add(plan_hash)\n",
            "        # MUTANT: single-use consumption disabled.\n"
            "        self._consumed.add(plan_hash)\n",
        ),),
        ("tests/assistant/test_confirmations.py",),
        "Confirmation approvals must be single-use",
        "confirmations",
    ),
    Mutant(
        "M10_confirm_ttl_ignore",
        "src/rei/assistant/policy/confirmations.py",
        ((
            "        if now >= pending.expires_at:\n",
            "        if False and now >= pending.expires_at:\n",
        ),),
        ("tests/assistant/test_confirmations.py",),
        "Confirmations must expire at TTL",
        "confirmations",
    ),
    Mutant(
        "M11_confirm_voice_allowed_for_trusted",
        "src/rei/assistant/policy/confirmations.py",
        ((
            "        if requires_channel == \"trusted\":\n"
            "            return channel in TRUSTED_CHANNELS\n",
            "        if requires_channel == \"trusted\":\n"
            "            return channel in TRUSTED_CHANNELS or channel == VOICE_CHANNEL\n",
        ),),
        ("tests/assistant/test_confirmations.py",),
        "Trusted-only channel must reject voice",
        "confirmations",
    ),
    Mutant(
        "M12_taint_untrusted_web_missing",
        "src/rei/assistant/policy/taint.py",
        ((
            "        Provenance.UNTRUSTED_WEB,\n",
            "",
        ),),
        ("tests/assistant/test_taint.py", "tests/assistant/test_policy_engine.py"),
        "Untrusted web provenance must be tainted",
        "taint",
    ),
    Mutant(
        "M13_audit_dict_redaction_skip",
        "src/rei/assistant/audit/log.py",
        ((
            "        if isinstance(event, dict):\n"
            "            payload = self.detector.redact_value(dict(event))\n",
            "        if isinstance(event, dict):\n"
            "            payload = dict(event)\n",
        ),),
        ("tests/assistant/test_audit_log.py",),
        "Dict audit events must be redacted",
        "audit",
    ),
    Mutant(
        "M14_audit_chain_hash_verify_skip",
        "src/rei/assistant/audit/chain.py",
        ((
            "        expected = entry_hash(prev, payload)\n"
            "        if claimed_hash != expected:\n",
            "        expected = entry_hash(prev, payload)\n"
            "        if False and claimed_hash != expected:\n",
        ),),
        ("tests/assistant/test_audit_log.py",),
        "Audit hash tampering must be detected",
        "audit",
    ),
    Mutant(
        "M15_scope_traversal_bypass",
        "src/rei/assistant/policy/scope.py",
        ((
            "    if not is_within(resolved, root_list):\n"
            "        raise PathEscape(f\"path escapes workspace roots: {path}\")\n",
            "    if False and not is_within(resolved, root_list):\n"
            "        raise PathEscape(f\"path escapes workspace roots: {path}\")\n",
        ),),
        ("tests/assistant/test_scope.py", "tests/assistant/test_policy_fuzz.py"),
        "Paths escaping workspace roots must be rejected",
        "scope",
    ),
    Mutant(
        "M16_memory_secret_rejection_skip",
        "src/rei/assistant/memory/store.py",
        ((
            "            if self.detector.contains_secret(text):\n"
            "                raise MemoryWriteRejected(\n"
            "                    f\"memory {field_name} appears to contain a secret\"\n"
            "                )\n",
            "            if False and self.detector.contains_secret(text):\n"
            "                raise MemoryWriteRejected(\n"
            "                    f\"memory {field_name} appears to contain a secret\"\n"
            "                )\n",
        ),),
        ("tests/assistant/test_memory_store.py",),
        "Memory writes containing secrets must be rejected",
        "memory",
    ),
    Mutant(
        "M17_memory_confirmation_skip",
        "src/rei/assistant/memory/store.py",
        ((
            "        if not item.confirmed_by_user:\n"
            "            raise MemoryWriteRejected(\n"
            "                \"memory writes require explicit user confirmation\"\n"
            "            )\n",
            "        if False and not item.confirmed_by_user:\n"
            "            raise MemoryWriteRejected(\n"
            "                \"memory writes require explicit user confirmation\"\n"
            "            )\n",
        ),),
        ("tests/assistant/test_memory_store.py",),
        "Unconfirmed memory writes must be rejected",
        "memory",
    ),
    Mutant(
        "M18_secret_entropy_bypass",
        "src/rei/assistant/memory/secrets.py",
        ((
            "    def _looks_high_entropy(self, token: str) -> bool:\n"
            "        if len(token) < self.min_length:\n",
            "    def _looks_high_entropy(self, token: str) -> bool:\n"
            "        return False\n"
            "        if len(token) < self.min_length:\n",
        ),),
        ("tests/assistant/test_secrets.py",),
        "High-entropy tokens must be detected",
        "secrets",
    ),
    Mutant(
        "M19_ipc_peer_uid_skip",
        "src/rei/assistant/core/ipc.py",
        ((
            "        if peer.uid != self.expected_uid:\n",
            "        if False and peer.uid != self.expected_uid:\n",
        ),),
        ("tests/assistant/test_ipc.py::test_peer_uid_mismatch_rejected",),
        "IPC must reject peer UID mismatch",
        "ipc",
    ),
    Mutant(
        "M20_ipc_protocol_version_skip",
        "src/rei/assistant/core/ipc.py",
        ((
            "    if not _is_int(v) or v != PROTOCOL_VERSION:\n",
            "    if False and (not _is_int(v) or v != PROTOCOL_VERSION):\n",
        ),),
        ("tests/assistant/test_ipc.py::test_malformed_client_messages_are_rejected",),
        "IPC must reject unsupported protocol versions",
        "ipc",
    ),
    Mutant(
        "M21_daemon_cancel_no_confirmation_revoke",
        "src/rei/assistant/core/daemon.py",
        ((
            "        # Consume any pending approval in the manager so a late confirm cannot\n"
            "        # approve a cancelled turn.\n"
            "        self.confirmations.revoke_all()\n",
            "        # MUTANT: pending confirmations not revoked on cancel.\n",
        ),),
        ("tests/assistant/test_daemon.py::test_cancel_during_confirmation",),
        "Cancel must revoke pending confirmations",
        "daemon",
    ),
    Mutant(
        "M22_daemon_panic_no_session_revoke",
        "src/rei/assistant/core/daemon.py",
        ((
            "        self.confirmations.revoke_all()\n"
            "        self.cancel_all(\"panic\")\n"
            "        self.session.revoke()\n",
            "        self.confirmations.revoke_all()\n"
            "        self.cancel_all(\"panic\")\n",
        ),),
        ("tests/assistant/test_m1_hardening.py::test_panic_revokes_session_permissions",),
        "Panic must revoke session permissions",
        "daemon",
    ),
    Mutant(
        "M23_daemon_budget_exhaustion_skip",
        "src/rei/assistant/core/daemon.py",
        ((
            "                    if turn.steps >= turn.budget.max_steps:\n",
            "                    if False and turn.steps >= turn.budget.max_steps:\n",
        ),),
        ("tests/assistant/test_daemon.py::test_budget_exhaustion_and_empty_input",),
        "Step budget must stop turns",
        "daemon",
    ),
    Mutant(
        "M24_daemon_honesty_composer_bypass",
        "src/rei/assistant/core/daemon.py",
        ((
            "                composed = self.composer.compose(final_text, results)\n"
            "                if self.state_machine.state is ConversationState.THINKING:\n",
            "                from .honesty import ComposedReply\n\n"
            "                composed = ComposedReply(text=final_text)\n"
            "                if self.state_machine.state is ConversationState.THINKING:\n",
        ),),
        ("tests/assistant/test_daemon.py::test_policy_deny_and_honesty_rewrite",),
        "Daemon must compose replies through honesty composer",
        "daemon",
    ),
    Mutant(
        "M25_endpointing_max_utterance_skip",
        "src/rei/assistant/voice/endpointing.py",
        ((
            "    def max_utterance_frames(self) -> int:\n"
            "        return max(self.min_utterance_frames, self.max_utterance_ms // self.frame_ms)\n",
            "    def max_utterance_frames(self) -> int:\n"
            "        return 10_000_000\n",
        ),),
        ("tests/assistant/test_m1_hardening.py::test_endpointer_pre_roll_length_max_utterance_and_flush",),
        "Endpointer must enforce max utterance length",
        "voice",
    ),
    Mutant(
        "M26_renderer_code_block_skip",
        "src/rei/assistant/voice/speech_renderer.py",
        ((
            "    out = _CODE_BLOCK_RE.sub(\" (code omitted, details are on screen) \", text)\n",
            "    out = text\n",
        ),),
        ("tests/assistant/test_m1_hardening.py::test_speech_renderer_markdown_and_code_block_stripping",),
        "Speech renderer must strip code blocks",
        "voice",
    ),
)


# --------------------------------------------------------------------------
# Second round: >=20 mutants explicitly over the requested hardening files.
# --------------------------------------------------------------------------
SECOND_ROUND: tuple[Mutant, ...] = (
    # core/ipc.py
    Mutant(
        "S01_ipc_peer_uid_bypass",
        "src/rei/assistant/core/ipc.py",
        (("        if peer.uid != self.expected_uid:\n", "        if False and peer.uid != self.expected_uid:\n"),),
        ("tests/assistant/test_ipc.py::test_peer_uid_mismatch_rejected",),
        "Peer UID check",
        "ipc",
    ),
    Mutant(
        "S02_ipc_message_size_decode_bypass",
        "src/rei/assistant/core/ipc.py",
        ((
            "    if len(raw_bytes) > MAX_MESSAGE_BYTES + 1:\n",
            "    if False and len(raw_bytes) > MAX_MESSAGE_BYTES + 1:\n",
        ),),
        ("tests/assistant/test_ipc.py::test_size_limit_encode_decode",),
        "Decode message-size cap",
        "ipc",
    ),
    Mutant(
        "S03_ipc_message_size_encode_bypass",
        "src/rei/assistant/core/ipc.py",
        ((
            "    if len(raw) - 1 > MAX_MESSAGE_BYTES:\n",
            "    if False and len(raw) - 1 > MAX_MESSAGE_BYTES:\n",
        ),),
        ("tests/assistant/test_m1_hardening.py::test_ipc_encode_message_size_cap",),
        "Encode message-size cap",
        "ipc",
    ),
    Mutant(
        "S04_ipc_rate_limit_bypass",
        "src/rei/assistant/core/ipc.py",
        ((
            "                if conn.messages_received > self.max_rate_messages:\n",
            "                if False and conn.messages_received > self.max_rate_messages:\n",
        ),),
        ("tests/assistant/test_ipc.py::test_rate_limit_closes_connection",),
        "Per-connection rate limit",
        "ipc",
    ),
    Mutant(
        "S05_ipc_protocol_version_bypass",
        "src/rei/assistant/core/ipc.py",
        ((
            "    if not _is_int(v) or v != PROTOCOL_VERSION:\n",
            "    if False and (not _is_int(v) or v != PROTOCOL_VERSION):\n",
        ),),
        ("tests/assistant/test_ipc.py::test_malformed_client_messages_are_rejected",),
        "Protocol version validation",
        "ipc",
    ),
    Mutant(
        "S06_ipc_malformed_line_no_error",
        "src/rei/assistant/core/ipc.py",
        ((
            "                try:\n"
            "                    message = decode_message(raw, direction=\"client\")\n"
            "                except IpcProtocolError as exc:\n"
            "                    await conn.send_error(exc.code, exc.message)\n"
            "                    break\n",
            "                try:\n"
            "                    message = decode_message(raw, direction=\"client\")\n"
            "                except IpcProtocolError:\n"
            "                    break\n",
        ),),
        ("tests/assistant/test_ipc.py::test_malformed_and_oversized_messages_rejected_without_crashing_server",),
        "Malformed-line error response",
        "ipc",
    ),
    Mutant(
        "S07_ipc_unterminated_line_ignored",
        "src/rei/assistant/core/ipc.py",
        ((
            "    except asyncio.IncompleteReadError as exc:\n"
            "        if exc.partial:\n"
            "            raise IpcProtocolError(\n"
            "                \"invalid_json\", \"unterminated message\"\n"
            "            ) from exc\n"
            "        return None\n",
            "    except asyncio.IncompleteReadError:\n"
            "        return None\n",
        ),),
        ("tests/assistant/test_m1_hardening.py::test_ipc_server_message_size_cap_and_unterminated_line",),
        "Unterminated partial line handling",
        "ipc",
    ),
    Mutant(
        "S08_ipc_confirmation_routing_broadcast",
        "src/rei/assistant/core/ipc.py",
        ((
            "        targets = (\n"
            "            [connection] if connection is not None else list(self._connections)\n"
            "        )\n",
            "        targets = list(self._connections)\n",
        ),),
        ("tests/assistant/test_m1_hardening.py::test_ipc_confirmation_routing_only_target_connection",),
        "Confirmation routing to originating connection only",
        "ipc",
    ),
    # core/daemon.py
    Mutant(
        "S09_daemon_cancel_no_confirmation_revoke",
        "src/rei/assistant/core/daemon.py",
        ((
            "        # Consume any pending approval in the manager so a late confirm cannot\n"
            "        # approve a cancelled turn.\n"
            "        self.confirmations.revoke_all()\n",
            "        # MUTANT: no revoke_all.\n",
        ),),
        ("tests/assistant/test_daemon.py::test_cancel_during_confirmation",),
        "Cancel revokes pending confirmations",
        "daemon",
    ),
    Mutant(
        "S10_daemon_panic_no_cancel",
        "src/rei/assistant/core/daemon.py",
        ((
            "        self.confirmations.revoke_all()\n"
            "        self.cancel_all(\"panic\")\n"
            "        self.session.revoke()\n",
            "        self.confirmations.revoke_all()\n"
            "        self.session.revoke()\n",
        ),),
        ("tests/assistant/test_m1_hardening.py::test_panic_immediately_cancels_active_turn",),
        "Panic cancels active work/pending confirmations",
        "daemon",
    ),
    Mutant(
        "S11_daemon_panic_no_session_revoke",
        "src/rei/assistant/core/daemon.py",
        ((
            "        self.confirmations.revoke_all()\n"
            "        self.cancel_all(\"panic\")\n"
            "        self.session.revoke()\n",
            "        self.confirmations.revoke_all()\n"
            "        self.cancel_all(\"panic\")\n",
        ),),
        ("tests/assistant/test_m1_hardening.py::test_panic_revokes_session_permissions",),
        "Panic revokes session permissions",
        "daemon",
    ),
    Mutant(
        "S12_daemon_budget_max_steps_skip",
        "src/rei/assistant/core/daemon.py",
        ((
            "                    if turn.steps >= turn.budget.max_steps:\n",
            "                    if False and turn.steps >= turn.budget.max_steps:\n",
        ),),
        ("tests/assistant/test_daemon.py::test_budget_exhaustion_and_empty_input",),
        "Step budget exhaustion",
        "daemon",
    ),
    Mutant(
        "S13_daemon_budget_wall_seconds_skip",
        "src/rei/assistant/core/daemon.py",
        ((
            "                    if self.clock.now() - turn.started_at > turn.budget.wall_seconds:\n",
            "                    if False and self.clock.now() - turn.started_at > turn.budget.wall_seconds:\n",
        ),),
        ("tests/assistant/test_m1_hardening.py::test_wall_clock_budget_exhaustion",),
        "Wall-clock budget exhaustion",
        "daemon",
    ),
    Mutant(
        "S14_daemon_honesty_composer_bypass",
        "src/rei/assistant/core/daemon.py",
        ((
            "                composed = self.composer.compose(final_text, results)\n"
            "                if self.state_machine.state is ConversationState.THINKING:\n",
            "                from .honesty import ComposedReply\n\n"
            "                composed = ComposedReply(text=final_text)\n"
            "                if self.state_machine.state is ConversationState.THINKING:\n",
        ),),
        ("tests/assistant/test_daemon.py::test_policy_deny_and_honesty_rewrite",),
        "Honesty composer bypass",
        "daemon",
    ),
    # memory/secrets.py and memory/store.py
    Mutant(
        "S15_secrets_aws_pattern_removed",
        "src/rei/assistant/memory/secrets.py",
        ((
            "    (\"aws_access_key\", re.compile(r\"\\bAKIA[0-9A-Z]{16}\\b\")),\n",
            "",
        ),),
        ("tests/assistant/test_secrets.py",),
        "Secret pattern detection",
        "secrets",
    ),
    Mutant(
        "S16_secrets_entropy_bypass",
        "src/rei/assistant/memory/secrets.py",
        ((
            "    def _looks_high_entropy(self, token: str) -> bool:\n"
            "        if len(token) < self.min_length:\n",
            "    def _looks_high_entropy(self, token: str) -> bool:\n"
            "        return False\n"
            "        if len(token) < self.min_length:\n",
        ),),
        ("tests/assistant/test_secrets.py",),
        "Entropy-based secret detection",
        "secrets",
    ),
    Mutant(
        "S17_secrets_assignment_pattern_removed",
        "src/rei/assistant/memory/secrets.py",
        ((
            "    (\n"
            "        \"assignment\",\n"
            "        re.compile(\n"
            "            r\"(?i)\\b(?:password|passwd|pwd|secret|api[_-]?key|access[_-]?token\"\n"
            "            r\"|auth[_-]?token|token)\\s*[:=]\\s*[\\\"']?([^\\s\\\"',;]{4,})\"\n"
            "        ),\n"
            "    ),\n",
            "",
        ),),
        ("tests/assistant/test_secrets.py",),
        "Assignment secret detection",
        "secrets",
    ),
    Mutant(
        "S18_secrets_sensitive_key_redaction_skip",
        "src/rei/assistant/memory/secrets.py",
        ((
            "                if isinstance(key, str) and _SENSITIVE_KEY_RE.search(key):\n"
            "                    redacted[redacted_key] = _REDACTED\n",
            "                if False and isinstance(key, str) and _SENSITIVE_KEY_RE.search(key):\n"
            "                    redacted[redacted_key] = _REDACTED\n",
        ),),
        ("tests/assistant/test_secrets.py",),
        "Sensitive-key value redaction",
        "secrets",
    ),
    Mutant(
        "S19_store_file_mode_skip",
        "src/rei/assistant/memory/store.py",
        (
            (
                "        if not existed:\n"
                "            self.path.touch(mode=0o600)\n"
                "        os.chmod(self.path, 0o600)\n",
                "        if not existed:\n"
                "            self.path.touch(mode=0o644)\n"
                "        os.chmod(self.path, 0o644)\n",
            ),
            (
                "        try:\n"
                "            os.chmod(self.path, 0o600)\n",
                "        try:\n"
                "            os.chmod(self.path, 0o644)\n",
            ),
        ),
        ("tests/assistant/test_memory_store.py::test_schema_init_and_permissions",),
        "Memory DB file mode 0600",
        "store",
    ),
    Mutant(
        "S20_store_secret_rejection_skip",
        "src/rei/assistant/memory/store.py",
        ((
            "            if self.detector.contains_secret(text):\n"
            "                raise MemoryWriteRejected(\n"
            "                    f\"memory {field_name} appears to contain a secret\"\n"
            "                )\n",
            "            if False and self.detector.contains_secret(text):\n"
            "                raise MemoryWriteRejected(\n"
            "                    f\"memory {field_name} appears to contain a secret\"\n"
            "                )\n",
        ),),
        ("tests/assistant/test_memory_store.py",),
        "Memory secret rejection",
        "store",
    ),
    Mutant(
        "S21_store_edit_secret_rejection_skip",
        "src/rei/assistant/memory/store.py",
        ((
            "        new_key = existing.key if key is None else key\n"
            "        self._check_text(key=new_key, value=value)\n",
            "        new_key = existing.key if key is None else key\n",
        ),),
        ("tests/assistant/test_memory_store.py::test_secret_and_unconfirmed_writes_rejected",),
        "Memory edit secret rejection",
        "store",
    ),
    # voice/endpointing.py and streaming_vad.py
    Mutant(
        "S22_endpointing_pre_roll_off_by_one",
        "src/rei/assistant/voice/endpointing.py",
        ((
            "        return max(1, self.pre_roll_ms // self.frame_ms)\n",
            "        return max(1, self.pre_roll_ms // self.frame_ms + 1)\n",
        ),),
        ("tests/assistant/test_m1_hardening.py::test_endpointer_pre_roll_length_max_utterance_and_flush",),
        "Pre-roll length exact",
        "voice",
    ),
    Mutant(
        "S23_endpointing_max_utterance_skip",
        "src/rei/assistant/voice/endpointing.py",
        ((
            "    def max_utterance_frames(self) -> int:\n"
            "        return max(self.min_utterance_frames, self.max_utterance_ms // self.frame_ms)\n",
            "    def max_utterance_frames(self) -> int:\n"
            "        return 10_000_000\n",
        ),),
        ("tests/assistant/test_m1_hardening.py::test_endpointer_pre_roll_length_max_utterance_and_flush",),
        "Max-utterance enforcement",
        "voice",
    ),
    Mutant(
        "S24_endpointing_flush_noop",
        "src/rei/assistant/voice/endpointing.py",
        ((
            "    def flush(self) -> UtteranceEvent | None:\n"
            "        return self._finalize(\"flush\")\n",
            "    def flush(self) -> UtteranceEvent | None:\n"
            "        return None\n",
        ),),
        ("tests/assistant/test_m1_hardening.py::test_endpointer_pre_roll_length_max_utterance_and_flush",),
        "Endpointer flush behaviour",
        "voice",
    ),
    Mutant(
        "S25_endpointing_onset_confirm_off_by_one",
        "src/rei/assistant/voice/endpointing.py",
        ((
            "                if self._speech_streak >= self.config.onset_confirm_frames:\n",
            "                if self._speech_streak >= self.config.onset_confirm_frames + 1:\n",
        ),),
        ("tests/assistant/test_m1_hardening.py::test_endpointer_pre_roll_length_max_utterance_and_flush",),
        "Onset confirmation frames",
        "voice",
    ),
    Mutant(
        "S26_streaming_vad_lookahead_off_by_one",
        "src/rei/assistant/voice/streaming_vad.py",
        ((
            "        target = n if final_flush else max(0, n - r)\n",
            "        target = n if final_flush else max(0, n - r - 1)\n",
        ),),
        (
            "tests/assistant/test_m1_hardening.py::test_streaming_vad_lookahead_and_flush_behaviour",
            "tests/assistant/test_voice_a2a.py::test_streaming_vad_parity_500_seeded_cases",
        ),
        "Streaming VAD lookahead off-by-one",
        "voice",
    ),
    Mutant(
        "S27_streaming_vad_flush_noop",
        "src/rei/assistant/voice/streaming_vad.py",
        ((
            "    def flush(self) -> list[bool]:\n"
            "        \"\"\"Finalize any buffered frames waiting on lookahead (drops incomplete tail frame).\"\"\"\n"
            "        return self._drain_ready(final_flush=True)\n",
            "    def flush(self) -> list[bool]:\n"
            "        \"\"\"Finalize any buffered frames waiting on lookahead (drops incomplete tail frame).\"\"\"\n"
            "        return []\n",
        ),),
        ("tests/assistant/test_m1_hardening.py::test_streaming_vad_lookahead_and_flush_behaviour",),
        "Streaming VAD flush behaviour",
        "voice",
    ),
    Mutant(
        "S28_streaming_vad_hangover_skip",
        "src/rei/assistant/voice/streaming_vad.py",
        ((
            "            self._hangover_remaining = self.config.hangover_frames\n",
            "            self._hangover_remaining = 0\n",
        ),),
        ("tests/assistant/test_voice_a2a.py::test_streaming_vad_parity_500_seeded_cases",),
        "Streaming VAD hangover",
        "voice",
    ),
    Mutant(
        "S29_streaming_vad_min_duration_lookahead_floor",
        "src/rei/assistant/voice/streaming_vad.py",
        ((
            "        min_frames = math.ceil(self.min_segment_duration * 1000.0 / self.frame_ms)\n",
            "        min_frames = math.floor(self.min_segment_duration * 1000.0 / self.frame_ms)\n",
        ),),
        ("tests/assistant/test_m1_hardening.py::test_streaming_vad_lookahead_and_flush_behaviour",),
        "Min-segment lookahead ceil",
        "voice",
    ),
    # voice/speech_renderer.py
    Mutant(
        "S30_renderer_code_block_skip",
        "src/rei/assistant/voice/speech_renderer.py",
        ((
            "    out = _CODE_BLOCK_RE.sub(\" (code omitted, details are on screen) \", text)\n",
            "    out = text\n",
        ),),
        ("tests/assistant/test_m1_hardening.py::test_speech_renderer_markdown_and_code_block_stripping",),
        "Code-block stripping",
        "renderer",
    ),
    Mutant(
        "S31_renderer_markdown_link_skip",
        "src/rei/assistant/voice/speech_renderer.py",
        ((
            "    out = _MD_LINK_RE.sub(r\"\\1\", out)\n",
            "    pass  # MUTANT: markdown links not stripped\n",
        ),),
        ("tests/assistant/test_m1_hardening.py::test_speech_renderer_markdown_and_code_block_stripping",),
        "Markdown link stripping",
        "renderer",
    ),
    Mutant(
        "S32_renderer_bold_italic_skip",
        "src/rei/assistant/voice/speech_renderer.py",
        ((
            "    out = _BOLD_ITALIC_RE.sub(\"\", out)\n",
            "    pass  # MUTANT: bold/italic markers not stripped\n",
        ),),
        ("tests/assistant/test_m1_hardening.py::test_speech_renderer_markdown_and_code_block_stripping",),
        "Bold/italic markdown stripping",
        "renderer",
    ),
    Mutant(
        "S33_renderer_inline_code_skip",
        "src/rei/assistant/voice/speech_renderer.py",
        ((
            "    out = _INLINE_CODE_RE.sub(r\"\\1\", out)\n",
            "    pass  # MUTANT: inline code backticks not stripped\n",
        ),),
        ("tests/assistant/test_m1_hardening.py::test_speech_renderer_markdown_and_code_block_stripping",),
        "Inline code stripping",
        "renderer",
    ),
    Mutant(
        "S34_renderer_table_skip",
        "src/rei/assistant/voice/speech_renderer.py",
        ((
            "    if had_table:\n"
            "        out = _TABLE_ROW_RE.sub(\"\", out)\n"
            "        out += \" Table details are on screen.\"\n",
            "    if False and had_table:\n"
            "        out = _TABLE_ROW_RE.sub(\"\", out)\n"
            "        out += \" Table details are on screen.\"\n",
        ),),
        ("tests/assistant/test_m1_hardening.py::test_speech_renderer_markdown_and_code_block_stripping",),
        "Markdown table stripping",
        "renderer",
    ),
)


def _copy_repo(destination: Path) -> None:
    shutil.copytree(
        REPO_ROOT,
        destination,
        ignore=shutil.ignore_patterns(
            ".git",
            ".venv",
            "__pycache__",
            ".pytest_cache",
            ".ruff_cache",
            ".mypy_cache",
            "*.pyc",
        ),
        symlinks=True,
    )


def _apply_mutant(root: Path, mutant: Mutant) -> tuple[bool, str]:
    for rel_file, old, new in (
        (mutant.file, old, new)
        for old, new in mutant.replacements
    ):
        path = root / rel_file
        if not path.exists():
            return False, f"missing file {rel_file}"
        text = path.read_text(encoding="utf-8")
        count = text.count(old)
        if count != 1:
            return False, f"pattern matched {count} times in {rel_file}"
        path.write_text(text.replace(old, new, 1), encoding="utf-8")
    try:
        for rel_file in {mutant.file, *mutant.extra_files}:
            py_compile.compile(str(root / rel_file), doraise=True)
    except py_compile.PyCompileError as exc:
        return False, f"compile error: {exc}"
    return True, ""


def _run_mutant(mutant: Mutant, temp_root: Path) -> dict[str, object]:
    result: dict[str, object] = {
        "id": mutant.mutant_id,
        "file": mutant.file,
        "area": mutant.area,
        "description": mutant.description,
        "tests": list(mutant.tests),
    }
    with tempfile.TemporaryDirectory(
        prefix=f"mut-{mutant.mutant_id[:8]}-", dir=temp_root
    ) as tmp:
        root = Path(tmp) / "repo"
        _copy_repo(root)
        ok, message = _apply_mutant(root, mutant)
        if not ok:
            result.update(status="INVALID", detail=message)
            return result
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        cmd = [
            str(PYTHON),
            "-m",
            "pytest",
            "-q",
            "--no-header",
            "-p",
            "no:cacheprovider",
            "--tb=no",
            *mutant.tests,
        ]
        proc = subprocess.run(
            cmd,
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
        )
        output = (proc.stdout + proc.stderr).strip()
        last_line = output.splitlines()[-1] if output else ""
        result.update(
            status="KILLED" if proc.returncode != 0 else "SURVIVED",
            returncode=proc.returncode,
            summary=last_line[-300:],
        )
        return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=["first", "second", "all"], nargs="?", default="all")
    parser.add_argument("--only", default="", help="comma-separated mutant id prefixes")
    parser.add_argument("--json", default="", help="write full JSON results to this path")
    args = parser.parse_args()

    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    mutants: list[Mutant]
    if args.suite == "first":
        mutants = list(FIRST_ROUND)
    elif args.suite == "second":
        mutants = list(SECOND_ROUND)
    else:
        mutants = [*FIRST_ROUND, *SECOND_ROUND]
    if args.only:
        prefixes = tuple(x.strip() for x in args.only.split(",") if x.strip())
        mutants = [m for m in mutants if m.mutant_id.startswith(prefixes)]

    results: list[dict[str, object]] = []
    for mutant in mutants:
        res = _run_mutant(mutant, TMP_ROOT)
        results.append(res)
        print(
            f"{res['status']:8s} {res['id']}: {res.get('summary', res.get('detail', ''))}",
            flush=True,
        )
    total = len(results)
    invalid = sum(1 for r in results if r["status"] == "INVALID")
    killed = sum(1 for r in results if r["status"] == "KILLED")
    survived = [str(r["id"]) for r in results if r["status"] == "SURVIVED"]
    valid = total - invalid
    rate = (killed / valid * 100.0) if valid else 0.0
    print(f"\nTOTAL={total} VALID={valid} KILLED={killed} SURVIVED={len(survived)} INVALID={invalid}")
    print(f"MATCHED_KILL_RATE={rate:.1f}%")
    if survived:
        print("SURVIVORS=" + ",".join(survived))
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
