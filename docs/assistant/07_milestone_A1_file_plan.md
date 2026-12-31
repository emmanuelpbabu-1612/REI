# 07 — Milestone A1 File Plan (text-only foundation, fakes only)

Status: **A1 implemented** (see `10_milestone_A1_report.md` for exact files, test counts and demo output). A1 adds no audio, no models, no network, no hardware dependencies. Runtime dependencies stay as today (`numpy`, `scipy`, `soundfile`, `webrtcvad-wheels`); A1 assistant code uses the standard library only. `keyring` is a lazy optional import (if the approved package is installed) with an env fallback.

## 1. Files to modify (additive only)

| File | Change |
|---|---|
| `pyproject.toml` | Add `[project.scripts] rei-assistant = "rei.assistant.cli:main"`. Add pytest markers `hardware`, `realmodel`, `ui` (additive, no existing markers changed). Add an empty/minimal `[project.optional-dependencies]` only if needed; no new runtime dependencies in A1. Do not change `requires-python`/`ruff.target-version` until Open Question 3 is answered. |
| `README.md` | Optional: add a short "Assistant (experimental)" pointer to docs; no change required if user prefers README untouched. |

No existing file under `src/rei/` or `tests/` is modified. No protected path (`src/rei/evaluation/`, `tests/golden/`, `data/`, `configs/tuning_protocol*`) is touched.

## 2. Files to create under `src/rei/assistant/`

All new files. Exact names may be adjusted during implementation but the ownership boundaries are fixed; any added module must be listed in the final A1 report.

### 2.1 Core

| File | Contents / public surface | Est. LOC |
|---|---|---|
| `__init__.py` | `__version__`, package docstring | 5 |
| `__main__.py` | `python -m rei.assistant` → `cli.main()` | 5 |
| `core/events.py` | `Event` base (`trace_id`, `seq`, `ts`, `kind`), typed events (`SpeechStart`, `SpeechEnd`, `TranscriptReady`, `LlmToken`, `ToolProposed`, `PolicyDecided`, `ToolResulted`, `StateChanged`, `ConfirmationRequested`, `ConfirmationResolved`, `CancelRequested`, `ErrorOccurred`), `EventBus` with `subscribe(kind) -> Subscription`, `publish(event) -> None`, async subscriber dispatch, bounded per-subscriber queue with overflow counter. | 180 |
| `core/state_machine.py` | `ConversationState(StrEnum)`, `Trigger(StrEnum)` / event classes, `TRANSITIONS: Mapping[tuple[ConversationState, Trigger], ConversationState]`, `StateMachine` with `state`, `can_handle(trigger)`, `handle(trigger) -> ConversationState`, `on_transition` callbacks, `IllegalTransition(StateError)`. Implements the table in `02_target_architecture.md` §4. | 200 |
| `core/cancellation.py` | `CancellationToken` (`cancelled`, `reason`, `wait()`, `raise_if_cancelled()`), `CancellationSource` (`token`, `cancel(reason)`, `reset()`), linked child tokens; works with asyncio tasks and threads. | 80 |
| `core/session.py` | `TurnBudget` (max_steps, max_tool_calls, wall_seconds, rate limits), `Turn` (`trace_id`, `state`, `started_at`, budget counters, `cancel()`), `Session` (`session_id`, active turn, permissions/capability set, creation/expiry). Injected `Clock`. | 150 |
| `core/network.py` | `NetworkMode(StrEnum): OFFLINE, ALLOW_LISTED_PROVIDERS, OPEN`; `NetworkGateway` with `check_host(host, port)`, `open_connection(...)`/`request(...)` refusal in offline mode; `SocketBlocked(PermissionError)`; test helper `blocked_sockets()` context manager that patches `socket.socket.connect/create_connection` to assert no attempt. All outbound calls in future adapters must go through this. | 110 |
| `core/honesty.py` | `CompletionClaim`, `EvidenceRef(result_id, status, summary)`, `ReplyComposer.compose(llm_text, tool_results) -> ComposedReply` which detects success/completion claims (configurable phrase patterns) lacking a matching successful `ToolResult` and rewrites to an honest failure/not-run reply; `ComposedReply(text, rewritten, evidence_ids, notes)`. | 150 |
| `core/daemon.py` | `AssistantDaemon` (`config`, `bus`, `state_machine`, `registry`, `policy`, `audit`, `memory`, `llm`, `composer`), `start()`, `stop()`, `submit_text(text, client) -> TurnHandle`, `confirm(plan_hash, decision, channel)`, `cancel_all(reason)`, `panic()`. Wires IPC + events + pipeline; runs turn as a `TaskGroup` with cancellation token. | 220 |
| `core/ipc.py` | Protocol v1. Constants `PROTOCOL_VERSION = 1`, `MAX_MESSAGE_BYTES = 1_048_576`. `ClientMessage`/`ServerMessage` typed envelopes with strict validation (`hello`, `submit_text`, `confirm`, `cancel`, `panic`, `subscribe`, `get_state`; replies `hello_ok`, `event`, `turn_result`, `confirmation_request`, `error`). `PeerCredentials` using `SO_PEERCRED` (uid must equal daemon uid). `IpcServer` (`serve_unix(path)`, `broadcast(event)`, `request_confirmation(...)`), `IpcClient` (`connect(path)`, `send(msg)`, async iterator of events, `close()`). Socket dir 0700/socket 0600; size and rate caps; malformed JSON → error and connection close without daemon crash. | 320 |

### 2.2 Config

| File | Contents / public surface | Est. LOC |
|---|---|---|
| `config/paths.py` | `XdgPaths.resolve(env=None, home=None)` → `config_dir`, `data_dir`, `cache_dir`, `state_dir`, `runtime_dir` (using `XDG_*` with XDG defaults; runtime under `$XDG_RUNTIME_DIR/rei-assistant`), `ensure_dirs(mode=0o700)`, `audit_log_path`, `memory_db_path`, `socket_path`. | 90 |
| `config/schema.py` | Frozen dataclasses with validation: `AssistantConfig`, `PolicyConfig` (workspace_roots, allowed_capabilities, deny_paths, default tier overrides, rate limits, confirmation_ttl_s=60), `NetworkConfig` (`mode: NetworkMode = OFFLINE`, `allowed_providers`), `MemoryConfig`, `VoiceConfig` (placeholder disabled), `LlmConfig` (provider="fake" default), `LoggingConfig`, `UiConfig`. `validate()` raises `ConfigError` with actionable messages. | 220 |
| `config/loader.py` | `load_config(*, config_path=None, env=os.environ, cli_overrides=None) -> AssistantConfig`. Layering defaults < TOML (stdlib `tomllib`) < `REI_ASSISTANT_*` env < CLI. Rejects unknown keys, wrong types, secrets inside TOML (keys matching secret patterns → error). `Secrets` protocol (`get(name)`, `set`, `delete`) with `EnvSecrets`, `KeyringSecrets` (lazy `import keyring`, clear error if missing), `FakeSecrets` in tests; no secret values logged. | 260 |
| `config/__init__.py` | re-exports | 15 |

### 2.3 Policy

| File | Contents / public surface | Est. LOC |
|---|---|---|
| `policy/tiers.py` | `RiskTier(IntEnum): T0=0, T1=1, T2=2, T3=3`; `PolicyAction(StrEnum): ALLOW, CONFIRM, DENY`; `PolicyRequest` (tool name, validated args, scope paths/domains, provenance/taint, capability enabled, mode, session id, dry_run, rate counters); `Decision` (action, effective_tier, preview, reason, requires_channel, plan_hash); `PolicyEngine.decide(request) -> Decision` (pure). | 220 |
| `policy/scope.py` | `resolve_scoped_path(path, roots) -> Path` with `realpath`/symlink-escape rejection and `PathEscape` error; `DENIED_PATH_PATTERNS` (SSH/GPG keys, `.env`, browser profiles, password stores, token files, `/etc/shadow` etc. — explicit configurable list); `is_within(path, roots)`, `check_scope(...)`. | 140 |
| `policy/taint.py` | `Provenance(StrEnum)` values (`USER_SPEECH`, `USER_TYPED`, `UNTRUSTED_WEB`, `UNTRUSTED_FILE`, `UNTRUSTED_OCR`, `UNTRUSTED_CLIPBOARD`, `UNTRUSTED_TOOL_OUTPUT`, `MEMORY_APPROVED`), `TaintSet`, `is_tainted`, `escalate(tier, taint) -> RiskTier`, `derive_argument_taint(call, taint_map)`. | 90 |
| `policy/confirmations.py` | `ConfirmationRequest`/`PendingConfirmation` (`plan_hash`, `tool`, `args_preview`, `effective_tier`, `created_at`, `expires_at`, `channel`, `single_use`), `canonical_plan_hash(tool, args, scope, steps) -> str` (sha256 over canonical JSON), `ConfirmationManager` (`create`, `list_pending`, `resolve(plan_hash, approved, channel, now)`, `expire(now)`, `revoke_all`). No execution in this module. | 170 |
| `policy/engine.py` | `PolicyEngine` implementation: tier resolution from tool spec + capability toggles + taint escalation + scope checks; rate limits (per-minute/per-task counters injected from session); T3 disabled unless explicitly enabled; confirm channel rules (T2 non-audio default; T3 trusted channel always); returns `Decision` with preview built from redacted args. No LLM/IO inside; clock/counters passed in. | 260 |
| `policy/__init__.py` | re-exports | 15 |

### 2.4 Tools

| File | Contents / public surface | Est. LOC |
|---|---|---|
| `tools/results.py` | `ResultStatus(StrEnum): OK, FAILED, DENIED, TIMEOUT, CANCELLED, INVALID_ARGS, NOT_FOUND`; `Evidence` (`kind`, `ref`, `sha256`, `summary`, `size`), `ToolResult` (`result_id` uuid, `tool`, `status`, `output` (redacted/capped), `evidence`, `started_at`, `duration_ms`, `error`), `ToolError` taxonomy subclasses. `result_id` generated deterministically injectable for tests. | 130 |
| `tools/base.py` | `ToolSpec` (frozen: name, description, input_schema (JSON-Schema-compatible dict), risk_tier, required_capabilities, scope_kind (paths/domains/none), timeout_s, cancellable, idempotent, supports_dry_run, supports_undo, result_schema, tags), `ToolContext` (trace_id, session, cancellation token, clock, scope roots, audit), `Tool` Protocol (`spec`, `validate(args)`, `preview(args)`, `run(args, ctx) -> ToolResult`). | 150 |
| `tools/registry.py` | `ToolRegistry` (`register(tool)`, `get(name)`, `list_specs()`, `validate_call(name, args) -> ValidatedCall | ValidationError`, `describe_for_llm() -> list[dict]`), built-in explicit schema validator (required/type/enum/range/pattern/string length/array items/object additionalProperties=false) — no external dependency. Unknown tool/invalid args raise structured errors, never execute. | 230 |
| `tools/builtin_fake.py` | Deterministic fake tools for A1 demos/tests: `fake_echo`, `fake_get_time` (T0), `fake_create_note` (T1 reversible workspace op), `fake_delete_note` (T2), `fake_fail` (always error), `fake_send` (T3 disabled). No filesystem/network side effects except explicit test workspace files. | 180 |
| `tools/builtin_readonly.py` | Minimal real T0 tools only: `get_system_info` (platform, Python, CPU count, compositor env vars via stdlib; no subprocess) and `read_text_file` (scoped to configured workspace roots, size cap, deny-list, UTF-8/text detection; no audio/data paths). These make A1 demo more than fakes while remaining harmless. | 180 |
| `tools/__init__.py` | re-exports | 15 |

### 2.5 Memory and audit

| File | Contents / public surface | Est. LOC |
|---|---|---|
| `memory/schema.sql` | `memories` table (`id TEXT PK, kind, key, value, source, provenance, created_at, updated_at, confirmed_by_user, sensitivity, expires_at`), `memories_fts` FTS5 virtual table + triggers, `schema_version`. | 60 |
| `memory/store.py` | `MemoryItem` dataclass; `MemoryStore(path)` (`initialize()`, `put(item)` requiring confirmed=True and non-secret, `get(id)`, `list(kind=None)`, `search(query, limit=5)`, `edit(id, value)`, `delete(id)`, `export_json()`, `wipe()`, `close()`), SQLite WAL, 0600 file, no raw secrets, `MemoryWriteRejected` for secret/suspicious content. | 300 |
| `memory/secrets.py` | `SecretDetector` with regex patterns (API keys, AWS keys, bearer tokens, private key blocks, passwords/`password=`, high-entropy hex/base64 strings) and configurable entropy threshold; `redact(text) -> str`; used by memory, logs, audit. | 130 |
| `audit/chain.py` | Canonical JSON serialization, `GENESIS_HASH`, `entry_hash(prev_hash, payload) -> str` (sha256), `verify_chain(entries) -> ChainStatus` (first_bad_index, count). | 70 |
| `audit/log.py` | `AuditEvent` dataclass (trace_id, modality, tool, redacted_args, policy_decision, effective_tier, confirmation_channel, result_status, duration_ms, timestamp), `AuditLog(path)` (`append(event) -> entry`, `iter_entries()`, `verify()`, `tail(n)`), append-only JSONL with hash chain, O_APPEND, 0600, redaction via SecretDetector, file lock for concurrent appends. | 200 |

### 2.6 LLM adapter (fake only)

| File | Contents / public surface | Est. LOC |
|---|---|---|
| `llm/base.py` | `Message` (role, content, provenance), `ToolSpecRef`, `LLMChunk` (text delta | tool_call | done), `ToolCallProposal` (name, args: dict, raw_json, provenance), `LLMProvider` Protocol: `async def stream(messages, tools, *, cancel, trace_id) -> AsyncIterator[LLMChunk]`, `capabilities()`. | 100 |
| `llm/fake.py` | `FakeLLM` scripted by queue of responses: text replies, tool calls, malformed args, "success claim after failed tool", streaming delay via injected Clock; deterministic; records requests. | 140 |
| `llm/__init__.py` | re-exports | 10 |

### 2.7 Observability, clients, CLI

| File | Contents / public surface | Est. LOC |
|---|---|---|
| `observability/logging.py` | `configure_logging(level, json_file=None)`, `get_logger(component)`, JSON formatter with trace_id, redaction filter, no audio/secret fields, rotation. | 130 |
| `observability/tracing.py` | `TraceRecorder(clock)`: `mark(name)`, `events()`, `latency_summary()`, emits trace events; clock-injected. | 100 |
| `observability/doctor.py` | `CheckResult(name, status, detail, fix)`, `run_doctor(config, env=None, proc=Path("/proc")) -> DoctorReport`; checks: Python/venv, config validity, XDG dirs/socket permissions, network policy, session/compositor env, PipeWire/pactl presence (subprocess safe, argv, timeout), audio devices/AEC source (read-only), extras availability, model presence (none in A1), keyring, uinput access, AT-SPI bus, Niri/screenshot tools, memory DB/audit log. Never crashes on missing tools; prints actionable fixes. | 260 |
| `clients/repl.py` | `ReplClient` over `IpcClient`: prompt loop, prints state/tool/policy/confirmation prompts, `:state`, `:cancel`, `:panic`, `:quit`; works with piped stdin for tests. | 180 |
| `cli.py` | `build_parser()` with subcommands `daemon`, `repl`, `doctor`, `audit` (`tail`, `verify`), `memory` (`list`, `show`, `edit`, `delete`, `export`, `wipe`), `panic`, `config show`, `config validate`, `stats`; `main(argv=None) -> int`. Clear diagnostics, no tracebacks for expected errors. | 240 |
| `__init__.py` exports | version | 5 |

**Estimated A1 source size:** ~5,200 LOC across 41 files (range 4,500–6,000), all stdlib. Tests ~2,800–3,500 LOC. Total ~8–9k LOC including tests.

## 3. Tests to create under `tests/assistant/`

| File | Covers (acceptance #) |
|---|---|
| `conftest.py` | fixtures: temp XDG dirs, fake clock, fake secrets, seeded random, memory DB, audit log, daemon on fake LLM, IPC socket pair |
| `test_import_boundaries.py` | AST scan of `src/rei` and `tests`: no `rei.assistant` import anywhere outside `src/rei/assistant/**` and `tests/assistant/**`; no `rei.evaluation` import under `src/rei/assistant/**` (#1) |
| `test_state_machine.py` | exhaustive legal/illegal transitions (12 states × all triggers), IllegalTransition leaves state unchanged; cancel from every state → Cancelled → Idle; invariant checks (#2) |
| `test_cancellation.py` | token cancellation, child propagation, async task group cleanup, idempotency (#2) |
| `test_events.py` | pub/sub, ordering, bounded queue overflow counter, unsubscribe |
| `test_config.py` | defaults < TOML < env < CLI layering; validation errors; secrets rejected in TOML; secret detection (#8) |
| `test_network_policy.py` | `offline` mode blocks socket creation/connect (monkeypatched assert); allow-list behavior; no outbound call in turn (#8) |
| `test_scope.py` | allowlisted roots, `..` traversal, symlink escape, deny-listed paths (`.ssh`, `.env`, browser profile, etc.) (#3) |
| `test_taint.py` | provenance derivation, escalation, argument taint mapping (#3) |
| `test_policy_engine.py` | table-driven all tiers T0–T3, capability toggles, taint escalation, rate limits, channel requirements, determinism (same input → same decision) (#3) |
| `test_confirmations.py` | plan hash binding, TTL 60 s, single-use, mismatch/expired/denied, channel rules (#3, #9) |
| `test_registry.py` | schema validation cases, unknown tool, malformed args/extra keys, result IDs/evidence (#4) |
| `test_tools_fake.py`, `test_tools_readonly.py` | fake tools behavior; read-only scope/size/detect (#4) |
| `test_honesty.py` | fake LLM claims success after failed/timeout/denied tool → composer rewrites; successful tool → claim kept; no tool → ordinary reply (#5) |
| `test_secrets.py` | token/password/private-key detection, entropy, redaction (#7) |
| `test_memory_store.py` | save/list/edit/delete/export/wipe; FTS search; 0600 permissions; secret write rejected; schema init (#7) |
| `test_audit_log.py` | append/order/hash chain verify; tamper (edit/delete/reorder) detected at exact index; redaction; permissions (#6) |
| `test_ipc.py` | Unix socket 0600 + dir 0700; peer credential check (fake other uid rejected); subscribe/events; confirmation request/response; cancel; oversized/malformed JSON rejected; daemon survives (#9) |
| `test_daemon.py` | end-to-end text turn on fakes: input → policy → fake tool → honest reply; confirmation flow; cancel mid-turn; panic revokes (#9, #2) |
| `test_doctor.py` | report contains expected sections; missing commands produce actionable `fix` not crash; offline check; real local run smoke (#10) |
| `test_cli.py` | subcommands parse/run on temp XDG; exit codes; memory/audit commands; no traceback for known errors |
| `test_packaging.py` | `pyproject.toml` has `rei-assistant` script; existing `rei` CLI parser/behavior unchanged (imports only) |

All tests are offline and hardware-free. No test writes outside `tmp_path`; no audio is recorded; no real network.

## 4. Key public signatures (A1 contract)

```python
# core/state_machine.py
class ConversationState(StrEnum):
    IDLE = "idle"; LISTENING = "listening"; WAKE_DETECTED = "wake_detected"
    CAPTURING = "capturing"; TRANSCRIBING = "transcribing"; THINKING = "thinking"
    EXECUTING = "executing"; AWAITING_CONFIRMATION = "awaiting_confirmation"
    SPEAKING = "speaking"; INTERRUPTED = "interrupted"; CANCELLED = "cancelled"; ERROR = "error"

class StateMachine:
    def __init__(self, initial: ConversationState = ConversationState.IDLE,
                 on_transition: Callable[[ConversationState, ConversationState, Trigger], None] | None = None) -> None: ...
    @property
    def state(self) -> ConversationState: ...
    def can_handle(self, trigger: Trigger) -> bool: ...
    def handle(self, trigger: Trigger) -> ConversationState: ...  # raises IllegalTransition

# policy/engine.py
class PolicyEngine:
    def __init__(self, config: PolicyConfig, now: Callable[[], float]) -> None: ...
    def decide(self, request: PolicyRequest, *, rate_state: RateState,
               confirmations: ConfirmationManager) -> Decision: ...

# tools/base.py
class Tool(Protocol):
    @property
    def spec(self) -> ToolSpec: ...
    def validate(self, args: Mapping[str, Any]) -> Mapping[str, Any]: ...
    def preview(self, args: Mapping[str, Any]) -> str: ...
    async def run(self, args: Mapping[str, Any], ctx: ToolContext) -> ToolResult: ...

# memory/store.py
class MemoryStore:
    def __init__(self, path: Path) -> None: ...
    def put(self, item: MemoryItem) -> str: ...
    def list(self, kind: str | None = None) -> list[MemoryItem]: ...
    def search(self, query: str, limit: int = 5) -> list[MemoryItem]: ...
    def edit(self, item_id: str, value: str) -> None: ...
    def delete(self, item_id: str) -> None: ...
    def export_json(self) -> str: ...
    def wipe(self) -> None: ...

# audit/log.py
class AuditLog:
    def __init__(self, path: Path) -> None: ...
    def append(self, event: AuditEvent) -> dict[str, Any]: ...
    def verify(self) -> ChainStatus: ...
    def tail(self, n: int = 20) -> list[dict[str, Any]]: ...

# core/ipc.py
class IpcServer:
    def __init__(self, path: Path, *, expected_uid: int | None = None) -> None: ...
    async def start(self, handler: Callable[[ClientConnection, ClientMessage], Awaitable[None]]) -> None: ...
    async def broadcast(self, event: Event) -> None: ...
    async def stop(self) -> None: ...
```

IPC envelope example:

```json
{"v": 1, "id": "c-17", "type": "submit_text", "payload": {"text": "what time is it?"}}
{"v": 1, "type": "event", "payload": {"kind": "state_changed", "from": "idle", "to": "thinking", "trace_id": "..."}}
{"v": 1, "type": "confirmation_request", "payload": {"plan_hash": "sha256:...", "tier": 2, "preview": "...", "expires_at": 1700000060.0}}
```

## 5. Implementation order (within A1)

1. Config/paths/logging/secrets skeleton + tests.
2. Events, cancellation, state machine (exhaustive table) + tests.
3. Scope, taint, policy engine, confirmations + tests.
4. Tool base/registry/results, fake + read-only tools + tests.
5. Audit chain/log, memory store + tests.
6. Fake LLM, honesty composer + tests.
7. IPC server/client with peer check + tests.
8. Daemon wiring, REPL, CLI, doctor + tests.
9. Import-boundary and packaging tests; run full suite + Ruff; update docs with real results.

## 6. A1 definition of done

- Acceptance tests 1–11 from the brief all exist and pass; full `uv run --offline python -m pytest -q` and `uv run --offline ruff check .` green (existing 181 tests unchanged).
- `rei-assistant doctor` run on this machine with real output recorded in the milestone report (clearly labelling hardware checks vs fakes).
- No new runtime dependency, no network, no audio capture, no model download, no Git writes, no protected file touched.
- Estimator for A1 work: ~1 large implementation pass; report will list every created/modified file and exact test counts.
