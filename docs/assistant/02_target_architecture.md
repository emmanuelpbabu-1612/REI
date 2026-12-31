# 02 — Target Architecture

Status: proposal for Stage 1 review (A0). Nothing here is implemented yet.

## 1. Core shape

- **One headless daemon** (`rei-assistantd`, later `systemd --user` unit) owns audio, state, policy, tools, memory and models.
- **Thin clients** (`rei-assistant` CLI, text REPL, TUI, Qt UI) are separate processes talking to the daemon over a versioned JSON-lines protocol on a Unix socket in `$XDG_RUNTIME_DIR/rei-assistant/` (directory 0700, socket 0600, peer uid checked with `SO_PEERCRED`).
- **Everything external is a port** (`Protocol`) with a real adapter and a fake. Unit tests run only on fakes.
- **The LLM proposes; the deterministic policy engine decides; the executor acts; the honesty composer reports.**
- **Single conversation state machine**; components emit typed events on an in-process bus. No component mutates session state outside the state machine.

## 2. Component diagram

```mermaid
flowchart LR
    subgraph Clients["Thin clients (separate processes)"]
        CLI["CLI / text REPL"]
        UI["Qt UI (PySide6) / Quickshell panel"]
        PANIC["panic hotkey client"]
    end

    subgraph Daemon["rei-assistantd (asyncio, non-root)"]
        IPC["IPC server<br/>Unix socket 0600<br/>JSON-lines v1"]
        BUS["Event bus"]
        SM["Conversation state machine"]
        SESSION["Session / turn manager<br/>trace IDs, budgets"]
        CAP["Capture thread<br/>ring buffer 16k mono"]
        SVAD["StreamingVAD<br/>causal REI cascade"]
        ENDP["Endpointing<br/>pre-roll 300ms, tail 700ms"]
        ACT["Activation<br/>PTT / wake word (A7)"]
        STT["STT port"]
        CTX["Context + memory retrieval"]
        LLM["LLM port<br/>streaming tool calls"]
        POLICY["Policy engine<br/>pure, deterministic"]
        CONF["Confirmation manager<br/>plan hash + 60s expiry"]
        EXEC["Executor<br/>timeouts, budgets, cancel"]
        TOOLS["Tool registry<br/>T0-T3"]
        RENDER["Speech renderer<br/>sentence chunks"]
        TTS["TTS port"]
        AUDIO_OUT["Playback / barge-in"]
        MEM["Memory store<br/>SQLite FTS5"]
        AUDIT["Audit log<br/>hash-chained JSONL"]
        LOG["Structured JSON logs<br/>trace events"]
        NET["Network policy choke point"]
    end

    subgraph External["Real adapters (behind ports)"]
        MIC["PipeWire mic<br/>(sounddevice)"]
        SPK["Speaker"]
        OLL["Ollama / OpenAI-compatible"]
        STTREAL["faster-whisper"]
        TTSREAL["Piper + voice model"]
        DESK["Desktop backends<br/>D-Bus/MPRIS, niri msg, AT-SPI,<br/>uinput, grim+tesseract"]
        WEB["Isolated Playwright browser"]
        KR["gnome-keyring via Secret Service"]
    end

    CLI --> IPC
    UI --> IPC
    PANIC --> IPC
    IPC <--> BUS
    IPC <--> SM
    CAP --> SVAD
    CAP --> ENDP
    ENDP --> BUS
    ACT --> SM
    SVAD --> ACT
    MIC --> CAP
    BUS --> SESSION
    SESSION --> SM
    SESSION --> STT
    STT --> STTREAL
    SESSION --> CTX
    CTX --> MEM
    SESSION --> LLM
    LLM --> NET
    NET --> OLL
    LLM --> POLICY
    POLICY --> EXEC
    POLICY --> CONF
    CONF --> IPC
    CONF --> EXEC
    EXEC --> TOOLS
    TOOLS --> DESK
    TOOLS --> WEB
    TOOLS --> AUDIT
    EXEC --> AUDIT
    SESSION --> RENDER
    RENDER --> TTS
    TTS --> TTSREAL
    TTSREAL --> AUDIO_OUT
    AUDIO_OUT --> SPK
    AUDIO_OUT -->|"half-duplex gate / AEC ref"| CAP
    SESSION --> LOG
    CTX --> AUDIT
    SESSION --> KR
```

## 3. Process and concurrency model

```mermaid
flowchart TB
    subgraph Process["rei-assistantd process (uid 1000, systemd --user)"]
        subgraph Thread["Dedicated audio thread (never awaits)"]
            CB["PortAudio callback<br/>no alloc, no log, no lock<br/>copy into bounds-checked ring"]
        end
        subgraph Loop["asyncio event loop"]
            Q["Bounded queue<br/>(drop-oldest policy, counter)"]
            T1["Turn task<br/>TaskGroup, cancel scope/token"]
            T2["Tool task(s)<br/>per-call timeout"]
            T3["LLM stream task"]
            T4["TTS / playback task"]
            IPCS["IPC connection tasks"]
            WATCH["Watchdog: queue depth,<br/>jitter, mic loss, budget"]
        end
        BUS2["Event bus (in-process)"]
        DB["SQLite (WAL, 600)<br/>memory / tasks"]
        FILES["State dir JSONL<br/>audit log"]
    end
    MIC2["PipeWire source"] --> CB --> Q --> SVAD2["StreamingVAD / endpoint"]
    SVAD2 --> BUS2
    BUS2 --> T1
    T1 --> T2 & T3 & T4
    WATCH --> IPCS
    T2 --> DB
    T2 --> FILES
    T1 <--> IPCS
```

Rules:

- Audio capture runs in a dedicated thread (PortAudio callback or `sounddevice.InputStream` callback). The callback does only: bounds check, write to a preallocated lock-free ring buffer, increment an atomic frame counter, set an overflow flag. No Python allocations/logging/await.
- The asyncio loop consumes fixed 20 ms frames from a bounded queue. Backpressure is explicit: if the loop falls behind, policy is drop-oldest for non-speech and flag an `audio_overflow` event + counter; the turn trace records it.
- Every long operation (LLM stream, STT, TTS, tool call, browser action) accepts a `CancellationToken` and is cancelled on barge-in, panic, timeout, or budget exhaustion. `asyncio.TaskGroup` owns child tasks so no orphan tasks survive a turn.
- Capture continues during speaking only if AEC is enabled; otherwise the mic is gated (half-duplex) and barge-in is hotkey-only.

## 4. State machine

States: `Idle, Listening, WakeDetected, Capturing, Transcribing, Thinking, Executing, AwaitingConfirmation, Speaking, Interrupted, Cancelled, Error`.

Meaning:
- `Idle` — no active turn; wake word / VAD detector armed if configured; mic indicator reflects whether capture is physically open.
- `WakeDetected` — wake token matched; pre-roll is being retained and session opening.
- `Listening` — session open, mic live, awaiting speech start in follow-up window (no active utterance yet).
- `Capturing` — user speech/PTT is being recorded (endpointing active).
- `Transcribing` — final audio being decoded by STT.
- `Thinking` — LLM generating / planning (no tool executing).
- `Executing` — an approved tool call is running (sandboxed, timed).
- `AwaitingConfirmation` — policy returned `confirm`; waiting for trusted-channel decision, bound to plan hash, TTL 60 s.
- `Speaking` — TTS playing (or text reply displayed and follow-up window active afterwards).
- `Interrupted` — barge-in detected; cancellation in flight (audio stopped ≤300 ms), awaiting capture/idle decision.
- `Cancelled` — terminal state for a cancelled turn; cleanup done; transitions immediately to `Idle` (one event-loop tick).
- `Error` — terminal state for a failed turn (mic loss, STT failure, daemon error); reports via client/event or TTS text, then to `Idle`.

### 4.1 Transition table

`cancel` = explicit user cancel/`rei panic`/session revoke. `barge` = speech/hotkey interruption while assistant is producing output. Only the rows below are legal; the implementation test enumerates all 12×12 (state, event-trigger) pairs and rejects anything not listed.

| From | Event / trigger | To | Notes |
|---|---|---|---|
| Idle | wake word matched | WakeDetected | wake path only when enabled |
| Idle | PTT press / "start listening" | Capturing | pre-roll included |
| Idle | mic device lost | Error | recoverable; microphone indicator off |
| Listening | VAD speech start | Capturing | follows session follow-up window |
| Listening | follow-up timeout | Idle | session closed |
| Listening | cancel | Cancelled | |
| Listening | mic device lost | Error | |
| WakeDetected | session opened | Capturing | pre-roll attached |
| WakeDetected | no speech within timeout | Idle | |
| WakeDetected | cancel | Cancelled | |
| Capturing | endpoint (silence / PTT release / max length) | Transcribing | min-length check first; too short → Idle |
| Capturing | cancel | Cancelled | |
| Capturing | mic device lost | Error | partial audio discarded |
| Transcribing | transcript ready | Thinking | |
| Transcribing | empty/confidence reject | Speaking | ask to repeat via TTS (or Idle if TTS unavailable) |
| Transcribing | STT failure | Error | fall back to text notice; no persistence |
| Transcribing | cancel / barge | Cancelled | |
| Thinking | no tool call, final answer ready | Speaking | |
| Thinking | policy = allow, tool call validated | Executing | |
| Thinking | policy = confirm | AwaitingConfirmation | preview + plan hash sent to trusted client |
| Thinking | policy = deny | Thinking | denial fed back as tool result (no execution) |
| Thinking | barge / cancel | Interrupted / Cancelled | |
| Thinking | budget exhausted / loop detected | Speaking | honest "couldn't finish" reply, no false claim |
| Executing | tool result (success or failure) | Thinking | result record + evidence; LLM continues or finalises |
| Executing | tool timeout/cancel per token | Thinking | error result, no retry beyond bound |
| Executing | barge / cancel | Interrupted / Cancelled | executor must stop child process |
| Executing | infrastructure failure | Error | |
| AwaitingConfirmation | confirmed (same plan hash, unexpired, trusted channel) | Executing | re-run policy pre-check immediately before execution |
| AwaitingConfirmation | denied / expired / hash mismatch | Cancelled | reason logged; no execution |
| AwaitingConfirmation | barge / cancel | Cancelled | |
| Speaking | playback finished, session open | Listening | follow-up window |
| Speaking | playback finished, session closed | Idle | |
| Speaking | barge while playing | Interrupted | stop audio ≤300 ms, cancel TTS stream |
| Speaking | cancel | Cancelled | stop audio ≤300 ms |
| Interrupted | new speech/PTT captured | Capturing | context notes reply was interrupted |
| Interrupted | nothing heard / timeout | Idle | |
| Interrupted | cancel | Cancelled | |
| Cancelled | cleanup complete | Idle | automatic |
| Error | error reported/handled | Idle | automatic |
| any state except Idle/Cancelled/Error | `cancel` (token revoke, panic) | Cancelled | safety invariant |
| any state except Idle/Error | fatal daemon/mic failure | Error | |

Invariants tested exhaustively:
1. Only table transitions succeed; every other (state × event) pair raises `IllegalTransition` and leaves state unchanged.
2. `Cancelled` and `Error` always reach `Idle` with no active tasks, no open confirmation, and audio stopped.
3. `cancel` from any non-idle state reaches a safe terminal state; `panic` additionally revokes session permissions and mutes mic before transitioning.
4. `AwaitingConfirmation` never transitions to `Executing` without a matching `Confirmation` approval object (plan hash + channel + within TTL).
5. No transition into `Executing` bypasses `PolicyEngine.decide`.

## 5. Tool-call sequence (policy, confirmation, evidence)

```mermaid
sequenceDiagram
    autonumber
    participant U as User / client
    participant SM as State machine
    participant LLM as LLM adapter
    participant REG as Tool registry
    participant POL as Policy engine
    participant CONF as Confirmation manager
    participant EX as Executor
    participant T as Tool backend
    participant AUD as Audit log

    LLM->>SM: tool_call(name, args_json, provenance)
    SM->>REG: resolve(name), validate schema
    REG-->>SM: ValidatedCall | ValidationError
    alt invalid or unknown tool
        SM->>AUD: record(deny: invalid_args/unknown_tool)
        SM-->>LLM: tool_result(error record)
    else valid
        SM->>POL: decide(tool, args, scope, taint, caps, mode, limits)
        POL-->>SM: allow | confirm(tier, preview) | deny(reason)
        alt deny
            SM->>AUD: record(decision=deny, reason)
            SM-->>LLM: tool_result(denied, evidence id)
        else confirm
            SM->>CONF: create(plan_hash, preview, ttl=60s, tier)
            CONF->>U: trusted-channel prompt (UI click / hotkey chord / typed phrase)
            U-->>CONF: approve / deny
            alt approved and hash matches and unexpired
                SM->>POL: re-decide (state may have changed)
                SM->>EX: execute(call, token, budget)
                EX->>T: run (argv, sandbox, scrubbed env, timeout)
                T-->>EX: output (size-capped)
                EX->>AUD: record(decision, confirmation channel, result)
                SM-->>LLM: tool_result(success, evidence_id, summary)
            else denied/expired
                SM->>AUD: record(denied/expired)
                SM-->>LLM: tool_result(denied)
            end
        else allow
            SM->>EX: execute(call, token, budget)
            EX->>T: run
            T-->>EX: output
            EX->>AUD: record(decision, result)
            SM-->>LLM: tool_result(success, evidence_id, summary)
        end
    end
    LLM-->>SM: final answer bound to evidence ids
    SM->>SM: honesty composer checks every completion claim
    SM->>U: speech / text + evidence summary
```

Key rules:

- Tool arguments are validated against a typed schema before policy sees them. Unknown keys/type errors are denied, never coerced silently.
- `provenance`/taint is computed by the context builder, not the LLM: any content from web/file/OCR/clipboard/tool output is marked `untrusted`. A tool call whose arguments derive from untrusted content is escalated one tier and annotated in the preview.
- Confirmation is bound to a canonical hash of (tool name, validated args, working dir/scope, plan steps so far). Any change invalidates it. TTL 60 s. T2 default channel is UI click/hotkey chord/typed phrase, not voice. T3 always requires trusted channel and is disabled by default.
- The executor never invokes a shell by default: argv lists only, scrubbed environment, pinned cwd, output cap, timeout, cancellation, and (for command tools) bubblewrap sandbox.
- The **honesty composer** builds the final reply from tool-result records. A completion claim ("done", "deleted", "opened", "tests pass") must match a successful result record with a fresh `evidence_id`; otherwise the claim is blocked and rewritten to state what actually happened (failure/not run/needs confirmation). Evidence IDs appear in the trace, not necessarily spoken text.

## 6. Data flow for one voice turn

```mermaid
sequenceDiagram
    autonumber
    participant Mic as Mic (PipeWire)
    participant Cap as Capture thread
    participant VAD as StreamingVAD + Endpoint
    participant SM as State machine / session
    participant STT as STT
    participant Mem as Memory
    participant LLM as LLM
    participant Pol as Policy
    participant Tool as Executor/tool
    participant TTS as TTS
    participant Spk as Speaker
    participant UI as Client UI

    Mic->>Cap: 48k stereo frames
    Cap->>Cap: resample/downmix (PipeWire or streaming resampler), ring buffer
    Cap->>VAD: 16k mono 20ms frames
    Note over VAD: state Idle/Listening; VAD + activation gated
    VAD->>SM: WakeDetected / PTT pressed / speech_start (with 300ms pre-roll)
    SM->>UI: state event (visible mic indicator ON)
    VAD->>VAD: capture + endpoint (700ms trailing silence, max length)
    VAD->>SM: endpoint → turn audio
    SM->>STT: decode utterance (cancel token)
    STT-->>SM: transcript + confidence + timings
    SM->>Mem: retrieve approved memories (relevance-gated)
    SM->>SM: build prompt: persona + context + untrusted delimiters + taint map
    SM->>LLM: stream chat with tool schemas
    LLM-->>SM: tokens / tool_call
    SM->>Pol: validate + decide
    Pol-->>SM: allow/confirm/deny
    opt tool execution
        SM->>Tool: approved call
        Tool-->>SM: ToolResult + evidence_id
    end
    SM->>SM: compose reply from evidence; spoken-style lint
    SM->>TTS: sentence chunk 1
    TTS-->>Spk: audio chunk 1 (first audio target ≤300ms after text)
    SM->>UI: text + states + timings
    SM->>SM: log latency trace: speech_end..audio_done
    SM->>SM: state Speaking → Listening/Idle
```

Latency trace timestamps (recorded as structured events with the same trace ID): `t_speech_end, t_endpoint, t_stt_done, t_llm_first_token, t_first_tool, t_tts_first_audio, t_audio_done`. Endpoint delay is measured but not counted in the response latency budget (it is part of natural speech time).

## 7. Ports and adapters (Protocols with fakes)

| Port | Methods (sketch) | Real adapter | Fake |
|---|---|---|---|
| `AudioCapture` | `open(device)`, `frames()`, `close()`, `device_lost` | sounddevice/PipeWire | scripted PCM frames |
| `AudioOutput` | `play(chunks)`, `stop()`, `is_playing` | sounddevice/PipeWire | instant fake with timing |
| `VadEngine` | `score(frame)`, `predict(frame)` | REI `EnergyVAD`/`WebRTCVAD` (streaming wrapper) | threshold fake |
| `WakeWord` | `feed(frame) -> bool`, `reset()` | openWakeWord (A7) | scripted triggers |
| `Stt` | `transcribe(audio, cancel) -> Transcript` | faster-whisper | canned transcripts |
| `Tts` | `synthesize(text_chunk, voice) -> audio`, `cancel()` | Piper | timed fake |
| `Llm` | `stream(messages, tools, cancel) -> AsyncIterator[LlmChunk]` | Ollama / OpenAI-compatible | scripted chunks/tool calls |
| `Desktop` | capabilities + app/file/media/notification/screenshot/input methods | Niri/D-Bus/AT-SPI/uinput/grim | recording fake |
| `Browser` | `open`, `allowed_domains`, `read_page` | isolated Playwright | fake pages |
| `MemoryStore` | `put/list/get/edit/delete/export/wipe` | SQLite FTS5 | in-memory |
| `Secrets` | `get/set/delete` | keyring via Secret Service / env | dict fake |
| `Clock` | `now()`, `monotonic()`, `sleep` | system clock | deterministic fake |
| `CommandRunner` | `run(argv, timeout, scope, env)` | bwrap/systemd-run executor | canned results |

A missing optional extra produces a clear `CapabilityUnavailable` diagnostic naming the extra and install hint, never an import traceback.

## 8. Configuration, secrets, networking

- Layering: built-in defaults < `$XDG_CONFIG_HOME/rei/assistant.toml` < `REI_ASSISTANT_*` environment variables < CLI flags.
- TOML via stdlib `tomllib` (3.11+); parsed into frozen dataclasses with range/type validation. Unknown keys rejected (or warn+fail in strict mode) to avoid silent misconfiguration.
- XDG paths: config `~/.config/rei/`, data `~/.local/share/rei/`, cache `~/.cache/rei/`, state `~/.local/state/rei/`, runtime `$XDG_RUNTIME_DIR/rei-assistant/`. All directories 0700, files 0600.
- Secrets only from environment variables or system keyring (`org.freedesktop.secrets`, gnome-keyring present; CLI fallback `secret-tool`). Never in TOML, logs, memory, audit log, prompts, or repo. Secret detector runs before memory persistence and log redaction.
- Network policy: `offline | allow_listed_providers | open`, single enforcement point in the HTTP/model-provider adapter (`NetworkGateway`): refuses forbidden hosts/ports, resolves allowlisted provider names to configured endpoints, and is tested under `offline` by monkeypatching/blocking `socket.socket` with an assertion that no connection is attempted. Local providers (Ollama on loopback) are allowed only if policy says so (`offline` permits loopback model server if explicitly configured; default is no outbound socket). Exact semantics documented in ADR-0018.

## 9. Observability and diagnostics

- JSON logs to stderr/journal and `$XDG_STATE_HOME/rei/assistant.log` (rotation), fields: `ts, level, component, trace_id, event, data`; redaction of secret patterns and raw audio never logged.
- Trace events and timings per turn; resource counters (capture queue depth, overflows, callback jitter) sampled.
- `rei-assistant doctor`: session type/compositor, PipeWire/Pulse, input/output devices and rates, AEC availability, model files/checksums, extras, keyring, socket permissions, network policy, optional backend capabilities (niri binds, AT-SPI bus, uinput access, portals, screenshots, browser sandbox), and actionable fixes.
- `rei-assistant audit`, `memory`, `panic`, `config show`, `doctor` as CLI commands (assistant-only entry point; existing `rei` CLI untouched).

## 10. Architectural boundaries

- `src/rei/assistant/**` may import `rei.audio`, `rei.engines`, `rei.postprocessing`, `rei.pipeline` (VAD foundation). It should **not** import `rei.evaluation` at runtime (proposed; offline scenario/eval tooling lives in `scripts` or tests and may import both).
- `rei` VAD/evaluation packages must never import `rei.assistant`, enforced by an AST import-boundary test in A1 and every milestone.
- Assistant code lives only under `src/rei/assistant/` and `tests/assistant/`; `pyproject.toml` changes are additive (extras, console script), existing entry points/tests unchanged.
