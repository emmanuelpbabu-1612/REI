"""Headless assistant daemon wiring bus, policy, tools, audit and IPC."""

from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from ..audit.log import AuditEvent, AuditLog
from ..config.paths import XdgPaths
from ..config.schema import AssistantConfig
from ..llm.base import LLMProvider, Message, ToolCallProposal, ToolSpecRef
from ..llm.fake import FakeLLM
from ..memory.secrets import SecretDetector
from ..memory.store import MemoryStore
from ..policy.confirmations import (
    ConfirmationError,
    ConfirmationManager,
    ConfirmationResolution,
)
from ..policy.engine import PolicyEngine
from ..policy.taint import Provenance
from ..policy.tiers import Decision, PolicyAction, PolicyRequest
from ..tools.base import Tool, ToolContext
from ..tools.builtin_fake import default_fake_tools
from ..tools.builtin_readonly import default_readonly_tools
from ..tools.registry import ToolRegistry, ValidatedCall
from ..tools.results import ResultStatus, ToolResult, ToolValidationError
from .cancellation import CancelledError
from .clock import Clock, SystemClock
from .events import (
    CancelRequested,
    ConfirmationRequested,
    ConfirmationResolved,
    ErrorOccurred,
    Event,
    EventBus,
    LlmToken,
    PolicyDecided,
    StateChanged,
    ToolProposed,
    ToolResulted,
    event_payload,
)
from .ipc import (
    ClientConnection,
    ClientMessage,
    IpcServer,
    ServerMessage,
)
from .session import RateState, Session, Turn, TurnBudget
from .state_machine import ConversationState, IllegalTransition, StateMachine, Trigger


@dataclass
class TurnOutcome:
    trace_id: str
    reply: str
    status: str = "ok"
    rewritten: bool = False
    evidence_ids: list[str] = field(default_factory=list)
    tool_results: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    state: str = "idle"

    def to_payload(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "reply": self.reply,
            "status": self.status,
            "rewritten": self.rewritten,
            "evidence_ids": list(self.evidence_ids),
            "tool_results": list(self.tool_results),
            "notes": list(self.notes),
        }


@dataclass
class TurnHandle:
    trace_id: str
    turn: Turn
    task: asyncio.Task[TurnOutcome]

    async def wait(self) -> TurnOutcome:
        return await self.task

    def done(self) -> bool:
        return self.task.done()


@dataclass
class _PendingConfirmation:
    trace_id: str
    plan_hash: str
    event: asyncio.Event = field(default_factory=asyncio.Event)
    resolution: ConfirmationResolution | None = None
    connection: ClientConnection | None = None


class _AbortTurn(Exception):
    def __init__(self, result: ToolResult, reply: str, status: str) -> None:
        super().__init__(status)
        self.result = result
        self.reply = reply
        self.status = status


def _coerce_decision(decision: Any) -> bool:
    if isinstance(decision, bool):
        return decision
    if isinstance(decision, str):
        lowered = decision.strip().lower()
        if lowered in {"approve", "approved", "allow", "yes", "true", "confirm"}:
            return True
        if lowered in {"deny", "denied", "reject", "no", "false"}:
            return False
    raise ValueError(f"invalid confirmation decision: {decision!r}")


class AssistantDaemon:
    """Text-first daemon core; A1 runs entirely on fake tools/LLM."""

    def __init__(
        self,
        config: AssistantConfig,
        *,
        clock: Clock | None = None,
        bus: EventBus | None = None,
        state_machine: StateMachine | None = None,
        registry: ToolRegistry | None = None,
        policy: PolicyEngine | None = None,
        audit: AuditLog | None = None,
        memory: MemoryStore | None = None,
        llm: LLMProvider | None = None,
        paths: XdgPaths | None = None,
        ipc_path: Path | str | None = None,
        expected_uid: int | None = None,
    ) -> None:
        config.validate()
        self.config = config
        self.clock = clock or SystemClock()
        self.paths = paths or XdgPaths.resolve()
        self.bus = bus or EventBus()
        self.state_machine = state_machine or StateMachine()
        self.registry = registry or self._build_registry()
        self.policy = policy or PolicyEngine(
            config.policy,
            self.clock,
            network_mode=config.network.mode,
        )
        self.audit = audit or AuditLog(self.paths.audit_log_path, clock=self.clock)
        self.memory = memory or MemoryStore(
            self.paths.memory_db_path, clock=self.clock
        )
        self.llm: LLMProvider = llm or FakeLLM(clock=self.clock)
        # Imported lazily to avoid a circular import at package import time.
        from .honesty import ReplyComposer

        self.composer = ReplyComposer()
        self.confirmations = ConfirmationManager(
            self.clock, ttl_s=config.policy.confirmation_ttl_s
        )
        self.session = Session(
            clock=self.clock,
            capabilities=set(config.policy.allowed_capabilities),
        )
        self._detector = SecretDetector()
        self._event_seq = 0
        self._pending: dict[str, _PendingConfirmation] = {}
        self._active_handle: TurnHandle | None = None
        self._turn_lock = asyncio.Lock()
        self._started = False
        self._subscription: Any = None
        self._pump_task: asyncio.Task[None] | None = None
        self._ipc_path = Path(ipc_path) if ipc_path is not None else None
        self._expected_uid = expected_uid
        self._ipc: IpcServer | None = None

    def _build_registry(self) -> ToolRegistry:
        registry = ToolRegistry()
        for tool in [*default_fake_tools(), *default_readonly_tools()]:
            registry.register(tool)
        return registry

    @property
    def ipc(self) -> IpcServer | None:
        return self._ipc

    @property
    def state(self) -> ConversationState:
        return self.state_machine.state

    async def start(self) -> None:
        if self._started:
            return
        self._started = True
        self.memory.initialize()
        self._subscription = self.bus.subscribe(maxsize=2048)
        self._pump_task = asyncio.create_task(self._pump_events())
        if self._ipc_path is not None:
            self._ipc = IpcServer(
                self._ipc_path,
                expected_uid=self._expected_uid,
                clock=self.clock,
            )
            await self._ipc.start(self._handle_client_message)

    async def stop(self) -> None:
        self.cancel_all("daemon stopping")
        if self._active_handle is not None:
            task = self._active_handle.task
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            self._active_handle = None
        if self._ipc is not None:
            await self._ipc.stop()
            self._ipc = None
        if self._pump_task is not None:
            self._pump_task.cancel()
            await asyncio.gather(self._pump_task, return_exceptions=True)
            self._pump_task = None
        if self._subscription is not None:
            self._subscription.unsubscribe()
            self._subscription = None
        self.memory.close()
        self._started = False

    async def _pump_events(self) -> None:
        assert self._subscription is not None
        try:
            async for event in self._subscription:
                if self._ipc is not None:
                    await self._ipc.broadcast(event)
        except asyncio.CancelledError:
            return

    # ------------------------------------------------------------------ emits
    def _emit(self, event: Event) -> Event:
        self._event_seq += 1
        stamped = replace(
            event,
            seq=self._event_seq,
            ts=event.ts if event.ts else self.clock.now(),
        )
        self.bus.publish(stamped)
        return stamped

    def _transition(self, trigger: Trigger, trace_id: str) -> ConversationState:
        previous = self.state_machine.state
        nxt = self.state_machine.handle(trigger)
        self._emit(
            StateChanged(
                trace_id=trace_id,
                from_state=previous.value,
                to_state=nxt.value,
                trigger=trigger.value,
            )
        )
        return nxt

    def _safe_idle(self, trace_id: str) -> None:
        try:
            if self.state_machine.state in (ConversationState.IDLE, ConversationState.CANCELLED):
                if self.state_machine.state is ConversationState.CANCELLED:
                    self._transition(Trigger.CLEANUP_COMPLETE, trace_id)
                return
            if self.state_machine.state is ConversationState.ERROR:
                self._transition(Trigger.ERROR_HANDLED, trace_id)
                return
            if self.state_machine.can_handle(Trigger.CANCEL):
                self._transition(Trigger.CANCEL, trace_id)
            if self.state_machine.state is ConversationState.CANCELLED:
                self._transition(Trigger.CLEANUP_COMPLETE, trace_id)
            elif self.state_machine.state is ConversationState.ERROR:
                self._transition(Trigger.ERROR_HANDLED, trace_id)
        except IllegalTransition:  # pragma: no cover - defensive
            pass

    # -------------------------------------------------------------- lifecycle
    def submit_text(
        self, text: str, client: ClientConnection | None = None
    ) -> TurnHandle:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        if self._active_handle is not None and not self._active_handle.done():
            self.cancel_all("superseded by new request")
        trace_id = uuid.uuid4().hex
        budget = TurnBudget(
            max_steps=self.config.policy.max_plan_steps,
            max_tool_calls=self.config.policy.max_tool_calls_per_turn,
            wall_seconds=60.0,
            max_requests_per_minute=self.config.policy.max_requests_per_minute,
        )
        turn = Turn(
            trace_id=trace_id,
            budget=budget,
            started_at=self.clock.now(),
        )
        self.session.active_turn = turn
        task = asyncio.create_task(self._run_turn(turn, text, client))
        handle = TurnHandle(trace_id=trace_id, turn=turn, task=task)
        self._active_handle = handle
        return handle

    def confirm(
        self,
        plan_hash: str,
        decision: Any,
        channel: str = "typed",
    ) -> ConfirmationResolution:
        approved = _coerce_decision(decision)
        resolution = self.confirmations.resolve(
            plan_hash, approved=approved, channel=channel
        )
        pending = self._pending.get(plan_hash)
        if pending is None:
            return resolution
        if resolution.status == "invalid_channel":
            return resolution
        pending.resolution = resolution
        self._pending.pop(plan_hash, None)
        self._emit(
            ConfirmationResolved(
                trace_id=pending.trace_id,
                plan_hash=plan_hash,
                approved=resolution.approved,
                status=resolution.status,
            )
        )
        pending.event.set()
        return resolution

    def expire_confirmations(self) -> list[str]:
        expired = self.confirmations.expire()
        for plan_hash in expired:
            pending = self._pending.pop(plan_hash, None)
            if pending is not None:
                pending.resolution = ConfirmationResolution(
                    approved=False,
                    status="expired",
                    plan_hash=plan_hash,
                )
                self._emit(
                    ConfirmationResolved(
                        trace_id=pending.trace_id,
                        plan_hash=plan_hash,
                        approved=False,
                        status="expired",
                    )
                )
                pending.event.set()
        # Resolve any waiter whose manager entry disappeared unexpectedly.
        for plan_hash, pending in list(self._pending.items()):
            if pending.event.is_set():
                self._pending.pop(plan_hash, None)
                continue
            if self.confirmations.get(plan_hash) is None:
                self._pending.pop(plan_hash, None)
                pending.resolution = ConfirmationResolution(
                    approved=False,
                    status="expired",
                    plan_hash=plan_hash,
                )
                self._emit(
                    ConfirmationResolved(
                        trace_id=pending.trace_id,
                        plan_hash=plan_hash,
                        approved=False,
                        status="expired",
                    )
                )
                pending.event.set()
        return expired

    def cancel_all(self, reason: str = "cancelled") -> None:
        trace_id = (
            self._active_handle.trace_id if self._active_handle is not None else ""
        )
        self._emit(CancelRequested(trace_id=trace_id, reason=reason))
        if self.session.active_turn is not None:
            self.session.active_turn.cancel(reason)
        # Consume any pending approval in the manager so a late confirm cannot
        # approve a cancelled turn.
        self.confirmations.revoke_all()
        for plan_hash, pending in list(self._pending.items()):
            if pending.event.is_set():
                continue
            self._pending.pop(plan_hash, None)
            resolution = ConfirmationResolution(
                approved=False,
                status="cancelled",
                plan_hash=plan_hash,
            )
            pending.resolution = resolution
            self._emit(
                ConfirmationResolved(
                    trace_id=pending.trace_id,
                    plan_hash=plan_hash,
                    approved=False,
                    status="cancelled",
                )
            )
            pending.event.set()
        if self.state_machine.can_handle(Trigger.CANCEL):
            self._transition(Trigger.CANCEL, trace_id)

    def panic(self) -> None:
        self.confirmations.revoke_all()
        self.cancel_all("panic")
        self.session.revoke()
        trace_id = (
            self._active_handle.trace_id if self._active_handle is not None else ""
        )
        self._emit(
            ErrorOccurred(
                trace_id=trace_id,
                message="panic activated: all work cancelled and approvals revoked",
                fatal=False,
            )
        )
        self.audit.append(
            AuditEvent(
                trace_id=trace_id or "system",
                modality="system",
                tool="panic",
                policy_decision="panic",
                result_status="cancelled",
                timestamp=self.clock.now(),
                reason="panic activated",
            )
        )

    # --------------------------------------------------------------- IPC glue
    async def _handle_client_message(
        self, conn: ClientConnection, message: ClientMessage
    ) -> None:
        if message.type == "get_state":
            snapshot = StateChanged(
                trace_id="",
                seq=self._event_seq,
                ts=self.clock.now(),
                from_state="",
                to_state=self.state_machine.state.value,
                trigger="snapshot",
            )
            await conn.send(
                ServerMessage(type="event", payload=event_payload(snapshot))
            )
            return
        if message.type == "submit_text":
            handle = self.submit_text(str(message.payload["text"]), client=conn)
            outcome = await handle.wait()
            await conn.send(
                ServerMessage(
                    type="turn_result",
                    payload=outcome.to_payload(),
                    id=message.id,
                )
            )
            return
        if message.type == "confirm":
            resolution = self.confirm(
                str(message.payload["plan_hash"]),
                message.payload["approved"],
                str(message.payload["channel"]),
            )
            if resolution.status == "invalid_channel":
                await conn.send_error(
                    "invalid_channel",
                    "confirmation channel is not allowed for this tier",
                    request_id=message.id,
                )
            elif resolution.status in {"not_found", "replayed"}:
                await conn.send_error(
                    f"confirmation_{resolution.status}",
                    "no matching pending confirmation",
                    request_id=message.id,
                )
            return
        if message.type == "cancel":
            self.cancel_all(str(message.payload.get("reason", "cancelled")))
            return
        if message.type == "panic":
            self.panic()
            return
        if message.type == "subscribe":
            return  # handled by IpcServer
        await conn.send_error(
            "unknown_type", f"unhandled message type {message.type!r}"
        )

    # ------------------------------------------------------------- turn logic
    async def _run_turn(
        self,
        turn: Turn,
        text: str,
        client: ClientConnection | None,
    ) -> TurnOutcome:
        trace_id = turn.trace_id
        results: list[ToolResult] = []
        try:
            async with self._turn_lock:
                self.session.active_turn = turn
                self._enter_thinking(trace_id)
                messages: list[Message] = [
                    Message(
                        role="user",
                        content=text,
                        provenance=Provenance.USER_TYPED,
                    )
                ]
                tools = [
                    ToolSpecRef(
                        name=spec.name,
                        description=spec.description,
                        input_schema=dict(spec.input_schema),
                        network=spec.network,
                        risk_tier=int(spec.risk_tier),
                    )
                    for spec in self.registry.list_specs()
                ]
                rate_state = RateState()
                final_text = ""
                status = "ok"
                while True:
                    if turn.token.cancelled:
                        raise CancelledError(turn.token.reason or "cancelled")
                    if turn.steps >= turn.budget.max_steps:
                        self._transition(Trigger.BUDGET_EXHAUSTED, trace_id)
                        final_text = (
                            "I stopped because the step budget was exhausted."
                        )
                        status = "budget_exhausted"
                        break
                    if self.clock.now() - turn.started_at > turn.budget.wall_seconds:
                        self._transition(Trigger.BUDGET_EXHAUSTED, trace_id)
                        final_text = (
                            "I stopped because the time budget was exhausted."
                        )
                        status = "budget_exhausted"
                        break
                    turn.steps += 1
                    proposals: list[ToolCallProposal] = []
                    streamed_text = ""
                    async for chunk in self.llm.stream(
                        messages,
                        tools,
                        cancel=turn.token,
                        trace_id=trace_id,
                    ):
                        if turn.token.cancelled:
                            raise CancelledError(turn.token.reason or "cancelled")
                        if chunk.kind == "text":
                            streamed_text += chunk.text
                            self._emit(
                                LlmToken(
                                    trace_id=trace_id,
                                    text=chunk.text,
                                    ts=self.clock.now(),
                                )
                            )
                        elif chunk.kind == "tool_call":
                            if chunk.tool_call is not None:
                                proposals.append(chunk.tool_call)
                        elif chunk.kind == "error":
                            raise RuntimeError(chunk.error or "LLM error")
                        elif chunk.kind == "done":
                            break
                    if not proposals:
                        final_text = streamed_text
                        break
                    messages.append(
                        Message(
                            role="assistant",
                            content=streamed_text
                            or (
                                "proposing tool(s): "
                                + ", ".join(p.name for p in proposals)
                            ),
                            provenance=Provenance.USER_TYPED,
                        )
                    )
                    for proposal in proposals:
                        if turn.token.cancelled:
                            raise CancelledError(turn.token.reason or "cancelled")
                        result = await self._propose_and_execute(
                            turn, proposal, rate_state, client
                        )
                        results.append(result)
                        messages.append(
                            Message(
                                role="tool",
                                content=json.dumps(
                                    self._result_payload(result),
                                    ensure_ascii=False,
                                    default=str,
                                ),
                                provenance=Provenance.UNTRUSTED_TOOL_OUTPUT,
                                tool_name=result.tool,
                                tool_call_id=proposal.call_id,
                            )
                        )
                        if turn.token.cancelled:
                            raise CancelledError(turn.token.reason or "cancelled")
                composed = self.composer.compose(final_text, results)
                if self.state_machine.state is ConversationState.THINKING:
                    self._transition(Trigger.FINAL_ANSWER, trace_id)
                if self.state_machine.state is ConversationState.SPEAKING:
                    self._transition(
                        Trigger.PLAYBACK_FINISHED_SESSION_CLOSED, trace_id
                    )
                return TurnOutcome(
                    trace_id=trace_id,
                    reply=composed.text,
                    status=status,
                    rewritten=composed.rewritten,
                    evidence_ids=composed.evidence_ids,
                    tool_results=[self._result_payload(r) for r in results],
                    notes=composed.notes,
                    state=self.state_machine.state.value,
                )
        except _AbortTurn as aborted:
            results.append(aborted.result)
            composed = self.composer.compose(aborted.reply, results)
            return TurnOutcome(
                trace_id=trace_id,
                reply=composed.text,
                status=aborted.status,
                rewritten=composed.rewritten,
                evidence_ids=composed.evidence_ids,
                tool_results=[self._result_payload(r) for r in results],
                notes=composed.notes,
                state=self.state_machine.state.value,
            )
        except (CancelledError, asyncio.CancelledError) as exc:
            reason = getattr(exc, "reason", "") or "cancelled"
            self._safe_idle(trace_id)
            return TurnOutcome(
                trace_id=trace_id,
                reply="Cancelled.",
                status="cancelled",
                state=self.state_machine.state.value,
                notes=[reason],
            )
        except Exception as exc:  # noqa: BLE001 - turn errors become honest reply
            self._emit(
                ErrorOccurred(
                    trace_id=trace_id,
                    message=str(exc),
                    fatal=False,
                )
            )
            if self.state_machine.can_handle(Trigger.FATAL_FAILURE):
                self._safe_idle(trace_id)
            else:
                self._safe_idle(trace_id)
            return TurnOutcome(
                trace_id=trace_id,
                reply=f"I couldn't complete that because of an internal error: {exc}",
                status="error",
                state=self.state_machine.state.value,
                notes=[str(exc)],
            )
        finally:
            self.session.end_turn(turn)
            if self._active_handle is not None and self._active_handle.turn is turn:
                self._active_handle = None

    def _enter_thinking(self, trace_id: str) -> None:
        state = self.state_machine.state
        if state is ConversationState.IDLE:
            self._transition(Trigger.PTT_START, trace_id)
            self._transition(Trigger.ENDPOINT, trace_id)
            self._transition(Trigger.TRANSCRIPT_READY, trace_id)
        elif state is ConversationState.THINKING:
            return
        elif state is ConversationState.LISTENING:
            self._transition(Trigger.PTT_START, trace_id)
            self._transition(Trigger.ENDPOINT, trace_id)
            self._transition(Trigger.TRANSCRIPT_READY, trace_id)
        elif state is ConversationState.CAPTURING:
            self._transition(Trigger.ENDPOINT, trace_id)
            self._transition(Trigger.TRANSCRIPT_READY, trace_id)
        elif state is ConversationState.TRANSCRIBING:
            self._transition(Trigger.TRANSCRIPT_READY, trace_id)
        else:
            raise RuntimeError(f"cannot start text turn from state {state.value}")

    @staticmethod
    def _result_payload(result: ToolResult) -> dict[str, Any]:
        output: Any = result.output
        try:
            json.dumps(output)
        except (TypeError, ValueError):
            output = str(output)
        return {
            "result_id": result.result_id,
            "tool": result.tool,
            "status": result.status.value,
            "error": result.error,
            "output": output,
            "duration_ms": result.duration_ms,
            "evidence": [asdict(item) for item in result.evidence],
        }

    def _audit(
        self,
        *,
        trace_id: str,
        tool: str,
        args: dict[str, Any],
        decision: Decision | None,
        policy_decision: str,
        confirmation_channel: str = "",
        result_status: str = "",
        duration_ms: float = 0.0,
        reason: str = "",
    ) -> None:
        self.audit.append(
            AuditEvent(
                trace_id=trace_id,
                modality="text",
                tool=tool,
                redacted_args=self._detector.redact_value(dict(args)),
                policy_decision=policy_decision,
                effective_tier=int(decision.effective_tier) if decision else 0,
                confirmation_channel=confirmation_channel,
                result_status=result_status,
                duration_ms=duration_ms,
                timestamp=self.clock.now(),
                reason=reason,
            )
        )

    async def _propose_and_execute(
        self,
        turn: Turn,
        proposal: ToolCallProposal,
        rate_state: RateState,
        client: ClientConnection | None,
    ) -> ToolResult:
        trace_id = turn.trace_id
        args_raw = dict(proposal.args) if isinstance(proposal.args, dict) else {}
        preview_text = json.dumps(
            self._detector.redact_value(args_raw), sort_keys=True, default=str
        )
        self._emit(
            ToolProposed(
                trace_id=trace_id,
                tool=proposal.name,
                args=preview_text[:1000],
            )
        )
        if proposal.parse_error:
            return self._invalid_result(
                turn,
                proposal.name,
                args_raw,
                f"malformed tool arguments: {proposal.parse_error}",
            )
        try:
            call = self.registry.validate_call(proposal.name, proposal.args)
        except (ToolValidationError, ValueError) as exc:
            return self._invalid_result(turn, proposal.name, args_raw, str(exc))
        tool = self.registry.get(call.tool)
        spec = call.spec
        scope_paths: tuple[str, ...] = ()
        if spec.scope_kind == "paths":
            scope_fn = getattr(tool, "scope_paths", None)
            if callable(scope_fn):
                try:
                    scope_paths = tuple(str(p) for p in scope_fn(call.args))
                except Exception as exc:  # noqa: BLE001 - invalid args
                    return self._invalid_result(
                        turn, proposal.name, args_raw, f"invalid path scope: {exc}"
                    )
            elif "path" in call.args:
                scope_paths = (str(call.args["path"]),)
        domain = None
        if spec.scope_kind == "domains":
            raw_domain = call.args.get("domain")
            domain = str(raw_domain) if raw_domain is not None else None
        provenance = {Provenance.USER_TYPED}
        if proposal.provenance is not None:
            provenance.add(proposal.provenance)
        enabled = frozenset(
            self.session.capabilities & set(self.config.policy.allowed_capabilities)
        )
        request = PolicyRequest(
            tool=spec,
            args=call.args,
            scope_paths=scope_paths,
            domain=domain,
            provenance=frozenset(provenance),
            enabled_capabilities=enabled,
            mode="text",
            trace_id=trace_id,
        )
        decision = self.policy.decide(request, rate_state=rate_state)
        self._emit(
            PolicyDecided(
                trace_id=trace_id,
                tool=spec.name,
                action=decision.action.value,
                effective_tier=int(decision.effective_tier),
                reason=decision.reason,
            )
        )
        if decision.action is PolicyAction.DENY:
            if self.state_machine.state is ConversationState.THINKING:
                self._transition(Trigger.POLICY_DENY, trace_id)
            result = ToolResult(
                tool=spec.name,
                status=ResultStatus.DENIED,
                error=decision.reason,
                started_at=self.clock.now(),
            )
            self._audit(
                trace_id=trace_id,
                tool=spec.name,
                args=call.args,
                decision=decision,
                policy_decision="deny",
                result_status=result.status.value,
                reason=decision.reason,
            )
            self._emit(
                ToolResulted(
                    trace_id=trace_id,
                    result_id=result.result_id,
                    tool=result.tool,
                    status=result.status.value,
                )
            )
            return result
        confirmation_channel = ""
        if decision.action is PolicyAction.CONFIRM:
            self._transition(Trigger.POLICY_CONFIRM, trace_id)
            try:
                pending_record = self.confirmations.create(decision)
            except ConfirmationError as exc:
                result = ToolResult(
                    tool=spec.name,
                    status=ResultStatus.DENIED,
                    error=str(exc),
                    started_at=self.clock.now(),
                )
                self._transition(Trigger.DENIED_OR_EXPIRED, trace_id)
                self._safe_idle(trace_id)
                raise _AbortTurn(
                    result, f"I did not run {spec.name}: {exc}.", "denied"
                ) from exc
            self._emit(
                ConfirmationRequested(
                    trace_id=trace_id,
                    plan_hash=pending_record.plan_hash,
                    tier=int(pending_record.effective_tier),
                    preview=pending_record.preview,
                    expires_at=pending_record.expires_at,
                )
            )
            pending = _PendingConfirmation(
                trace_id=trace_id,
                plan_hash=pending_record.plan_hash,
                connection=client,
            )
            self._pending[pending_record.plan_hash] = pending
            if self._ipc is not None:
                await self._ipc.request_confirmation(
                    plan_hash=pending_record.plan_hash,
                    tier=int(pending_record.effective_tier),
                    preview=pending_record.preview,
                    expires_at=pending_record.expires_at,
                    tool=spec.name,
                    connection=client,
                )
            await pending.event.wait()
            resolution = pending.resolution
            if turn.token.cancelled:
                result = ToolResult(
                    tool=spec.name,
                    status=ResultStatus.CANCELLED,
                    error="cancelled while awaiting confirmation",
                    started_at=self.clock.now(),
                )
                self._audit(
                    trace_id=trace_id,
                    tool=spec.name,
                    args=call.args,
                    decision=decision,
                    policy_decision="confirm",
                    confirmation_channel=resolution.channel if resolution else "",
                    result_status=result.status.value,
                    reason="cancelled while awaiting confirmation",
                )
                self._emit(
                    ToolResulted(
                        trace_id=trace_id,
                        result_id=result.result_id,
                        tool=result.tool,
                        status=result.status.value,
                    )
                )
                raise CancelledError("cancelled while awaiting confirmation")
            if resolution is None or not resolution.approved:
                if self.state_machine.state is ConversationState.AWAITING_CONFIRMATION:
                    self._transition(Trigger.DENIED_OR_EXPIRED, trace_id)
                    self._safe_idle(trace_id)
                status_text = resolution.status if resolution else "expired"
                result = ToolResult(
                    tool=spec.name,
                    status=ResultStatus.DENIED,
                    error=f"confirmation {status_text}",
                    started_at=self.clock.now(),
                )
                self._audit(
                    trace_id=trace_id,
                    tool=spec.name,
                    args=call.args,
                    decision=decision,
                    policy_decision="confirm",
                    confirmation_channel=resolution.channel if resolution else "",
                    result_status=result.status.value,
                    reason=result.error,
                )
                self._emit(
                    ToolResulted(
                        trace_id=trace_id,
                        result_id=result.result_id,
                        tool=result.tool,
                        status=result.status.value,
                    )
                )
                reply_status = (
                    status_text if status_text in {"denied", "expired"} else "denied"
                )
                raise _AbortTurn(
                    result,
                    f"I did not run {spec.name} because confirmation was {status_text}.",
                    reply_status,
                )
            confirmation_channel = resolution.channel
            self._transition(Trigger.CONFIRMED, trace_id)
        else:
            self._transition(Trigger.POLICY_ALLOW, trace_id)

        result = await self._execute_tool(
            turn,
            call,
            tool,
            decision=decision,
            confirmation_channel=confirmation_channel,
            rate_state=rate_state,
        )
        if turn.token.cancelled:
            raise CancelledError(turn.token.reason or "cancelled")
        return result

    def _invalid_result(
        self,
        turn: Turn,
        tool_name: str,
        args: dict[str, Any],
        error: str,
    ) -> ToolResult:
        result = ToolResult(
            tool=tool_name,
            status=ResultStatus.INVALID_ARGS,
            error=error,
            started_at=self.clock.now(),
        )
        self._audit(
            trace_id=turn.trace_id,
            tool=tool_name,
            args=args,
            decision=None,
            policy_decision="invalid_args",
            result_status=result.status.value,
            reason=error,
        )
        self._emit(
            ToolResulted(
                trace_id=turn.trace_id,
                result_id=result.result_id,
                tool=result.tool,
                status=result.status.value,
            )
        )
        return result

    async def _execute_tool(
        self,
        turn: Turn,
        call: ValidatedCall,
        tool: Tool,
        *,
        decision: Decision,
        confirmation_channel: str,
        rate_state: RateState,
    ) -> ToolResult:
        trace_id = turn.trace_id
        ctx = ToolContext(
            trace_id=trace_id,
            session=self.session,
            token=turn.token,
            clock=self.clock,
            workspace_roots=tuple(self.config.policy.workspace_roots),
        )
        started_at = self.clock.now()
        started_mono = self.clock.monotonic()
        result: ToolResult
        try:
            raw_result = await asyncio.wait_for(
                tool.run(call.args, ctx), timeout=call.spec.timeout_s
            )
            if not isinstance(raw_result, ToolResult):
                result = ToolResult(
                    tool=call.spec.name,
                    status=ResultStatus.FAILED,
                    error="tool returned a non-ToolResult value",
                    started_at=started_at,
                    duration_ms=max(
                        0.0, (self.clock.monotonic() - started_mono) * 1000.0
                    ),
                )
            else:
                result = raw_result
                if result.tool == "":
                    result.tool = call.spec.name
                if result.started_at == 0.0:
                    result.started_at = started_at
                if result.duration_ms == 0.0:
                    result.duration_ms = max(
                        0.0, (self.clock.monotonic() - started_mono) * 1000.0
                    )
        except TimeoutError:
            result = ToolResult(
                tool=call.spec.name,
                status=ResultStatus.TIMEOUT,
                error=f"tool timed out after {call.spec.timeout_s:g}s",
                started_at=started_at,
                duration_ms=call.spec.timeout_s * 1000.0,
            )
        except (CancelledError, asyncio.CancelledError):
            result = ToolResult(
                tool=call.spec.name,
                status=ResultStatus.CANCELLED,
                error="cancelled",
                started_at=started_at,
                duration_ms=max(
                    0.0, (self.clock.monotonic() - started_mono) * 1000.0
                ),
            )
        except Exception as exc:  # noqa: BLE001 - tool failure is data
            result = ToolResult(
                tool=call.spec.name,
                status=ResultStatus.FAILED,
                error=str(exc)[:500],
                started_at=started_at,
                duration_ms=max(
                    0.0, (self.clock.monotonic() - started_mono) * 1000.0
                ),
            )
        if turn.token.cancelled and result.status is ResultStatus.OK:
            result = ToolResult(
                tool=call.spec.name,
                status=ResultStatus.CANCELLED,
                error=turn.token.reason or "cancelled",
                started_at=started_at,
                duration_ms=result.duration_ms,
            )
        rate_state.record(self.clock.now())
        turn.tool_calls += 1
        self._audit(
            trace_id=trace_id,
            tool=call.spec.name,
            args=call.args,
            decision=decision,
            policy_decision=decision.action.value,
            confirmation_channel=confirmation_channel,
            result_status=result.status.value,
            duration_ms=result.duration_ms,
            reason=decision.reason,
        )
        self._emit(
            ToolResulted(
                trace_id=trace_id,
                result_id=result.result_id,
                tool=result.tool,
                status=result.status.value,
            )
        )
        if self.state_machine.state is ConversationState.EXECUTING:
            trigger = (
                Trigger.TOOL_TIMEOUT
                if result.status is ResultStatus.TIMEOUT
                else Trigger.TOOL_RESULT
            )
            self._transition(trigger, trace_id)
        return result
