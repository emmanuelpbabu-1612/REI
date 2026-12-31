"""Explicit conversation state machine (target architecture section 4)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from enum import StrEnum


class ConversationState(StrEnum):
    IDLE = "idle"
    LISTENING = "listening"
    WAKE_DETECTED = "wake_detected"
    CAPTURING = "capturing"
    TRANSCRIBING = "transcribing"
    THINKING = "thinking"
    EXECUTING = "executing"
    AWAITING_CONFIRMATION = "awaiting_confirmation"
    SPEAKING = "speaking"
    INTERRUPTED = "interrupted"
    CANCELLED = "cancelled"
    ERROR = "error"


class Trigger(StrEnum):
    WAKE_WORD = "wake_word"
    PTT_START = "ptt_start"
    MIC_LOST = "mic_lost"
    VAD_SPEECH_START = "vad_speech_start"
    FOLLOWUP_TIMEOUT = "followup_timeout"
    SESSION_OPENED = "session_opened"
    NO_SPEECH_TIMEOUT = "no_speech_timeout"
    ENDPOINT = "endpoint"
    TRANSCRIPT_READY = "transcript_ready"
    TRANSCRIPT_REJECTED = "transcript_rejected"
    STT_FAILURE = "stt_failure"
    FINAL_ANSWER = "final_answer"
    POLICY_ALLOW = "policy_allow"
    POLICY_CONFIRM = "policy_confirm"
    POLICY_DENY = "policy_deny"
    BUDGET_EXHAUSTED = "budget_exhausted"
    TOOL_RESULT = "tool_result"
    TOOL_TIMEOUT = "tool_timeout"
    INFRA_FAILURE = "infra_failure"
    CONFIRMED = "confirmed"
    DENIED_OR_EXPIRED = "denied_or_expired"
    BARGE = "barge"
    CANCEL = "cancel"
    PLAYBACK_FINISHED_SESSION_OPEN = "playback_finished_session_open"
    PLAYBACK_FINISHED_SESSION_CLOSED = "playback_finished_session_closed"
    NOTHING_HEARD = "nothing_heard"
    CLEANUP_COMPLETE = "cleanup_complete"
    ERROR_HANDLED = "error_handled"
    FATAL_FAILURE = "fatal_failure"


class StateError(Exception):
    """Base class for state machine errors."""


class IllegalTransition(StateError):
    """Raised when a trigger is not legal from the current state."""


S = ConversationState
T = Trigger

TRANSITIONS: Mapping[tuple[ConversationState, Trigger], ConversationState] = {
    (S.IDLE, T.WAKE_WORD): S.WAKE_DETECTED,
    (S.IDLE, T.PTT_START): S.CAPTURING,
    (S.IDLE, T.MIC_LOST): S.ERROR,
    (S.LISTENING, T.VAD_SPEECH_START): S.CAPTURING,
    (S.LISTENING, T.PTT_START): S.CAPTURING,
    (S.LISTENING, T.FOLLOWUP_TIMEOUT): S.IDLE,
    (S.LISTENING, T.CANCEL): S.CANCELLED,
    (S.LISTENING, T.MIC_LOST): S.ERROR,
    (S.WAKE_DETECTED, T.SESSION_OPENED): S.CAPTURING,
    (S.WAKE_DETECTED, T.NO_SPEECH_TIMEOUT): S.IDLE,
    (S.WAKE_DETECTED, T.CANCEL): S.CANCELLED,
    (S.CAPTURING, T.ENDPOINT): S.TRANSCRIBING,
    (S.CAPTURING, T.CANCEL): S.CANCELLED,
    (S.CAPTURING, T.MIC_LOST): S.ERROR,
    (S.TRANSCRIBING, T.TRANSCRIPT_READY): S.THINKING,
    (S.TRANSCRIBING, T.TRANSCRIPT_REJECTED): S.SPEAKING,
    (S.TRANSCRIBING, T.STT_FAILURE): S.ERROR,
    (S.TRANSCRIBING, T.CANCEL): S.CANCELLED,
    (S.TRANSCRIBING, T.BARGE): S.CANCELLED,
    (S.THINKING, T.FINAL_ANSWER): S.SPEAKING,
    (S.THINKING, T.POLICY_ALLOW): S.EXECUTING,
    (S.THINKING, T.POLICY_CONFIRM): S.AWAITING_CONFIRMATION,
    (S.THINKING, T.POLICY_DENY): S.THINKING,
    (S.THINKING, T.BUDGET_EXHAUSTED): S.SPEAKING,
    (S.THINKING, T.BARGE): S.INTERRUPTED,
    (S.THINKING, T.CANCEL): S.CANCELLED,
    (S.EXECUTING, T.TOOL_RESULT): S.THINKING,
    (S.EXECUTING, T.TOOL_TIMEOUT): S.THINKING,
    (S.EXECUTING, T.BARGE): S.INTERRUPTED,
    (S.EXECUTING, T.CANCEL): S.CANCELLED,
    (S.EXECUTING, T.INFRA_FAILURE): S.ERROR,
    (S.AWAITING_CONFIRMATION, T.CONFIRMED): S.EXECUTING,
    (S.AWAITING_CONFIRMATION, T.DENIED_OR_EXPIRED): S.CANCELLED,
    (S.AWAITING_CONFIRMATION, T.BARGE): S.CANCELLED,
    (S.AWAITING_CONFIRMATION, T.CANCEL): S.CANCELLED,
    (S.SPEAKING, T.PLAYBACK_FINISHED_SESSION_OPEN): S.LISTENING,
    (S.SPEAKING, T.PLAYBACK_FINISHED_SESSION_CLOSED): S.IDLE,
    (S.SPEAKING, T.BARGE): S.INTERRUPTED,
    (S.SPEAKING, T.CANCEL): S.CANCELLED,
    (S.INTERRUPTED, T.PTT_START): S.CAPTURING,
    (S.INTERRUPTED, T.VAD_SPEECH_START): S.CAPTURING,
    (S.INTERRUPTED, T.NOTHING_HEARD): S.IDLE,
    (S.INTERRUPTED, T.CANCEL): S.CANCELLED,
    (S.CANCELLED, T.CLEANUP_COMPLETE): S.IDLE,
    (S.ERROR, T.ERROR_HANDLED): S.IDLE,
}


def _install_safety_rows() -> None:
    target: dict[tuple[ConversationState, Trigger], ConversationState] = dict(
        TRANSITIONS
    )
    for state in ConversationState:
        if state not in {S.IDLE, S.CANCELLED, S.ERROR}:
            target[(state, T.CANCEL)] = S.CANCELLED
        if state not in {S.IDLE, S.ERROR}:
            target[(state, T.FATAL_FAILURE)] = S.ERROR
    globals()["TRANSITIONS"] = target


_install_safety_rows()


class StateMachine:
    """Applies only table transitions; illegal triggers leave state unchanged."""

    def __init__(
        self,
        initial: ConversationState = ConversationState.IDLE,
        on_transition: Callable[
            [ConversationState, ConversationState, Trigger], None
        ]
        | None = None,
    ) -> None:
        self._state = ConversationState(initial)
        self._callbacks: list[
            Callable[[ConversationState, ConversationState, Trigger], None]
        ] = []
        if on_transition is not None:
            self._callbacks.append(on_transition)

    @property
    def state(self) -> ConversationState:
        return self._state

    def add_callback(
        self,
        callback: Callable[
            [ConversationState, ConversationState, Trigger], None
        ],
    ) -> None:
        self._callbacks.append(callback)

    def can_handle(self, trigger: Trigger) -> bool:
        return (self._state, Trigger(trigger)) in TRANSITIONS

    def handle(self, trigger: Trigger) -> ConversationState:
        trigger = Trigger(trigger)
        key = (self._state, trigger)
        if key not in TRANSITIONS:
            raise IllegalTransition(
                f"illegal transition {self._state.value} --{trigger.value}--> ?"
            )
        previous = self._state
        nxt = TRANSITIONS[key]
        self._state = nxt
        for callback in tuple(self._callbacks):
            callback(previous, nxt, trigger)
        return nxt
