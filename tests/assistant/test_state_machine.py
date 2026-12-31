"""Acceptance 2: exhaustive conversation state machine tests."""

from __future__ import annotations

from collections import deque

import pytest

from rei.assistant.core.state_machine import (
    TRANSITIONS,
    ConversationState,
    IllegalTransition,
    StateMachine,
    Trigger,
)


def test_every_state_trigger_pair_is_exhaustive() -> None:
    for state in ConversationState:
        for trigger in Trigger:
            machine = StateMachine(initial=state)
            key = (state, trigger)
            if key in TRANSITIONS:
                assert machine.can_handle(trigger)
                nxt = machine.handle(trigger)
                assert nxt is TRANSITIONS[key]
                assert machine.state is nxt
            else:
                assert not machine.can_handle(trigger)
                with pytest.raises(IllegalTransition):
                    machine.handle(trigger)
                assert machine.state is state


def test_illegal_transition_leaves_state_and_callbacks_untouched() -> None:
    calls: list[tuple[ConversationState, ConversationState, Trigger]] = []
    machine = StateMachine(
        initial=ConversationState.IDLE,
        on_transition=lambda a, b, t: calls.append((a, b, t)),
    )
    with pytest.raises(IllegalTransition):
        machine.handle(Trigger.TRANSCRIPT_READY)
    assert machine.state is ConversationState.IDLE
    assert calls == []


def test_callbacks_observe_previous_next_trigger() -> None:
    calls: list[tuple[ConversationState, ConversationState, Trigger]] = []
    machine = StateMachine(
        initial=ConversationState.IDLE,
        on_transition=lambda a, b, t: calls.append((a, b, t)),
    )
    machine.add_callback(lambda a, b, t: calls.append((a, b, t)))
    machine.handle(Trigger.PTT_START)
    assert calls == [
        (ConversationState.IDLE, ConversationState.CAPTURING, Trigger.PTT_START),
        (ConversationState.IDLE, ConversationState.CAPTURING, Trigger.PTT_START),
    ]


def test_cancel_from_every_state_reaches_idle() -> None:
    for state in ConversationState:
        machine = StateMachine(initial=state)
        if machine.can_handle(Trigger.CANCEL):
            assert machine.handle(Trigger.CANCEL) is ConversationState.CANCELLED
        else:
            assert state in {
                ConversationState.IDLE,
                ConversationState.CANCELLED,
                ConversationState.ERROR,
            }
        if machine.state is ConversationState.CANCELLED:
            assert machine.handle(Trigger.CLEANUP_COMPLETE) is ConversationState.IDLE
        elif machine.state is ConversationState.ERROR:
            assert machine.handle(Trigger.ERROR_HANDLED) is ConversationState.IDLE
        assert machine.state is ConversationState.IDLE


def test_fatal_failure_reaches_error_then_idle() -> None:
    for state in ConversationState:
        machine = StateMachine(initial=state)
        if state in {ConversationState.IDLE, ConversationState.ERROR}:
            assert not machine.can_handle(Trigger.FATAL_FAILURE)
            continue
        assert machine.handle(Trigger.FATAL_FAILURE) is ConversationState.ERROR
        assert machine.handle(Trigger.ERROR_HANDLED) is ConversationState.IDLE


def test_every_state_can_reach_idle() -> None:
    for state in ConversationState:
        seen = {state}
        queue: deque[ConversationState] = deque([state])
        reached = state is ConversationState.IDLE
        while queue and not reached:
            current = queue.popleft()
            for trigger in Trigger:
                nxt = TRANSITIONS.get((current, trigger))
                if nxt is None or nxt in seen:
                    continue
                if nxt is ConversationState.IDLE:
                    reached = True
                    break
                seen.add(nxt)
                queue.append(nxt)
        assert reached, f"{state} cannot reach IDLE"


def test_state_machine_rejects_unknown_trigger_values() -> None:
    machine = StateMachine()
    with pytest.raises(ValueError):
        machine.handle("not-a-trigger")  # type: ignore[arg-type]
