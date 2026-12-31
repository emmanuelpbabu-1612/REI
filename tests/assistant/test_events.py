"""Event bus fan-out, ordering, filtering and bounded overflow counters."""

from __future__ import annotations

import asyncio

from rei.assistant.core.events import (
    Event,
    EventBus,
    StateChanged,
    ToolResulted,
    event_payload,
)


def test_publish_orders_events_and_filters_kinds() -> None:
    bus = EventBus()
    all_sub = bus.subscribe()
    state_sub = bus.subscribe("state_changed")
    bus.publish(StateChanged(seq=1, from_state="idle", to_state="thinking"))
    bus.publish(ToolResulted(seq=2, tool="fake_echo", status="ok"))
    bus.publish(StateChanged(seq=3, from_state="thinking", to_state="idle"))
    assert all_sub.get_nowait().seq == 1
    assert all_sub.get_nowait().seq == 2
    assert all_sub.get_nowait().seq == 3
    assert state_sub.get_nowait().seq == 1
    assert state_sub.get_nowait().seq == 3
    assert state_sub.empty()


def test_subscribe_multiple_kinds_and_unsubscribe() -> None:
    bus = EventBus()
    sub = bus.subscribe(kinds=["state_changed", "tool_resulted"])
    bus.publish(StateChanged(seq=1))
    bus.publish(Event())  # generic kind "event" is filtered out
    bus.publish(ToolResulted(seq=2))
    assert sub.get_nowait().kind == "state_changed"
    assert sub.get_nowait().kind == "tool_resulted"
    sub.unsubscribe()
    assert bus.subscribers == 0
    bus.publish(StateChanged(seq=3))
    assert sub.empty()


def test_bounded_queue_drops_oldest_and_counts_overflow() -> None:
    bus = EventBus()
    sub = bus.subscribe(maxsize=2)
    for index in range(5):
        bus.publish(StateChanged(seq=index))
    assert sub.overflow_count == 3
    assert sub.get_nowait().seq == 3
    assert sub.get_nowait().seq == 4


def test_async_iteration_delivers_and_unsubscribe_ends_when_empty() -> None:
    async def scenario() -> list[int]:
        bus = EventBus()
        sub = bus.subscribe("state_changed", maxsize=4)
        bus.publish(StateChanged(seq=1))
        bus.publish(StateChanged(seq=2))
        seen: list[int] = []

        async def consume() -> None:
            async for event in sub:
                seen.append(event.seq)

        task = asyncio.create_task(consume())
        await asyncio.sleep(0)
        sub.unsubscribe()
        await asyncio.wait_for(task, timeout=1.0)
        return seen

    assert asyncio.run(scenario()) == [1, 2]


def test_invalid_maxsize_and_payload_serialization() -> None:
    bus = EventBus()
    try:
        bus.subscribe(maxsize=0)
    except ValueError:
        pass
    else:
        raise AssertionError("maxsize=0 should fail")
    payload = event_payload(
        StateChanged(trace_id="t", seq=1, ts=2.0, from_state="a", to_state="b")
    )
    assert payload == {
        "kind": "state_changed",
        "trace_id": "t",
        "seq": 1,
        "ts": 2.0,
        "from_state": "a",
        "to_state": "b",
        "trigger": "",
    }
