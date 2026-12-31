"""Acceptance 2: cancellation tokens, child propagation, cleanup."""

from __future__ import annotations

import asyncio

import pytest

from rei.assistant.core.cancellation import (
    CancellationSource,
    CancellationToken,
    CancelledError,
)


def test_cancel_is_idempotent_and_runs_callbacks_once() -> None:
    token = CancellationToken()
    seen: list[str] = []
    token.add_callback(lambda reason: seen.append(reason))
    token.cancel("first")
    token.cancel("second")
    assert token.cancelled
    assert token.reason == "first"
    assert seen == ["first"]
    with pytest.raises(CancelledError, match="first"):
        token.raise_if_cancelled()


def test_callback_added_after_cancel_runs_immediately() -> None:
    token = CancellationToken()
    token.cancel("already")
    seen: list[str] = []
    token.add_callback(seen.append)
    assert seen == ["already"]


def test_child_propagates_parent_cancel() -> None:
    parent = CancellationToken()
    child = parent.child()
    grandchild = child.child()
    parent.cancel("parent-reason")
    assert child.cancelled and grandchild.cancelled
    assert child.reason == "parent-reason"
    assert grandchild.reason == "parent-reason"


def test_child_cancel_does_not_cancel_parent() -> None:
    parent = CancellationToken()
    child = parent.child()
    child.cancel("child-only")
    assert child.cancelled
    assert not parent.cancelled


def test_child_created_after_parent_cancelled_is_born_cancelled() -> None:
    parent = CancellationToken()
    parent.cancel("late")
    child = parent.child()
    assert child.cancelled
    assert child.reason == "late"


def test_callback_exception_is_isolated() -> None:
    token = CancellationToken()
    seen: list[str] = []

    def broken(reason: str) -> None:
        raise RuntimeError("boom")

    token.add_callback(broken)
    token.add_callback(seen.append)
    token.cancel("ok")
    assert seen == ["ok"]


def test_source_cancel_and_reset() -> None:
    source = CancellationSource()
    first = source.token
    source.cancel("stop")
    assert first.cancelled
    second = source.reset()
    assert not second.cancelled
    assert source.token is second


def test_async_wait_and_task_group_cleanup() -> None:
    async def scenario() -> None:
        token = CancellationToken()
        cleaned: list[str] = []

        async def worker() -> None:
            try:
                await token.wait()
            finally:
                cleaned.append("cleaned")

        async with asyncio.TaskGroup() as group:
            group.create_task(worker())
            await asyncio.sleep(0)
            assert cleaned == []
            token.cancel("shutdown")
        # Exiting TaskGroup waited for worker; no orphan tasks remain.
        assert cleaned == ["cleaned"]
        assert token.cancelled

    asyncio.run(scenario())


def test_cancel_interrupts_gather_without_leaking_tasks() -> None:
    async def scenario() -> int:
        token = CancellationToken()

        async def sleeper() -> None:
            export = asyncio.create_task(asyncio.sleep(30))
            token.add_callback(lambda _r: export.cancel())
            await export

        before = len(asyncio.all_tasks())
        task = asyncio.create_task(sleeper())
        await asyncio.sleep(0)
        token.cancel("abort")
        await asyncio.gather(task, return_exceptions=True)
        await asyncio.sleep(0)
        after = [t for t in asyncio.all_tasks() if not t.done()]
        assert len(after) <= before
        return 1

    assert asyncio.run(scenario()) == 1
