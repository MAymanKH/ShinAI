import asyncio

import pytest

from shin_ai.services.native_work import NativeWorkLimiter


def test_cancellation_removes_work_that_has_not_entered_native_code() -> None:
    async def scenario() -> None:
        limiter = NativeWorkLimiter(1, task_name="test-native-work")
        first_release = asyncio.Event()
        second_ran = False

        async def first(commit):
            commit()
            await first_release.wait()

        async def second(commit):
            nonlocal second_ran
            second_ran = True
            commit()

        first_task = asyncio.create_task(limiter.run(first))
        await asyncio.sleep(0)
        second_task = asyncio.create_task(limiter.run(second))
        await asyncio.sleep(0)
        second_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await second_task

        first_release.set()
        await first_task
        await limiter.close()
        assert not second_ran
        assert limiter.pending_count == 0

    asyncio.run(scenario())


def test_priority_waiters_preempt_background_work_and_cancellation_preserves_slots() -> None:
    async def scenario() -> None:
        limiter = NativeWorkLimiter(1, task_name="test-priority-native-work")
        gate = asyncio.Event()
        order: list[str] = []

        async def first(commit):
            commit()
            order.append("first")
            await gate.wait()

        async def labelled(name: str):
            async def work(commit):
                commit()
                order.append(name)

            return work

        t1 = asyncio.create_task(limiter.run(first, priority=0))
        await asyncio.sleep(0)
        bg1 = asyncio.create_task(limiter.run(await labelled("bg-1"), priority=10))
        bg2 = asyncio.create_task(limiter.run(await labelled("bg-2"), priority=10))
        inter = asyncio.create_task(limiter.run(await labelled("interactive"), priority=0))
        cancelled_inter = asyncio.create_task(limiter.run(await labelled("cancelled"), priority=0))
        await asyncio.sleep(0)

        cancelled_inter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled_inter

        gate.set()
        await asyncio.gather(t1, bg1, bg2, inter)
        await limiter.close()

        assert order == ["first", "interactive", "bg-1", "bg-2"]
        assert limiter.pending_count == 0
        assert limiter.active_count == 0

    asyncio.run(scenario())
