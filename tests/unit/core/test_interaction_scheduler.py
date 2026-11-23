import asyncio

from shin_ai.core.interaction_scheduler import InteractionScheduler


def run(coro):
    return asyncio.run(coro)


class FakeClock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_scheduler_preserves_order_within_each_chat() -> None:
    async def scenario() -> None:
        completed: list[tuple[str, int]] = []

        async def handle(payload) -> None:
            await asyncio.sleep(0)
            completed.append(payload)

        scheduler = InteractionScheduler(
            handle,
            max_concurrent=4,
            max_pending=20,
            per_chat_limit=10,
            job_ttl_seconds=60,
        )
        for index in range(5):
            await scheduler.submit("chat-a", ("a", index))
            await scheduler.submit("chat-b", ("b", index))
        await asyncio.wait_for(scheduler.wait_idle(), timeout=1)
        await scheduler.close()

        assert [item[1] for item in completed if item[0] == "a"] == list(range(5))
        assert [item[1] for item in completed if item[0] == "b"] == list(range(5))

    run(scenario())


def test_scheduler_never_exceeds_global_concurrency() -> None:
    async def scenario() -> None:
        active = 0
        peak = 0
        gate = asyncio.Event()

        async def handle(_payload) -> None:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await gate.wait()
            active -= 1

        scheduler = InteractionScheduler(
            handle,
            max_concurrent=3,
            max_pending=20,
            per_chat_limit=5,
            job_ttl_seconds=60,
        )
        for index in range(10):
            await scheduler.submit(f"chat-{index}", index)
        await asyncio.sleep(0.02)
        assert scheduler.active_count == 3
        assert peak == 3
        gate.set()
        await asyncio.wait_for(scheduler.wait_idle(), timeout=1)
        await scheduler.close()

    run(scenario())


def test_scheduler_rejects_global_overflow() -> None:
    async def scenario() -> None:
        async def handle(_payload) -> None:
            await asyncio.sleep(1)

        scheduler = InteractionScheduler(
            handle,
            max_concurrent=1,
            max_pending=2,
            per_chat_limit=2,
            job_ttl_seconds=60,
        )
        assert (await scheduler.submit("a", 1, delay_seconds=10)).accepted
        assert (await scheduler.submit("b", 2, delay_seconds=10)).accepted
        rejected = await scheduler.submit("c", 3)
        assert rejected.accepted is False
        assert rejected.reason == "global_queue_full"
        await scheduler.close(grace_seconds=0.01)

    run(scenario())


def test_scheduler_drops_oldest_pending_job_for_busy_chat() -> None:
    async def scenario() -> None:
        handled: list[int] = []
        dropped: list[tuple[int, str]] = []

        async def on_drop(payloads, reason):
            dropped.extend((payload, reason) for payload in payloads)

        first_started = asyncio.Event()
        release_first = asyncio.Event()

        async def handle(payload: int) -> None:
            if payload == 0:
                first_started.set()
                await release_first.wait()
            handled.append(payload)

        scheduler = InteractionScheduler(
            handle,
            max_concurrent=1,
            max_pending=10,
            per_chat_limit=2,
            job_ttl_seconds=60,
            on_drop=on_drop,
        )
        await scheduler.submit("chat", 0)
        await first_started.wait()
        await scheduler.submit("chat", 1)
        await scheduler.submit("chat", 2)
        result = await scheduler.submit("chat", 3)
        assert result.dropped == 1
        release_first.set()
        await asyncio.wait_for(scheduler.wait_idle(), timeout=1)
        await scheduler.close()

        assert handled == [0, 2, 3]
        assert dropped == [(1, "per_chat_queue_full")]

    run(scenario())


def test_scheduler_only_applies_delay_to_start_of_chat_burst() -> None:
    async def scenario() -> None:
        scheduler = InteractionScheduler(
            lambda _payload: asyncio.sleep(0),
            max_concurrent=1,
            max_pending=10,
            per_chat_limit=10,
            job_ttl_seconds=60,
        )

        first = await scheduler.submit("chat", 1, delay_seconds=10)
        second = await scheduler.submit("chat", 2, delay_seconds=10)

        assert first.delay_applied == 10
        assert second.delay_applied == 0
        await scheduler.close(grace_seconds=0.01)

    run(scenario())


def test_scheduler_ttl_starts_after_intentional_delay() -> None:
    async def scenario() -> None:
        clock = FakeClock()
        handled: list[str] = []
        dropped: list[tuple[str, str]] = []

        async def on_drop(payloads, reason):
            dropped.extend((payload, reason) for payload in payloads)

        scheduler = InteractionScheduler(
            lambda payload: asyncio.sleep(0, result=handled.append(payload)),
            max_concurrent=1,
            max_pending=10,
            per_chat_limit=10,
            job_ttl_seconds=300,
            on_drop=on_drop,
            clock=clock,
        )

        result = await scheduler.submit("chat", "message", delay_seconds=300)
        clock.advance(300.001)
        await asyncio.wait_for(scheduler.wait_idle(), timeout=1)
        await scheduler.close()

        assert result.accepted
        assert handled == ["message"]
        assert dropped == []

    run(scenario())


def test_scheduler_drops_job_after_delay_plus_queue_ttl() -> None:
    async def scenario() -> None:
        clock = FakeClock()
        handled: list[str] = []
        dropped: list[tuple[str, str]] = []

        async def on_drop(payloads, reason):
            dropped.extend((payload, reason) for payload in payloads)

        scheduler = InteractionScheduler(
            lambda payload: asyncio.sleep(0, result=handled.append(payload)),
            max_concurrent=1,
            max_pending=10,
            per_chat_limit=10,
            job_ttl_seconds=300,
            on_drop=on_drop,
            clock=clock,
        )

        await scheduler.submit("chat", "message", delay_seconds=300)
        clock.advance(600.001)
        await asyncio.wait_for(scheduler.wait_idle(), timeout=1)
        await scheduler.close()

        assert handled == []
        assert dropped == [("message", "interaction_expired")]

    run(scenario())


def test_scheduler_keeps_a_large_burst_strictly_bounded() -> None:
    async def scenario() -> None:
        scheduler = InteractionScheduler(
            lambda _payload: asyncio.sleep(0),
            max_concurrent=4,
            max_pending=128,
            per_chat_limit=8,
            job_ttl_seconds=60,
        )

        results = [await scheduler.submit(f"chat-{index}", index, delay_seconds=60) for index in range(5_000)]

        assert sum(result.accepted for result in results) == 128
        assert scheduler.pending_count == 128
        assert scheduler.chat_count == 128

        await scheduler.close(grace_seconds=0.01)
        assert scheduler.pending_count == 0
        assert scheduler.active_count == 0
        assert scheduler.chat_count == 0

    run(scenario())
