import asyncio

import pytest

from shin_ai.services.embeddings import EmbeddingService


class _FakeModel:
    def __init__(self) -> None:
        self.active = 0
        self.peak = 0
        self.calls = 0

    def encode(self, texts, **_kwargs):
        self.calls += 1
        return texts


def test_embedding_service_loads_once_and_bounds_inference() -> None:
    async def scenario() -> None:
        model = _FakeModel()
        factory_calls = 0

        def factory(_name: str):
            nonlocal factory_calls
            factory_calls += 1
            return model

        async def offload(function, *args):
            model.active += 1
            model.peak = max(model.peak, model.active)
            await asyncio.sleep(0.01)
            result = function(*args)
            model.active -= 1
            return result

        service = EmbeddingService(
            "fake",
            max_concurrency=2,
            batch_size=4,
            model_factory=factory,
            offload=offload,
        )
        results = await asyncio.gather(*(service.encode(f"text-{i}") for i in range(8)))

        assert results == [f"text-{i}" for i in range(8)]
        assert factory_calls == 1
        assert model.calls == 8
        assert model.peak == 2
        assert service.loaded

        await service.close()
        assert not service.loaded

    asyncio.run(scenario())


def test_cancelled_inference_keeps_its_slot_until_native_work_finishes() -> None:
    async def scenario() -> None:
        started = asyncio.Event()
        release = asyncio.Event()
        calls = 0

        async def offload(function, *args):
            nonlocal calls
            calls += 1
            if calls == 1:
                started.set()
                await release.wait()
            return function(*args)

        service = EmbeddingService(
            "fake",
            max_concurrency=1,
            model_factory=lambda _name: _FakeModel(),
            offload=offload,
        )
        first = asyncio.create_task(service.encode("first"))
        await started.wait()
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first

        second = asyncio.create_task(service.encode("second"))
        await asyncio.sleep(0)
        assert calls == 1
        assert service._limiter.active_count == 1

        release.set()
        assert await second == "second"
        await service.close()

    asyncio.run(scenario())


def test_interaction_scope_shares_normalized_queries_concurrently_and_excludes_passages_and_replies(
    caplog,
) -> None:
    from shin_ai.services.embeddings import interaction_embedding_scope

    async def scenario() -> None:
        model = _FakeModel()
        started = asyncio.Event()
        release = asyncio.Event()

        async def offload(function, *args):
            if args == ("query: who built you",):
                started.set()
                await release.wait()
            return function(*args)

        configured_threads: list[int | None] = []
        service = EmbeddingService(
            "fake",
            max_concurrency=2,
            cpu_threads=3,
            model_factory=lambda _name: model,
            offload=offload,
            configure_threads=configured_threads.append,
        )

        with caplog.at_level("INFO", logger="shin_ai"):
            with interaction_embedding_scope():
                t1 = asyncio.create_task(service.encode("query:  who   built you "))
                t2 = asyncio.create_task(service.encode("query: who built you"))
                await started.wait()
                release.set()
                r1, r2 = await asyncio.gather(t1, t2)
                assert r1 == "query: who built you"
                assert r2 == "query: who built you"
                # Cached hit after completion does not re-encode.
                r3 = await service.encode("query: who\tbuilt\nyou")
                assert r3 == "query: who built you"
                assert model.calls == 1

                # Different reply chain query does NOT collide.
                r_reply = await service.encode("query: who built you Earlier reply: hi")
                assert r_reply == "query: who built you Earlier reply: hi"
                assert model.calls == 2

                # Passages are NEVER cached/shared.
                await service.encode_background("passage: secret text")
                await service.encode_background("passage: secret text")
                assert model.calls == 4

        assert configured_threads == [3]
        completed = [
            rec for rec in caplog.records if getattr(rec, "event_name", None) == "embedding.completed"
        ]
        assert len(completed) == 4
        assert all("wait_ms" in rec.event_fields and "infer_ms" in rec.event_fields for rec in completed)
        assert all("secret text" not in rec.getMessage() for rec in completed)
        assert all("who built you" not in rec.getMessage() for rec in completed)
        await service.close()

    asyncio.run(scenario())


def test_shared_query_cancellation_safety_and_interactive_priority() -> None:
    from shin_ai.services.embeddings import interaction_embedding_scope

    async def scenario() -> None:
        model = _FakeModel()
        first_started = asyncio.Event()
        first_release = asyncio.Event()
        order: list[str] = []

        async def offload(function, *args):
            text = args[0]
            order.append(text)
            if text == "query: shared":
                first_started.set()
                await first_release.wait()
            return function(*args)

        service = EmbeddingService(
            "fake",
            max_concurrency=1,
            model_factory=lambda _name: model,
            offload=offload,
            configure_threads=lambda _n: None,
        )

        # Cancelling one waiter leaves the shared query running for the surviving waiter,
        # while interactive queries preempt queued background saves.
        with interaction_embedding_scope():
            w1 = asyncio.create_task(service.encode("query: shared"))
            w2 = asyncio.create_task(service.encode("query:  shared "))
            await first_started.wait()

            bg = asyncio.create_task(service.encode_background("passage: bg-save"))
            await asyncio.sleep(0)
            interactive = asyncio.create_task(service.encode("query: urgent"))
            await asyncio.sleep(0)

            w1.cancel()
            with pytest.raises(asyncio.CancelledError):
                await w1

            first_release.set()
            assert await w2 == "query: shared"
            assert await interactive == "query: urgent"
            assert await bg == "passage: bg-save"

        assert order == ["query: shared", "query: urgent", "passage: bg-save"]
        await service.close()

    asyncio.run(scenario())


def test_background_batch_yields_to_interactive_query_between_inference_batches() -> None:
    import numpy as np

    async def scenario() -> None:
        factory_calls = 0
        seen: list[str | list[str]] = []
        first_batch_started = asyncio.Event()
        first_batch_release = asyncio.Event()

        class _VectorModel:
            def __init__(self) -> None:
                self.calls = 0

            def encode(self, texts, **kwargs):
                self.calls += 1
                assert kwargs["batch_size"] == 2
                if isinstance(texts, str):
                    return np.array([1.0, 0.0], dtype=np.float32)
                rows = []
                for text in texts:
                    idx = int(text.rsplit("p", 1)[1])
                    vec = np.array([float(idx + 1), 1.0], dtype=np.float32)
                    rows.append(vec / np.linalg.norm(vec))
                return np.asarray(rows, dtype=np.float32)

        model = _VectorModel()

        def factory(_name: str):
            nonlocal factory_calls
            factory_calls += 1
            return model

        async def offload(function, *args):
            payload = args[0]
            seen.append(payload)
            if payload == ["passage: p0", "passage: p1"]:
                first_batch_started.set()
                await first_batch_release.wait()
            return function(*args)

        service = EmbeddingService(
            "fake",
            max_concurrency=1,
            batch_size=2,
            model_factory=factory,
            offload=offload,
            configure_threads=lambda _n: None,
        )
        assert not service.loaded

        interactive_queued = asyncio.Event()
        original_acquire = service._limiter._acquire

        async def track_acquire(priority: int) -> None:
            if priority == 0:
                interactive_queued.set()
            await original_acquire(priority)

        service._limiter._acquire = track_acquire

        passages = [f"passage: p{i}" for i in range(5)]
        bg = asyncio.create_task(service.encode_background(passages))
        await first_batch_started.wait()

        interactive = asyncio.create_task(service.encode("query: urgent"))
        await interactive_queued.wait()
        assert service._limiter.pending_count == 2

        first_batch_release.set()
        interactive_vec = await interactive
        bg_vectors = await bg

        expected_rows = []
        for i in range(5):
            vec = np.array([float(i + 1), 1.0], dtype=np.float32)
            expected_rows.append(vec / np.linalg.norm(vec))
        expected = np.asarray(expected_rows, dtype=np.float32)

        assert seen == [
            ["passage: p0", "passage: p1"],
            "query: urgent",
            ["passage: p2", "passage: p3"],
            ["passage: p4"],
        ]
        assert np.array_equal(interactive_vec, np.array([1.0, 0.0], dtype=np.float32))
        assert isinstance(bg_vectors, np.ndarray)
        assert bg_vectors.dtype == np.float32
        assert bg_vectors.shape == (5, 2)
        assert np.array_equal(bg_vectors, expected)
        assert factory_calls == 1
        assert model.calls == 4
        assert service.loaded

        await service.close()

    asyncio.run(scenario())


def test_background_batch_handles_short_inputs_sequences_and_mid_batch_cancellation() -> None:
    async def scenario() -> None:
        model = _FakeModel()
        calls: list[str | list[str] | tuple[str, ...]] = []
        first_chunk_started = asyncio.Event()
        first_chunk_release = asyncio.Event()
        gate_first_chunk = False

        async def offload(function, *args):
            payload = args[0]
            calls.append(payload)
            if gate_first_chunk and payload == ["cancel-0", "cancel-1"]:
                first_chunk_started.set()
                await first_chunk_release.wait()
            return function(*args)

        service = EmbeddingService(
            "fake",
            max_concurrency=1,
            batch_size=2,
            model_factory=lambda _name: model,
            offload=offload,
            configure_threads=lambda _n: None,
        )

        # Single long string must not be sliced into characters.
        long_text = "passage: " + "x" * 20
        assert await service.encode_background(long_text) == long_text
        assert calls == [long_text]

        # Sequence within batch_size runs in a single slot.
        assert await service.encode_background(["a", "b"]) == ["a", "b"]
        assert calls[-1] == ["a", "b"]

        # List and tuple sequences preserve container type and order across chunks.
        assert await service.encode_background(["l0", "l1", "l2"]) == ["l0", "l1", "l2"]
        assert await service.encode_background(("t0", "t1", "t2")) == ("t0", "t1", "t2")

        # Cancelling mid-batch finishes only the committed chunk and skips remaining chunks.
        calls.clear()
        gate_first_chunk = True
        cancelled_bg = asyncio.create_task(
            service.encode_background(["cancel-0", "cancel-1", "cancel-2", "cancel-3"])
        )
        await first_chunk_started.wait()
        cancelled_bg.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled_bg

        assert service._limiter.active_count == 1
        first_chunk_release.set()
        assert await service.encode("query: after-cancel") == "query: after-cancel"
        assert calls == [["cancel-0", "cancel-1"], "query: after-cancel"]

        await service.close()

    asyncio.run(scenario())
