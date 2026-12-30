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


@pytest.mark.asyncio
async def test_background_batch_yields_to_interactive_query_between_batches() -> None:
    import numpy as np

    seen: list[str | list[str]] = []
    first_started = asyncio.Event()
    release_first = asyncio.Event()

    async def offload(function, *args):
        seen.append(args[0])
        if not first_started.is_set():
            first_started.set()
            await asyncio.wait_for(release_first.wait(), timeout=2)
        return np.asarray(function(*args))

    service = EmbeddingService(
        "fake",
        max_concurrency=1,
        batch_size=2,
        model_factory=lambda _name: _FakeModel(),
        offload=offload,
    )
    try:
        bg = asyncio.create_task(service.encode_background(["p0", "p1", "p2", "p3", "p4"]))
        await asyncio.wait_for(first_started.wait(), timeout=2)
        interactive = asyncio.create_task(service.encode("query: urgent"))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        release_first.set()
        interactive_result, bg_result = await asyncio.wait_for(asyncio.gather(interactive, bg), timeout=2)
        assert seen == [["p0", "p1"], "query: urgent", ["p2", "p3"], ["p4"]]
        assert interactive_result.tolist() == "query: urgent"
        assert bg_result.tolist() == ["p0", "p1", "p2", "p3", "p4"]
        assert (await service.encode_background("passage: single")).tolist() == "passage: single"
        assert (await service.encode_background(["s0", "s1"])).tolist() == ["s0", "s1"]
        assert seen[4:] == ["passage: single", ["s0", "s1"]]
    finally:
        release_first.set()
        await service.close()


def test_build_model_load_kwargs_handles_text_only_and_truncate_dim() -> None:
    from shin_ai.services.embeddings import build_model_load_kwargs

    assert build_model_load_kwargs("google/embeddinggemma-2") == {
        "config_kwargs": {"vision_config": None, "audio_config": None},
        "model_kwargs": {"dtype": "float32"},
    }
    assert build_model_load_kwargs("google/embeddinggemma-2", text_only=True, truncate_dim=512) == {
        "truncate_dim": 512,
        "config_kwargs": {"vision_config": None, "audio_config": None},
        "model_kwargs": {"dtype": "float32"},
    }
    assert build_model_load_kwargs("google/embeddinggemma-2", dtype="auto", text_only=False) == {}
    assert build_model_load_kwargs(
        "Qwen/Qwen3-Embedding-0.6B", dtype="bfloat16", text_only=True, truncate_dim=256
    ) == {
        "truncate_dim": 256,
        "model_kwargs": {"dtype": "bfloat16"},
    }
    assert build_model_load_kwargs("intfloat/multilingual-e5-large", dtype="auto") == {}


@pytest.mark.asyncio
async def test_encode_query_and_document_adapt_to_model_prompts_and_strip_legacy_prefixes() -> None:
    from shin_ai.services.embeddings import interaction_embedding_scope

    class _PromptModel:
        def __init__(self, prompts: dict[str, str]) -> None:
            self.prompts = prompts
            self.calls: list[tuple[str, object, str | None]] = []

        def encode(self, texts, **kwargs):
            self.calls.append(("encode", texts, kwargs.get("prompt_name")))
            return texts

        def encode_query(self, texts, **kwargs):
            self.calls.append(("encode_query", texts, kwargs.get("prompt_name")))
            return texts

        def encode_document(self, texts, **kwargs):
            self.calls.append(("encode_document", texts, kwargs.get("prompt_name")))
            return texts

    # EmbeddingGemma 2 style: SearchQuery / Document prompts; strips legacy E5 prefixes.
    gemma = _PromptModel({"SearchQuery": "q: ", "Document": "d: "})
    svc_gemma = EmbeddingService("google/embeddinggemma-2", model_factory=lambda _n: gemma)
    with interaction_embedding_scope():
        await svc_gemma.encode_query("  who built you  ")
        await svc_gemma.encode_query("query: who   built you")
    await svc_gemma.encode_document(["passage: User (Ali) said: hi", "User (Omar) said: yo"])
    assert gemma.calls == [
        ("encode_query", "who built you", "SearchQuery"),
        ("encode_document", ["User (Ali) said: hi", "User (Omar) said: yo"], "Document"),
    ]
    await svc_gemma.close()

    # Qwen3-Embedding style: query prompt only, plain documents.
    qwen = _PromptModel({"query": "Instruct: ..."})
    svc_qwen = EmbeddingService("Qwen/Qwen3-Embedding-0.6B", model_factory=lambda _n: qwen)
    await svc_qwen.encode_query("test query")
    await svc_qwen.encode_document("passage: legacy row")
    assert qwen.calls == [
        ("encode_query", "test query", "query"),
        ("encode_document", "legacy row", None),
    ]
    await svc_qwen.close()

    # E5 style: no registered prompts -> auto-adds query: / passage: without double-prefixing.
    e5 = _PromptModel({})
    svc_e5 = EmbeddingService("intfloat/multilingual-e5-large", model_factory=lambda _n: e5)
    await svc_e5.encode_query("find this")
    await svc_e5.encode_document(["passage: already prefixed", "plain row"])
    assert e5.calls == [
        ("encode", "query: find this", None),
        ("encode", ["passage: already prefixed", "passage: plain row"], None),
    ]
    await svc_e5.close()

    # Explicit overrides take priority over auto-detection.
    custom = _PromptModel({"SearchQuery": "q: "})
    svc_custom = EmbeddingService(
        "google/embeddinggemma-2",
        query_prefix="Q> ",
        document_prompt_name="CustomDoc",
        model_factory=lambda _n: custom,
    )
    await svc_custom.encode_query("hello")
    await svc_custom.encode_document("world")
    assert custom.calls == [
        ("encode", "Q> hello", None),
        ("encode", "world", "CustomDoc"),
    ]
    await svc_custom.close()


def test_embedding_settings_defaults_and_validation(tmp_path) -> None:
    from shin_ai.settings import parse_settings

    base_provider = {
        "ai": {
            "primary": "test_openai",
            "providers": [
                {
                    "name": "test_openai",
                    "type": "openai",
                    "base_url": "https://example.invalid/v1",
                    "api_key": "k",
                    "model": "m",
                }
            ],
        }
    }
    settings = parse_settings(base_provider, project_root=tmp_path)
    assert settings.embedding.model == "google/embeddinggemma-2"
    assert settings.embedding.dtype == "float32"
    assert settings.embedding.text_only is True
    assert settings.embedding.truncate_dim is None
    assert settings.retrieval.lookup_max_distance == 0.34

    e5_settings = parse_settings(
        {**base_provider, "embedding": {"model": "intfloat/multilingual-e5-large"}},
        project_root=tmp_path,
    )
    assert e5_settings.retrieval.lookup_max_distance == 0.16

    qwen_settings = parse_settings(
        {**base_provider, "embedding": {"model": "Qwen/Qwen3-Embedding-0.6B"}},
        project_root=tmp_path,
    )
    assert qwen_settings.retrieval.lookup_max_distance == 0.55

    with pytest.raises(ValueError, match="query_prefix"):
        parse_settings(
            {
                **base_provider,
                "embedding": {"query_prefix": "q: ", "query_prompt_name": "SearchQuery"},
            },
            project_root=tmp_path,
        )
