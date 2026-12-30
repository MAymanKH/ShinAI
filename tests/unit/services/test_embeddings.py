import asyncio

import pytest

from shin_ai.services import embeddings
from shin_ai.services.embeddings import EmbeddingService, build_model_load_kwargs, interaction_embedding_scope
from shin_ai.settings import EmbeddingSettings


class _FakeModel:
    def __init__(self) -> None:
        self.active = 0
        self.peak = 0
        self.calls = 0

    def encode(self, texts, **_kwargs):
        self.calls += 1
        return texts


def test_legacy_raw_encode_methods_are_removed() -> None:
    assert not hasattr(EmbeddingService, "encode")
    assert not hasattr(EmbeddingService, "encode_background")
    assert not hasattr(embeddings, "normalize_query_cache_key")


def test_embedding_service_loads_once_and_bounds_inference() -> None:
    async def scenario() -> None:
        model = _FakeModel()
        factory_calls = 0
        received_settings: list[EmbeddingSettings] = []

        def factory(cfg: EmbeddingSettings):
            nonlocal factory_calls
            factory_calls += 1
            received_settings.append(cfg)
            return model

        async def offload(function, *args):
            model.active += 1
            model.peak = max(model.peak, model.active)
            await asyncio.sleep(0.01)
            result = function(*args)
            model.active -= 1
            return result

        cfg = EmbeddingSettings(model="fake", max_concurrency=2, batch_size=4)
        service = EmbeddingService(cfg, model_factory=factory, offload=offload)
        results = await asyncio.gather(*(service.encode_query(f"text-{i}") for i in range(8)))

        assert results == [f"text-{i}" for i in range(8)]
        assert factory_calls == 1
        assert received_settings == [cfg]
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
            EmbeddingSettings(model="fake", max_concurrency=1),
            model_factory=lambda _cfg: _FakeModel(),
            offload=offload,
        )
        first = asyncio.create_task(service.encode_query("first"))
        await started.wait()
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first

        second = asyncio.create_task(service.encode_query("second"))
        await asyncio.sleep(0)
        assert calls == 1
        assert service._limiter.active_count == 1

        release.set()
        assert await second == "second"
        await service.close()

    asyncio.run(scenario())


def test_interaction_scope_shares_normalized_queries_concurrently_and_excludes_documents_and_replies(
    caplog,
) -> None:
    async def scenario() -> None:
        model = _FakeModel()
        started = asyncio.Event()
        release = asyncio.Event()

        async def offload(function, *args):
            if args == ("who built you", "query"):
                started.set()
                await release.wait()
            return function(*args)

        configured_threads: list[int | None] = []
        service = EmbeddingService(
            EmbeddingSettings(model="fake", max_concurrency=2, cpu_threads=3),
            model_factory=lambda _cfg: model,
            offload=offload,
            configure_threads=configured_threads.append,
        )

        with caplog.at_level("INFO", logger="shin_ai"):
            with interaction_embedding_scope():
                t1 = asyncio.create_task(service.encode_query("query:  who   built you "))
                t2 = asyncio.create_task(service.encode_query("who built you"))
                await started.wait()
                release.set()
                r1, r2 = await asyncio.gather(t1, t2)
                assert r1 == "who built you"
                assert r2 == "who built you"
                # Cached hit after completion does not re-encode.
                r3 = await service.encode_query("query: who\tbuilt\nyou")
                assert r3 == "who built you"
                assert model.calls == 1

                # Different reply chain query does NOT collide.
                r_reply = await service.encode_query("who built you Earlier reply: hi")
                assert r_reply == "who built you Earlier reply: hi"
                assert model.calls == 2

                # Documents are NEVER cached/shared.
                await service.encode_document("passage: secret text")
                await service.encode_document("passage: secret text")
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
    async def scenario() -> None:
        model = _FakeModel()
        first_started = asyncio.Event()
        first_release = asyncio.Event()
        order: list[tuple[object, str]] = []

        async def offload(function, *args):
            text, role = args
            order.append((text, role))
            if text == "shared":
                first_started.set()
                await first_release.wait()
            return function(*args)

        service = EmbeddingService(
            EmbeddingSettings(model="fake", max_concurrency=1),
            model_factory=lambda _cfg: model,
            offload=offload,
            configure_threads=lambda _n: None,
        )

        # Cancelling one waiter leaves the shared query running for the surviving waiter,
        # while interactive queries preempt queued background document saves.
        with interaction_embedding_scope():
            w1 = asyncio.create_task(service.encode_query("query: shared"))
            w2 = asyncio.create_task(service.encode_query("  shared "))
            await first_started.wait()

            bg = asyncio.create_task(service.encode_document("passage: bg-save"))
            await asyncio.sleep(0)
            interactive = asyncio.create_task(service.encode_query("urgent"))
            await asyncio.sleep(0)

            w1.cancel()
            with pytest.raises(asyncio.CancelledError):
                await w1

            first_release.set()
            assert await w2 == "shared"
            assert await interactive == "urgent"
            assert await bg == "bg-save"

        assert order == [("shared", "query"), ("urgent", "query"), ("passage: bg-save", "document")]
        await service.close()

    asyncio.run(scenario())


@pytest.mark.asyncio
async def test_document_batch_yields_to_interactive_query_between_batches() -> None:
    import numpy as np

    seen: list[tuple[object, str]] = []
    first_started = asyncio.Event()
    release_first = asyncio.Event()

    async def offload(function, *args):
        seen.append((args[0], args[1]))
        if not first_started.is_set():
            first_started.set()
            await asyncio.wait_for(release_first.wait(), timeout=2)
        return np.asarray(function(*args))

    service = EmbeddingService(
        EmbeddingSettings(model="fake", max_concurrency=1, batch_size=2),
        model_factory=lambda _cfg: _FakeModel(),
        offload=offload,
    )
    try:
        bg = asyncio.create_task(service.encode_document(["p0", "p1", "p2", "p3", "p4"]))
        await asyncio.wait_for(first_started.wait(), timeout=2)
        interactive = asyncio.create_task(service.encode_query("urgent"))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        release_first.set()
        interactive_result, bg_result = await asyncio.wait_for(asyncio.gather(interactive, bg), timeout=2)
        assert seen == [
            (["p0", "p1"], "document"),
            ("urgent", "query"),
            (["p2", "p3"], "document"),
            (["p4"], "document"),
        ]
        assert interactive_result.tolist() == "urgent"
        assert bg_result.tolist() == ["p0", "p1", "p2", "p3", "p4"]
        assert (await service.encode_document("passage: single")).tolist() == "single"
        assert (await service.encode_document(["s0", "s1"])).tolist() == ["s0", "s1"]
        assert seen[4:] == [("passage: single", "document"), (["s0", "s1"], "document")]
    finally:
        release_first.set()
        await service.close()


def test_build_model_load_kwargs_handles_text_only_and_truncate_dim() -> None:
    assert build_model_load_kwargs(EmbeddingSettings(model="google/embeddinggemma-2")) == {
        "config_kwargs": {"vision_config": None, "audio_config": None},
        "model_kwargs": {"dtype": "float32"},
    }
    assert build_model_load_kwargs(
        EmbeddingSettings(model="google/embeddinggemma-2", text_only=True, truncate_dim=512)
    ) == {
        "truncate_dim": 512,
        "config_kwargs": {"vision_config": None, "audio_config": None},
        "model_kwargs": {"dtype": "float32"},
    }
    assert (
        build_model_load_kwargs(
            EmbeddingSettings(model="google/embeddinggemma-2", dtype="auto", text_only=False)
        )
        == {}
    )
    assert build_model_load_kwargs(
        EmbeddingSettings(
            model="Qwen/Qwen3-Embedding-0.6B", dtype="bfloat16", text_only=True, truncate_dim=256
        )
    ) == {
        "truncate_dim": 256,
        "model_kwargs": {"dtype": "bfloat16"},
    }
    assert (
        build_model_load_kwargs(EmbeddingSettings(model="intfloat/multilingual-e5-large", dtype="auto")) == {}
    )


@pytest.mark.asyncio
async def test_encode_query_and_document_adapt_to_model_prompts_and_st_override_contract() -> None:
    from sentence_transformers import SentenceTransformer

    class _PromptModel:
        def __init__(self, prompts: dict[str, str], default_prompt_name: str | None = None) -> None:
            self.prompts = prompts
            self.default_prompt_name = default_prompt_name
            self.calls: list[tuple[str, object, str | None, str | None, str | None]] = []

        def _record(self, method: str, texts, kwargs: dict):
            prompt_name = kwargs.get("prompt_name")
            prompt = kwargs.get("prompt")
            # Mirror SentenceTransformer.encode_query / encode_document + _resolve_prompt exactly.
            if (
                method == "encode_query"
                and prompt_name is None
                and prompt is None
                and "query" in self.prompts
            ):
                prompt_name = "query"
            elif method == "encode_document" and prompt_name is None and prompt is None:
                for candidate in ("document", "passage", "corpus"):
                    if candidate in self.prompts:
                        prompt_name = candidate
                        break
            resolved = SentenceTransformer._resolve_prompt(self, prompt, prompt_name)
            self.calls.append((method, texts, prompt_name, prompt, resolved))
            return texts

        def encode(self, texts, **kwargs):
            return self._record("encode", texts, kwargs)

        def encode_query(self, texts, **kwargs):
            return self._record("encode_query", texts, kwargs)

        def encode_document(self, texts, **kwargs):
            return self._record("encode_document", texts, kwargs)

    # EmbeddingGemma 2 style: SearchQuery / Document prompts; strips legacy E5 prefixes.
    gemma = _PromptModel({"SearchQuery": "q: ", "Document": "d: "})
    svc_gemma = EmbeddingService(
        EmbeddingSettings(model="google/embeddinggemma-2"), model_factory=lambda _cfg: gemma
    )
    with interaction_embedding_scope():
        await svc_gemma.encode_query("  who built you  ")
        await svc_gemma.encode_query("query: who   built you")
    await svc_gemma.encode_document(["passage: User (Ali) said: hi", "User (Omar) said: yo"])
    assert gemma.calls == [
        ("encode_query", "who built you", "SearchQuery", None, "q: "),
        ("encode_document", ["User (Ali) said: hi", "User (Omar) said: yo"], "Document", None, "d: "),
    ]
    await svc_gemma.close()

    # Qwen3-Embedding style: query prompt only, plain documents.
    qwen = _PromptModel({"query": "Instruct: ..."})
    svc_qwen = EmbeddingService(
        EmbeddingSettings(model="Qwen/Qwen3-Embedding-0.6B"), model_factory=lambda _cfg: qwen
    )
    await svc_qwen.encode_query("test query")
    await svc_qwen.encode_document("passage: legacy row")
    assert qwen.calls == [
        ("encode_query", "test query", "query", None, "Instruct: ..."),
        ("encode_document", "legacy row", None, None, None),
    ]
    await svc_qwen.close()

    # E5 style: no registered prompts -> passes prompt="query: "/"passage: " cleanly without double-prefixing.
    e5 = _PromptModel({})
    svc_e5 = EmbeddingService(
        EmbeddingSettings(model="intfloat/multilingual-e5-large"), model_factory=lambda _cfg: e5
    )
    await svc_e5.encode_query("find this")
    await svc_e5.encode_document(["passage: already prefixed", "plain row"])
    assert e5.calls == [
        ("encode_query", "find this", None, "query: ", "query: "),
        ("encode_document", ["already prefixed", "plain row"], None, "passage: ", "passage: "),
    ]
    await svc_e5.close()

    # Explicit overrides override default_prompt_name without applying the default prompt twice.
    custom = _PromptModel(
        {"SearchQuery": "default-q: ", "Document": "default-d: ", "CustomDoc": "custom-d: "},
        default_prompt_name="SearchQuery",
    )
    svc_custom = EmbeddingService(
        EmbeddingSettings(
            model="google/embeddinggemma-2",
            query_prefix="Q> ",
            document_prompt_name="CustomDoc",
        ),
        model_factory=lambda _cfg: custom,
    )
    await svc_custom.encode_query("hello")
    await svc_custom.encode_document("world")
    assert custom.calls == [
        ("encode_query", "hello", None, "Q> ", "Q> "),
        ("encode_document", "world", "CustomDoc", None, "custom-d: "),
    ]
    await svc_custom.close()

    # Empty string prefix suppresses default_prompt_name and registered prompts.
    suppressed = _PromptModel(
        {"query": "default-q: ", "document": "default-d: "},
        default_prompt_name="query",
    )
    svc_suppressed = EmbeddingService(
        EmbeddingSettings(
            model="google/embeddinggemma-2",
            query_prefix="",
            document_prefix="",
        ),
        model_factory=lambda _cfg: suppressed,
    )
    await svc_suppressed.encode_query("plain query")
    await svc_suppressed.encode_document("plain doc")
    assert suppressed.calls == [
        ("encode_query", "plain query", None, "", ""),
        ("encode_document", "plain doc", None, "", ""),
    ]
    await svc_suppressed.close()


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
    assert settings.embedding.max_seq_length == 1024
    assert settings.embedding.dtype == "float32"
    assert settings.embedding.text_only is True
    assert settings.embedding.truncate_dim is None
    assert settings.retrieval.lookup_max_distance == 0.34

    custom_seq = parse_settings(
        {**base_provider, "embedding": {"max_seq_length": 512}},
        project_root=tmp_path,
    )
    assert custom_seq.embedding.max_seq_length == 512

    uncapped_seq = parse_settings(
        {**base_provider, "embedding": {"max_seq_length": None}},
        project_root=tmp_path,
    )
    assert uncapped_seq.embedding.max_seq_length is None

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

    # Empty string prefix is valid (explicitly disables prompts).
    empty_prefix = parse_settings(
        {**base_provider, "embedding": {"query_prefix": "", "document_prefix": ""}},
        project_root=tmp_path,
    )
    assert empty_prefix.embedding.query_prefix == ""
    assert empty_prefix.embedding.document_prefix == ""

    invalid_cases = [
        ({"embedding": "not-a-dict"}, "mapping"),
        ({"embedding": {"model": None}}, "embedding.model"),
        ({"embedding": {"model": 123}}, "embedding.model"),
        ({"embedding": {"model": True}}, "embedding.model"),
        ({"embedding": {"model": "   "}}, "embedding.model"),
        ({"embedding_model": None}, "embedding.model"),
        ({"embedding_model": 42}, "embedding.model"),
        ({"embedding": {"dtype": None}}, "embedding.dtype"),
        ({"embedding": {"dtype": 32}}, "embedding.dtype"),
        ({"embedding": {"dtype": "float16"}}, "embedding.dtype"),
        ({"embedding": {"text_only": "true"}}, "embedding.text_only"),
        ({"embedding": {"truncate_dim": True}}, "embedding.truncate_dim"),
        ({"embedding": {"truncate_dim": "512"}}, "embedding.truncate_dim"),
        ({"embedding": {"truncate_dim": 0}}, "embedding.truncate_dim"),
        ({"embedding": {"truncate_dim": 1024}}, "exceeds native dimension 768"),
        ({"embedding": {"max_concurrency": True}}, "embedding.max_concurrency"),
        ({"embedding": {"batch_size": False}}, "embedding.batch_size"),
        ({"embedding": {"max_seq_length": 0}}, "embedding.max_seq_length"),
        ({"embedding": {"max_seq_length": -5}}, "embedding.max_seq_length"),
        ({"embedding": {"max_seq_length": True}}, "embedding.max_seq_length"),
        ({"embedding": {"max_seq_length": "1024"}}, "embedding.max_seq_length"),
        ({"embedding": {"query_prefix": 123}}, "embedding.query_prefix"),
        ({"embedding": {"document_prefix": False}}, "embedding.document_prefix"),
        ({"embedding": {"query_prompt_name": 123}}, "embedding.query_prompt_name"),
        ({"embedding": {"query_prompt_name": True}}, "embedding.query_prompt_name"),
        ({"embedding": {"query_prompt_name": "   "}}, "embedding.query_prompt_name"),
        ({"embedding": {"document_prompt_name": ["Document"]}}, "embedding.document_prompt_name"),
        ({"embedding": {"document_prompt_name": ""}}, "embedding.document_prompt_name"),
        ({"embedding": {"query_prefix": "q: ", "query_prompt_name": "SearchQuery"}}, "query_prefix"),
        ({"embedding": {"document_prefix": "d: ", "document_prompt_name": "Document"}}, "document_prefix"),
    ]
    for override, match in invalid_cases:
        with pytest.raises(ValueError, match=match):
            parse_settings({**base_provider, **override}, project_root=tmp_path)


@pytest.mark.asyncio
async def test_max_seq_length_clamps_only_downward_or_when_unset() -> None:
    class _SeqModel(_FakeModel):
        def __init__(self, max_seq_length: int | None) -> None:
            super().__init__()
            self.max_seq_length = max_seq_length

    # Unbounded model (like EmbeddingGemma 2's 10**30) is clamped down to configured limit.
    unbounded = _SeqModel(10**30)
    svc = EmbeddingService(
        EmbeddingSettings(model="google/embeddinggemma-2", max_seq_length=1024),
        model_factory=lambda _cfg: unbounded,
    )
    await svc.encode_query("hi")
    assert unbounded.max_seq_length == 1024
    await svc.close()

    # Model with a smaller native limit (like E5's 512) is never raised above its native limit.
    e5 = _SeqModel(512)
    svc_e5 = EmbeddingService(
        EmbeddingSettings(model="intfloat/multilingual-e5-large", max_seq_length=1024),
        model_factory=lambda _cfg: e5,
    )
    await svc_e5.encode_query("hi")
    assert e5.max_seq_length == 512
    await svc_e5.close()

    # Smaller configured limit clamps down even models with a native limit.
    e5_tight = _SeqModel(512)
    svc_e5_tight = EmbeddingService(
        EmbeddingSettings(model="intfloat/multilingual-e5-large", max_seq_length=256),
        model_factory=lambda _cfg: e5_tight,
    )
    await svc_e5_tight.encode_query("hi")
    assert e5_tight.max_seq_length == 256
    await svc_e5_tight.close()

    # Model with max_seq_length=None gets capped.
    unset = _SeqModel(None)
    svc_unset = EmbeddingService(
        EmbeddingSettings(model="custom", max_seq_length=1024),
        model_factory=lambda _cfg: unset,
    )
    await svc_unset.encode_query("hi")
    assert unset.max_seq_length == 1024
    await svc_unset.close()

    # max_seq_length=None in settings leaves model's native limit untouched.
    untouched = _SeqModel(10**30)
    svc_uncapped = EmbeddingService(
        EmbeddingSettings(model="google/embeddinggemma-2", max_seq_length=None),
        model_factory=lambda _cfg: untouched,
    )
    await svc_uncapped.encode_query("hi")
    assert untouched.max_seq_length == 10**30
    await svc_uncapped.close()
