"""The key/model rotation must not be charged to the generation timeout."""

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest

from shin_ai.coordination import InMemoryCoordinationStore
from shin_ai.providers import gemini as gemini_module
from shin_ai.providers.gemini import gemini_api
from shin_ai.providers.gemini_scheduler import GeminiScheduler
from shin_ai.settings import ProviderSettings, get_settings


class FakeMonotonic:
    """A clock that only moves when a model is actually generating."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _scheduler(keys: int = 3, models: tuple[str, ...] = ("model-a", "model-b")) -> GeminiScheduler:
    return GeminiScheduler(
        {f"key-{index}": f"secret-{index}" for index in range(1, keys + 1)},
        models,
        InMemoryCoordinationStore("test"),
    )


@pytest.fixture
def stub_gemini(monkeypatch):
    """Replace the SDK-facing helpers so only the rotation logic is exercised."""
    attempts: list[tuple[str, str]] = []

    def _install(generation_loop):
        monkeypatch.setattr(gemini_module, "_get_genai_client", lambda api_key: api_key)
        monkeypatch.setattr(gemini_module, "_build_gemini_config", lambda *args, **kwargs: None)

        async def loop(genai_client, model, _contents, _config, _tool_context, **_options):
            attempts.append((model, genai_client))
            return await generation_loop(model)

        monkeypatch.setattr(gemini_module, "_run_gemini_generation_loop", loop)
        return attempts

    return _install


def test_rejected_keys_do_not_consume_the_generation_budget(stub_gemini) -> None:
    """A 429 answered instantly costs no budget, so every pair still gets a turn."""
    clock = FakeMonotonic()

    async def rejected(_model):
        raise RuntimeError("429 rate limit")

    attempts = stub_gemini(rejected)

    async def scenario() -> None:
        with pytest.raises(RuntimeError, match="429"):
            await gemini_api(
                "system",
                "prompt",
                scheduler=_scheduler(),
                attempt_timeout_seconds=60.0,
                rotation_budget_seconds=1.0,
                clock=clock,
            )

    asyncio.run(scenario())

    assert len(attempts) == 6
    assert {model for model, _ in attempts} == {"model-a", "model-b"}


def test_generation_time_is_what_exhausts_the_budget(stub_gemini) -> None:
    clock = FakeMonotonic()

    async def slow_failure(_model):
        clock.advance(0.5)
        raise RuntimeError("model unavailable")

    attempts = stub_gemini(slow_failure)

    async def scenario() -> None:
        with pytest.raises(RuntimeError, match="model unavailable"):
            await gemini_api(
                "system",
                "prompt",
                scheduler=_scheduler(),
                attempt_timeout_seconds=60.0,
                rotation_budget_seconds=1.0,
                clock=clock,
            )

    asyncio.run(scenario())

    assert len(attempts) == 2


def test_a_hung_pair_is_cut_off_without_ending_the_rotation(monkeypatch) -> None:
    """The real asyncio timeout bounds one model turn; remaining models still get tried."""
    attempts: list[tuple[str, str]] = []
    cancelled: list[str] = []

    def make_client(api_key: str):
        async def generate_content(*, model, **_kwargs):
            attempts.append((model, api_key))
            if model == "model-a":
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    cancelled.append(model)
                    raise
            return SimpleNamespace(text="answered", candidates=[], function_calls=None, usage_metadata=None)

        return SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)))

    monkeypatch.setattr(gemini_module, "_get_genai_client", make_client)
    monkeypatch.setattr(gemini_module, "_build_gemini_config", lambda *args, **kwargs: None)

    async def scenario() -> None:
        answer, actions = await gemini_api(
            "system",
            "prompt",
            scheduler=_scheduler(),
            attempt_timeout_seconds=0.05,
            rotation_budget_seconds=5.0,
        )
        assert answer == "answered"
        assert actions == []

    asyncio.run(scenario())

    assert [model for model, _ in attempts] == ["model-a", "model-b"]
    assert cancelled == ["model-a"]


def test_slow_tool_does_not_trip_gemini_attempt_timeout(monkeypatch) -> None:
    """A slow bounded tool like local Whisper must not be cancelled by ai.timeout_seconds."""
    from unittest.mock import AsyncMock

    from google.genai import types

    def response(part):
        return types.GenerateContentResponse(
            candidates=[types.Candidate(content=types.Content(role="model", parts=[part]))],
        )

    calls = AsyncMock(
        side_effect=[
            response(types.Part.from_function_call(name="transcribe_audio", args={})),
            response(types.Part(text="I heard you.")),
        ]
    )
    client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=calls)))
    monkeypatch.setattr(gemini_module, "_get_genai_client", lambda _: client)

    clock = FakeMonotonic()

    async def slow_tool(fn_call, _tool_context, *, analyze_image=None, image_budget=None):
        assert fn_call.name == "transcribe_audio"
        clock.advance(80)
        return "Whisper transcription:\nالسلام عليكم", None

    monkeypatch.setattr(gemini_module, "_dispatch_gemini_tool", slow_tool)

    answer, actions = asyncio.run(
        gemini_api(
            "system",
            "prompt",
            scheduler=_scheduler(keys=1, models=("m",)),
            attempt_timeout_seconds=3,
            rotation_budget_seconds=5,
            clock=clock,
        )
    )

    assert answer == "I heard you."
    assert actions == []
    assert calls.await_count == 2


@pytest.fixture
def scoped_gemini(monkeypatch, override_settings):
    from shin_ai.providers import gemini_stats, registry
    from shin_ai.settings import GeminiTranscriptionSettings, PreflightSettings, TranscriptionSettings

    providers = {
        "shared": ProviderSettings(
            name="shared", type="gemini", models=("shared-model",), api_keys={"shared-key": "shared-secret"}
        ),
        "dedicated": ProviderSettings(
            name="dedicated",
            type="gemini",
            models=("dedicated-model",),
            api_keys={"dedicated-key": "dedicated-secret"},
            chats={"telegram": ("10",)},
        ),
    }
    ai = replace(
        get_settings().ai,
        providers=providers,
        primary="shared",
        fallbacks=("dedicated",),
        preflight=PreflightSettings(enabled=False),
    )
    for module in (registry, gemini_module, gemini_stats):
        override_settings(
            module,
            ai=ai,
            transcription=TranscriptionSettings(gemini=GeminiTranscriptionSettings(enabled=False)),
        )
    monkeypatch.setattr(gemini_module, "_gemini_schedulers", {})
    monkeypatch.setattr(
        gemini_module,
        "get_api_keys",
        lambda: {
            "shared-key": "shared-secret",
            "dedicated-key": "dedicated-secret",
        },
    )
    monkeypatch.setattr(
        gemini_stats,
        "get_api_keys",
        lambda: {
            "shared-key": "shared-secret",
            "dedicated-key": "dedicated-secret",
        },
    )
    store = InMemoryCoordinationStore("scoped-gemini-test")
    monkeypatch.setattr(gemini_module, "get_coordination_store", lambda: store)
    return providers


def _message(platform="telegram", chat_id=10):
    return SimpleNamespace(platform=platform, chat=SimpleNamespace(id=chat_id))


def test_router_uses_only_the_selected_gemini_keys_and_models(scoped_gemini, stub_gemini):
    from shin_ai.core.provider_router import call_ai_provider

    async def answer(_model):
        return SimpleNamespace(text="answered", usage_metadata=None), []

    attempts = stub_gemini(answer)

    async def scenario():
        for msg in (_message(), _message(chat_id=99), _message(platform="discord")):
            response, _ = await call_ai_provider(msg=msg, system_prompt="system", prompt="hello")
            assert response == "answered"

    asyncio.run(scenario())
    assert attempts == [
        ("dedicated-model", "dedicated-secret"),
        ("shared-model", "shared-secret"),
        ("shared-model", "shared-secret"),
    ]


def test_image_tool_uses_only_chat_eligible_gemini_providers(scoped_gemini, stub_gemini, monkeypatch):
    from shin_ai.core import chat_tools

    async def answer(_model):
        return SimpleNamespace(text="an image", usage_metadata=None), []

    attempts = stub_gemini(answer)

    async def scenario():
        for msg in (_message(), _message(chat_id=99)):
            media = [
                {
                    "bytes": b"image",
                    "mime_type": "image/png",
                    "sender": "User",
                    "position": "current message",
                    "media_type": "photo",
                }
            ]
            from unittest.mock import AsyncMock

            monkeypatch.setattr(chat_tools, "load_chat_images", AsyncMock(return_value=media))
            assert await chat_tools.ask_gemini_about_image("question", None, msg, None) == "an image"

    asyncio.run(scenario())
    assert attempts == [("dedicated-model", "dedicated-secret"), ("shared-model", "shared-secret")]


def test_direct_gemini_execution_rejects_other_chats(scoped_gemini, stub_gemini):
    from shin_ai.core.provider_router import execute_provider_once

    async def answer(_model):
        raise AssertionError("Restricted provider must not execute")

    attempts = stub_gemini(answer)

    async def scenario():
        provider = scoped_gemini["dedicated"]
        with pytest.raises(ValueError, match="not assigned"):
            await execute_provider_once(provider, _message(chat_id=99), "system", "prompt")
        with pytest.raises(ValueError, match="No eligible"):
            await gemini_api("system", "prompt", provider=provider, msg=_message(chat_id=99))
        with pytest.raises(ValueError, match="No eligible"):
            await gemini_api("system", "prompt", provider=provider)

    asyncio.run(scenario())
    assert attempts == []


def test_gemini_health_reports_separate_provider_pools(scoped_gemini):
    from shin_ai.providers import gemini_stats

    report = asyncio.run(gemini_stats.get_gemini_stats_message())
    shared, dedicated = report.split("**dedicated**")
    assert "**shared**" in shared
    assert "shared-model" in shared and "dedicated-model" not in shared
    assert "dedicated-model" in dedicated and "shared-model" not in dedicated
    assert report.count("1/1 eligible") == 2
    assert "```" not in report
    assert "shared-secret" not in report and "dedicated-secret" not in report


def test_detailed_gemini_health_keeps_key_issues_in_their_provider_block(scoped_gemini):
    from shin_ai.providers import gemini_stats
    from shin_ai.providers.gemini_errors import classify_gemini_error

    async def scenario():
        for provider in scoped_gemini.values():
            scheduler = gemini_module.get_gemini_scheduler(provider)
            reservation = await scheduler.reserve(provider.models[0])
            await reservation.failed(classify_gemini_error(RuntimeError("429 rate limit")))
        return await gemini_stats.get_gemini_stats_message(detailed=True)

    report = asyncio.run(scenario())
    shared, dedicated = report.split("**dedicated**")
    assert "shared-key: rate_limit" in shared and "dedicated-key" not in shared
    assert "dedicated-key: rate_limit" in dedicated and "shared-key" not in dedicated
    assert "```" not in report
    assert report.count("0/1 eligible · 1 cooling") == 2


def test_image_tool_does_not_download_without_an_eligible_provider(scoped_gemini, stub_gemini, monkeypatch):
    from unittest.mock import AsyncMock

    from shin_ai.core import chat_tools

    load = AsyncMock()
    monkeypatch.setattr(chat_tools, "load_chat_images", load)

    scoped_gemini.pop("shared")

    async def answer(_model):
        raise AssertionError("No eligible provider must mean no API calls")

    attempts = stub_gemini(answer)

    async def scenario():
        msg = _message(chat_id=99)
        result = await chat_tools.ask_gemini_about_image("question", None, msg, None)
        assert "No eligible Gemini provider" in result
        load.assert_not_awaited()

    asyncio.run(scenario())
    assert attempts == []


@pytest.mark.parametrize("model", ["test-model", "gemini-3.8-flash", "gemini-4-hydrogen"])
def test_image_tool_works_while_single_gemini_pair_is_reserved(monkeypatch, model):
    from unittest.mock import AsyncMock

    from google.genai import types

    from shin_ai.core import chat_tools
    from shin_ai.platforms.models import UnifiedChat, UnifiedMessage
    from shin_ai.providers import registry

    msg = UnifiedMessage("telegram", 1, UnifiedChat(10, None, "PRIVATE"), None)
    provider = SimpleNamespace(is_available_for=lambda *_: True)
    scheduler = _scheduler(keys=1, models=(model,))
    platform = SimpleNamespace(
        supported_moderation_actions=frozenset(),
        supports_stickers=False,
    )

    def response(part):
        return types.GenerateContentResponse(
            candidates=[types.Candidate(content=types.Content(role="model", parts=[part]))],
        )

    responses = iter(
        [
            response(
                types.Part.from_function_call(name="ask_gemini_about_image", args={"question": "what?"})
            ),
            *([response(types.Part(text="the vision result"))] if model == "test-model" else []),
            response(types.Part(text="the final answer")),
        ]
    )

    async def generate_content(**kwargs):
        return next(responses)

    calls = AsyncMock(side_effect=generate_content)
    client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=calls)))
    monkeypatch.setattr(gemini_module, "_get_genai_client", lambda _: client)
    monkeypatch.setattr(gemini_module, "get_gemini_scheduler", lambda _: scheduler)
    monkeypatch.setattr(registry, "get_first_gemini_provider", lambda *_: provider)
    monkeypatch.setattr(
        chat_tools,
        "load_chat_images",
        AsyncMock(
            return_value=[
                {
                    "bytes": b"image",
                    "mime_type": "image/png",
                    "sender": "u",
                    "position": "1",
                    "media_type": "photo",
                }
            ]
        ),
    )

    answer, actions = asyncio.run(
        gemini_api("system", "what is this?", tool_context=(platform, msg), scheduler=scheduler)
    )

    assert answer == "the final answer"
    assert actions == []
    if model != "test-model":
        assert calls.await_count == 2
        result = calls.await_args.kwargs["contents"][-1].parts[0].function_response
        assert result.parts[0].inline_data.data == b"image"
        assert result.parts[0].inline_data.mime_type == "image/png"
        assert "what?" in result.response["result"]
        return
    assert calls.await_count == 3
    assert calls.await_args_list[1].kwargs["config"].tools is None
    tool_result = calls.await_args_list[2].kwargs["contents"][-1].parts[0].function_response
    assert tool_result.response["result"] == "the vision result"


def test_gemini_answers_with_tool_results_after_three_tool_rounds(monkeypatch):
    from unittest.mock import AsyncMock

    from google.genai import types

    def response(part):
        return types.GenerateContentResponse(
            candidates=[types.Candidate(content=types.Content(role="model", parts=[part]))],
        )

    tool_call = response(types.Part.from_function_call(name="search_chat_history", args={"query": "photo"}))
    generate = AsyncMock(
        side_effect=[tool_call] * 3 + [response(types.Part(text="Please reply to the photo."))]
    )
    client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate)))
    monkeypatch.setattr(gemini_module, "_get_genai_client", lambda _: client)
    dispatch = AsyncMock(return_value=("No matching photo.", None))
    monkeypatch.setattr(gemini_module, "_dispatch_gemini_tool", dispatch)

    answer, actions = asyncio.run(gemini_api("system", "prompt", scheduler=_scheduler(keys=1, models=("m",))))

    assert answer == "Please reply to the photo."
    assert actions == []
    assert dispatch.await_count == 3
    final = generate.await_args.kwargs
    assert final["config"].tool_config.function_calling_config.mode == types.FunctionCallingConfigMode.NONE
    assert final["contents"][-1].parts[0].function_response.response == {"result": "No matching photo."}


@pytest.mark.parametrize("keys", [2, 20])
def test_unavailable_model_does_not_starve_healthy_fallback(keys, stub_gemini):
    clock = FakeMonotonic()

    async def generate(model):
        clock.advance(0.4)
        if model == "model-a":
            raise RuntimeError("503 UNAVAILABLE")
        return SimpleNamespace(text="answered", usage_metadata=None), []

    attempts = stub_gemini(generate)
    result, _ = asyncio.run(
        gemini_api(
            "system",
            "prompt",
            scheduler=_scheduler(keys=keys),
            attempt_timeout_seconds=1,
            rotation_budget_seconds=0.8,
            clock=clock,
        )
    )
    assert result == "answered"
    assert [model for model, _ in attempts] == ["model-a", "model-b"]


def test_last_pair_can_still_answer_after_quota_errors(stub_gemini):
    models = ("a", "b", "c", "d")

    async def generate(_model):
        if len(attempts) < 80:
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        return SimpleNamespace(text="last one"), []

    attempts = stub_gemini(generate)
    result, _ = asyncio.run(gemini_api("system", "prompt", scheduler=_scheduler(20, models)))
    assert result == "last one"
    assert len(set(attempts)) == 80
    assert [model for model, _ in attempts[:4]] == list(models)


def test_invalid_request_moves_to_next_model_without_cooling_pool(stub_gemini):
    from google.genai.errors import ClientError

    async def generate(model):
        if model == "model-a":
            raise ClientError(400, {"message": "unsupported parameter"})
        return SimpleNamespace(text="ok"), []

    scheduler = _scheduler(20)
    attempts = stub_gemini(generate)
    asyncio.run(gemini_api("system", "prompt", scheduler=scheduler))
    assert len(attempts) == 2
    assert asyncio.run(scheduler.health_snapshot()).models["model-a"].eligible_keys == 20


@pytest.mark.parametrize("error", ["503 UNAVAILABLE", "429 quota"])
def test_outage_does_not_repeat_on_every_key_or_next_message(stub_gemini, error):
    async def generate(model):
        if model == "model-a":
            raise RuntimeError(error)
        return SimpleNamespace(text="ok"), []

    scheduler = _scheduler(20)
    attempts = stub_gemini(generate)
    for _ in range(2):
        asyncio.run(gemini_api("system", "prompt", scheduler=scheduler))
    assert [model for model, _ in attempts] == ["model-a", "model-b", "model-b"]


def test_pool_wide_503_is_bounded(stub_gemini):
    async def generate(_model):
        raise RuntimeError("503 UNAVAILABLE")

    attempts = stub_gemini(generate)
    with pytest.raises(RuntimeError, match="503"):
        asyncio.run(gemini_api("system", "prompt", scheduler=_scheduler(20)))
    assert [model for model, _ in attempts] == ["model-a", "model-b"] * 2


def test_rotation_deadline_caps_in_flight_request(monkeypatch):
    clock = FakeMonotonic()
    timeouts = []

    async def expire(call, **kwargs):
        timeout = kwargs["timeout"]
        call.close()
        timeouts.append(timeout)
        clock.advance(timeout)
        raise TimeoutError

    async def generate(**_kwargs):
        pytest.fail("The simulated deadline should cancel the pending request")

    client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate)))
    monkeypatch.setattr(gemini_module, "_get_genai_client", lambda _: client)
    monkeypatch.setattr(gemini_module.asyncio, "wait_for", expire)
    with pytest.raises(TimeoutError):
        asyncio.run(
            gemini_api(
                "system",
                "prompt",
                scheduler=_scheduler(),
                attempt_timeout_seconds=12,
                rotation_budget_seconds=6,
                clock=clock,
            )
        )
    assert timeouts == [3, 3]


def test_quota_after_tool_resumes_turn_on_new_key(monkeypatch):
    from unittest.mock import AsyncMock

    from google.genai import types

    tool = types.Part.from_function_call(name="send_reaction", args={"emoji": "👍"})
    response = types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=[tool]))]
    )
    generate = AsyncMock(
        side_effect=[
            response,
            RuntimeError("429 quota"),
            SimpleNamespace(text="[SKIP]", function_calls=None),
        ]
    )
    client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate)))
    monkeypatch.setattr(gemini_module, "_get_genai_client", lambda _: client)
    action = {"type": "reaction", "emoji": "👍"}
    dispatch = AsyncMock(return_value=("queued", action))
    monkeypatch.setattr(gemini_module, "_dispatch_gemini_tool", dispatch)

    answer, actions = asyncio.run(gemini_api("system", "prompt", scheduler=_scheduler(2)))
    assert answer == "[SKIP]"
    assert actions == [action]
    dispatch.assert_awaited_once()
    assert generate.await_count == 3
    assert generate.await_args.kwargs["model"] == "model-a"
    assert generate.await_args.kwargs["contents"][-1].parts[0].function_response.name == "send_reaction"


def test_turn_timeout_stays_above_slow_threshold_on_four_model_split_budget(monkeypatch):
    seen_timeouts: list[float] = []
    clock = FakeMonotonic()

    async def fake_wait_for(awaitable, **kwargs):
        seen_timeouts.append(kwargs["timeout"])
        clock.advance(7.0)
        return await awaitable

    async def generate(**_kwargs):
        return SimpleNamespace(text="answered slowly", function_calls=None, usage_metadata=None)

    client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate)))
    monkeypatch.setattr(gemini_module, "_get_genai_client", lambda _: client)
    monkeypatch.setattr(gemini_module.asyncio, "wait_for", fake_wait_for)

    scheduler = _scheduler(keys=2, models=("m1", "m2", "m3", "m4"))
    answer, _ = asyncio.run(
        gemini_api(
            "system",
            "prompt",
            scheduler=scheduler,
            attempt_timeout_seconds=12.0,
            rotation_budget_seconds=22.5,
            clock=clock,
        )
    )
    assert answer == "answered slowly"
    assert seen_timeouts == [11.25]
    snapshot = asyncio.run(scheduler.health_snapshot())
    assert snapshot.models["m1"].slow is True


def test_mid_tool_failure_does_not_corrupt_reused_conversation_history(monkeypatch):
    from unittest.mock import AsyncMock

    from google.genai import types

    tool_a = types.Part.from_function_call(name="send_reaction", args={"emoji": "👍"})
    tool_b = types.Part.from_function_call(name="search_chat_history", args={"query": "x"})
    tool_response = types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=[tool_a, tool_b]))]
    )
    final_response = SimpleNamespace(text="recovered", function_calls=None, usage_metadata=None)

    seen_contents_lengths: list[int] = []

    async def generate(**kwargs):
        seen_contents_lengths.append(len(kwargs["contents"]))
        if len(seen_contents_lengths) <= 2:
            return tool_response
        return final_response

    client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate)))
    monkeypatch.setattr(gemini_module, "_get_genai_client", lambda _: client)

    action = {"type": "reaction", "emoji": "👍"}
    dispatch_calls = 0

    async def dispatch(fn_call, *_args, **_kwargs):
        nonlocal dispatch_calls
        dispatch_calls += 1
        if dispatch_calls == 1:
            return "queued", action
        if dispatch_calls == 2:
            raise RuntimeError("429 quota during nested image tool")
        if fn_call.name == "send_reaction":
            return "queued", action
        return "found", None

    monkeypatch.setattr(gemini_module, "_dispatch_gemini_tool", AsyncMock(side_effect=dispatch))

    answer, actions = asyncio.run(gemini_api("system", "prompt", scheduler=_scheduler(2, models=("m",))))
    assert answer == "recovered"
    assert actions == [action]
    # Second key starts clean with just [prompt], not an orphaned model function_call.
    assert seen_contents_lengths == [1, 1, 4]


def test_gemini_config_uses_provider_thinking_level_and_low_for_preflight(monkeypatch):
    from unittest.mock import AsyncMock

    from shin_ai.settings import ProviderSettings

    generate = AsyncMock(return_value=SimpleNamespace(text="ok", function_calls=None, usage_metadata=None))
    client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate)))
    monkeypatch.setattr(gemini_module, "_get_genai_client", lambda _: client)

    provider = ProviderSettings(
        name="g",
        type="gemini",
        api_keys={"k": "secret"},
        models=("gemini-4-hydrogen",),
        thinking_level="high",
    )
    scheduler = _scheduler(1, models=("gemini-4-hydrogen",))
    asyncio.run(gemini_api("system", "prompt", provider=provider, scheduler=scheduler))
    assert generate.await_args.kwargs["config"].thinking_config.thinking_level == "HIGH"

    asyncio.run(gemini_api("system", "prompt", provider=provider, scheduler=scheduler, preflight=True))
    assert generate.await_args.kwargs["config"].thinking_config.thinking_level == "LOW"


def test_gstats_excludes_busy_key_until_released(scoped_gemini):
    from shin_ai.providers import gemini_stats

    async def scenario():
        scheduler = gemini_module.get_gemini_scheduler(scoped_gemini["shared"])
        reservation = await scheduler.reserve("shared-model")
        assert await scheduler.reserve("shared-model") is None
        report = await gemini_stats.get_gemini_stats_message()
        shared, dedicated = report.split("**dedicated**")
        assert "0/1 eligible · 1 busy" in shared
        assert "· busy" in shared
        assert "1/1 eligible" in dedicated
        await reservation.release()
        assert (await gemini_stats.get_gemini_stats_message()).count("1/1 eligible") == 2

    asyncio.run(scenario())


def test_gstats_distinguishes_unknown_recovered_and_slow_keys():
    from shin_ai.providers.gemini_errors import classify_gemini_error
    from shin_ai.providers.gemini_stats import format_model_health

    async def scenario():
        store = InMemoryCoordinationStore()
        clock = FakeMonotonic()
        scheduler = GeminiScheduler(
            {"a": "one", "b": "two", "c": "three"}, ["first", "second"], store, clock=clock
        )
        first = await scheduler.reserve("first")
        await first.succeeded(first_turn_seconds=8)
        second = await scheduler.reserve("first")
        await second.failed(classify_gemini_error(RuntimeError("429 quota retry after 10s")))
        clock.advance(11)
        snapshot = await scheduler.health_snapshot()
        report = "\n".join(line for model in format_model_health(snapshot, detailed=True) for line in model)
        assert report.index("#1 second") < report.index("#2 first")
        assert "1 ok, 1 unknown, 1 retryable" in report
        assert "slow" in report
        assert "rate_limit until" not in report

    asyncio.run(scenario())


@pytest.mark.asyncio
async def test_rotation_revisits_a_busy_model_after_another_attempt(monkeypatch):
    scheduler = _scheduler(keys=2)
    busy = [await scheduler.reserve("model-b") for _ in range(2)]
    attempts = []

    async def generate(*, model, **kwargs):
        attempts.append(model)
        if model == "model-b":
            return SimpleNamespace(text="available now", function_calls=None)
        if len(attempts) == 2:
            await busy[0].release()
        raise RuntimeError("429 quota")

    client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate)))
    monkeypatch.setattr(gemini_module, "_get_genai_client", lambda _: client)
    answer, _ = await gemini_api("system", "prompt", scheduler=scheduler)
    assert answer == "available now"
    assert attempts == ["model-a", "model-a", "model-b"]
    await busy[1].release()


@pytest.mark.asyncio
async def test_vision_quota_rotates_the_reserved_pair_without_replaying_tools(monkeypatch, caplog):
    from unittest.mock import AsyncMock

    from google.genai import types

    from shin_ai.core import chat_tools
    from shin_ai.platforms.models import UnifiedChat, UnifiedMessage

    scheduler = _scheduler(3, ("older",))
    platform = SimpleNamespace(supported_moderation_actions=frozenset(), supports_stickers=False)
    msg = UnifiedMessage("telegram", 1, UnifiedChat(10, None, "PRIVATE"), None)
    load = AsyncMock(
        return_value=[
            dict(bytes=b"picture", mime_type="image/png", sender="u", position="1", media_type="photo")
        ]
    )
    monkeypatch.setattr(chat_tools, "load_chat_images", load)
    calls = []
    completed_during_429 = []

    def client(key):
        async def generate_content(*, contents, config, **kwargs):
            calls.append(key)
            if config.tools is None:
                if key != "secret-3":
                    completed_during_429.extend(
                        r
                        for r in caplog.records
                        if getattr(r, "event_name", None) == "tool.completed"
                        and getattr(r, "event_fields", {}).get("tool") == "ask_gemini_about_image"
                    )
                    raise RuntimeError("429 quota")
                return SimpleNamespace(text="a cat")
            if len(contents) == 1:
                parts = [
                    types.Part.from_function_call(name="send_reaction", args={"emoji": "👍"}),
                    types.Part.from_function_call(name="ask_gemini_about_image", args={"question": "what?"}),
                ]
                return types.GenerateContentResponse(
                    candidates=[types.Candidate(content=types.Content(role="model", parts=parts))]
                )
            result = contents[-1].parts[0].function_response.response["result"]
            return SimpleNamespace(text=result, function_calls=None)

        return SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)))

    monkeypatch.setattr(gemini_module, "_get_genai_client", client)
    with caplog.at_level("INFO"):
        answer, actions = await gemini_api(
            "system", "question", scheduler=scheduler, tool_context=(platform, msg)
        )
    assert answer == "a cat"
    assert len(actions) == 1
    assert calls == ["secret-1", "secret-1", "secret-2", "secret-3", "secret-3"]
    load.assert_awaited_once()
    assert (await scheduler.health_snapshot()).models["older"].cooling_keys == 2
    assert completed_during_429 == []
    image_completed = [
        r
        for r in caplog.records
        if getattr(r, "event_name", None) == "tool.completed"
        and getattr(r, "event_fields", {}).get("tool") == "ask_gemini_about_image"
    ]
    assert len(image_completed) == 1
    assert image_completed[0].event_fields["result_chars"] == len("a cat")


@pytest.mark.asyncio
async def test_vision_invalid_request_returns_tool_error_without_dropping_model(monkeypatch, caplog):
    from unittest.mock import AsyncMock

    from google.genai import types

    from shin_ai.core import chat_tools
    from shin_ai.platforms.models import UnifiedChat, UnifiedMessage

    scheduler = _scheduler(2, ("older",))
    platform = SimpleNamespace(supported_moderation_actions=frozenset(), supports_stickers=False)
    msg = UnifiedMessage("telegram", 1, UnifiedChat(10, None, "PRIVATE"), None)
    load = AsyncMock(
        return_value=[
            dict(bytes=b"corrupt", mime_type="image/png", sender="u", position="1", media_type="photo")
        ]
    )
    monkeypatch.setattr(chat_tools, "load_chat_images", load)
    calls = []

    def client(key):
        async def generate_content(*, contents, config, **kwargs):
            calls.append((key, config.tools is None))
            if config.tools is None:
                error = RuntimeError("400 INVALID_ARGUMENT: Unable to process input image.")
                error.status_code = 400
                raise error
            if len(contents) == 1:
                parts = [
                    types.Part.from_function_call(name="ask_gemini_about_image", args={"question": "what?"}),
                ]
                return types.GenerateContentResponse(
                    candidates=[types.Candidate(content=types.Content(role="model", parts=parts))]
                )
            tool_result = contents[-1].parts[0].function_response.response["result"]
            return SimpleNamespace(text=f"fallback reply: {tool_result}", function_calls=None)

        return SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)))

    monkeypatch.setattr(gemini_module, "_get_genai_client", client)
    with caplog.at_level("INFO"):
        answer, actions = await gemini_api(
            "system", "question", scheduler=scheduler, tool_context=(platform, msg)
        )
    assert "Tool ask_gemini_about_image failed" in answer
    assert actions == []
    assert calls == [("secret-1", False), ("secret-1", True), ("secret-1", False)]
    load.assert_awaited_once()
    events = [
        getattr(r, "event_name", None)
        for r in caplog.records
        if getattr(r, "event_fields", {}).get("tool") == "ask_gemini_about_image"
    ]
    assert events == ["tool.requested", "tool.failed"]


@pytest.mark.asyncio
async def test_vision_exhausted_retries_emits_tool_failed(monkeypatch, caplog):
    from unittest.mock import AsyncMock

    from google.genai import types

    from shin_ai.core import chat_tools
    from shin_ai.platforms.models import UnifiedChat, UnifiedMessage

    scheduler = _scheduler(2, ("older",))
    platform = SimpleNamespace(supported_moderation_actions=frozenset(), supports_stickers=False)
    msg = UnifiedMessage("telegram", 1, UnifiedChat(10, None, "PRIVATE"), None)
    load = AsyncMock(
        return_value=[dict(bytes=b"img", mime_type="image/png", sender="u", position="1", media_type="photo")]
    )
    monkeypatch.setattr(chat_tools, "load_chat_images", load)

    async def generate_content(*, config, **_kwargs):
        if config.tools is None:
            raise TimeoutError("vision failed")
        fn = types.Part.from_function_call(name="ask_gemini_about_image", args={"question": "what?"})
        return types.GenerateContentResponse(
            candidates=[types.Candidate(content=types.Content(role="model", parts=[fn]))]
        )

    client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)))
    monkeypatch.setattr(gemini_module, "_get_genai_client", lambda _: client)

    with caplog.at_level("INFO"), pytest.raises(TimeoutError, match="vision failed"):
        await gemini_api("system", "question", scheduler=scheduler, tool_context=(platform, msg))

    image_records = [
        r for r in caplog.records if getattr(r, "event_fields", {}).get("tool") == "ask_gemini_about_image"
    ]
    assert [getattr(r, "event_name", None) for r in image_records] == ["tool.requested", "tool.failed"]
    assert image_records[1].exc_info is not None
    assert isinstance(image_records[1].exc_info[1], TimeoutError)


@pytest.mark.asyncio
async def test_vision_abandoned_when_budget_expires_or_fallback_model_wins_emits_tool_failed(
    monkeypatch, caplog
):
    from unittest.mock import AsyncMock

    from google.genai import types

    from shin_ai.core import chat_tools
    from shin_ai.platforms.models import UnifiedChat, UnifiedMessage

    platform = SimpleNamespace(supported_moderation_actions=frozenset(), supports_stickers=False)
    msg = UnifiedMessage("telegram", 1, UnifiedChat(10, None, "PRIVATE"), None)
    load = AsyncMock(
        return_value=[dict(bytes=b"img", mime_type="image/png", sender="u", position="1", media_type="photo")]
    )
    monkeypatch.setattr(chat_tools, "load_chat_images", load)

    # Case 1: Re-enqueued vision model cannot retry because the generation budget expires.
    clock = FakeMonotonic()

    async def timeout_on_vision(*, config, **_kwargs):
        if config.tools is None:
            clock.advance(5.0)
            raise TimeoutError("vision timeout")
        fn = types.Part.from_function_call(name="ask_gemini_about_image", args={"question": "what?"})
        return types.GenerateContentResponse(
            candidates=[types.Candidate(content=types.Content(role="model", parts=[fn]))]
        )

    client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=timeout_on_vision)))
    monkeypatch.setattr(gemini_module, "_get_genai_client", lambda _: client)
    with caplog.at_level("INFO"), pytest.raises(TimeoutError, match="vision timeout"):
        await gemini_api(
            "system",
            "question",
            scheduler=_scheduler(2, ("older",)),
            tool_context=(platform, msg),
            rotation_budget_seconds=5.0,
            clock=clock,
        )
    events = [
        getattr(r, "event_name", None)
        for r in caplog.records
        if getattr(r, "event_fields", {}).get("tool") == "ask_gemini_about_image"
    ]
    assert events == ["tool.requested", "tool.failed"]

    # Case 2: Model A fails vision and is re-enqueued behind Model B, which succeeds.
    caplog.clear()

    async def fallback_model_answers(*, model, config, **_kwargs):
        if model == "older-b":
            return SimpleNamespace(text="answered by b", function_calls=None)
        if config.tools is None:
            raise TimeoutError("vision timeout on a")
        fn = types.Part.from_function_call(name="ask_gemini_about_image", args={"question": "what?"})
        return types.GenerateContentResponse(
            candidates=[types.Candidate(content=types.Content(role="model", parts=[fn]))]
        )

    client_b = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content=fallback_model_answers))
    )
    monkeypatch.setattr(gemini_module, "_get_genai_client", lambda _: client_b)
    with caplog.at_level("INFO"):
        answer, _ = await gemini_api(
            "system",
            "question",
            scheduler=_scheduler(2, ("older-a", "older-b")),
            tool_context=(platform, msg),
        )
    assert answer == "answered by b"
    events = [
        getattr(r, "event_name", None)
        for r in caplog.records
        if getattr(r, "event_fields", {}).get("tool") == "ask_gemini_about_image"
    ]
    assert events == ["tool.requested", "tool.failed"]


@pytest.mark.asyncio
async def test_slow_quota_rejections_can_reach_the_last_pair(monkeypatch):
    clock = FakeMonotonic()
    attempted = set()

    def client(key):
        async def generate_content(*, model, **kwargs):
            attempted.add((key, model))
            if len(attempted) == 80:
                clock.advance(6)
                return SimpleNamespace(text="last pair", function_calls=None)
            clock.advance(0.625)
            raise RuntimeError("429 quota")

        return SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)))

    monkeypatch.setattr(gemini_module, "_get_genai_client", client)
    answer, _ = await gemini_api(
        "system",
        "hello",
        scheduler=_scheduler(20, ("a", "b", "c", "d")),
        rotation_budget_seconds=45,
        clock=clock,
    )
    assert answer == "last pair"
    assert clock() == 55.375


@pytest.mark.parametrize(
    ("preflight", "allowance", "expected"), [(False, 2, 12), (False, 0, 10), (True, 2, 10)]
)
@pytest.mark.asyncio
async def test_quota_allowance_is_shared_across_providers_and_disabled_for_preflight(
    preflight, allowance, expected, monkeypatch, override_settings
):
    from shin_ai.core import provider_router

    clock = FakeMonotonic()
    override_settings(provider_router, "ai", quota_retry_seconds=allowance)
    providers = [
        ProviderSettings(
            name=name, type="gemini", models=(name,), api_keys={str(i): f"{name}-{i}" for i in range(20)}
        )
        for name in ("primary", "fallback")
    ]
    store = InMemoryCoordinationStore()
    monkeypatch.setattr(
        gemini_module, "get_gemini_scheduler", lambda p: GeminiScheduler(p.api_keys, p.models, store)
    )
    attempts = []

    async def generate_content(*, model, **kwargs):
        attempts.append(model)
        clock.advance(1)
        raise RuntimeError("429 quota")

    client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)))
    monkeypatch.setattr(gemini_module, "_get_genai_client", lambda _: client)
    answer, _ = await provider_router.call_ai_provider(
        msg=_message(),
        system_prompt="system",
        prompt="hello",
        provider_chain=providers,
        preflight=preflight,
        global_timeout_seconds=10,
        clock=clock,
    )
    assert answer is None
    assert clock() == expected
    assert attempts.count("fallback") == 5


@pytest.mark.asyncio
async def test_standalone_image_request_receives_no_quota_retry_extension(monkeypatch, override_settings):
    clock = FakeMonotonic()
    override_settings(gemini_module, "ai", quota_retry_seconds=12.0)

    async def generate_content(*, model, **kwargs):
        clock.advance(1.0)
        raise RuntimeError("429 quota")

    client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)))
    monkeypatch.setattr(gemini_module, "_get_genai_client", lambda _: client)
    media = [dict(bytes=b"img", mime_type="image/png", sender="u", position="1", media_type="photo")]

    with pytest.raises(RuntimeError, match="429"):
        await gemini_api(
            "system",
            "describe",
            media_list=media,
            allow_tools=False,
            scheduler=_scheduler(20, ("vision",)),
            rotation_budget_seconds=5.0,
            clock=clock,
        )
    assert clock() == 5.0


@pytest.mark.asyncio
async def test_slow_model_lookup_preserves_fallback_budget(monkeypatch):
    from shin_ai.core import provider_router

    clock = FakeMonotonic()
    primary_scheduler = _scheduler(1, ("primary",))
    fallback_scheduler = _scheduler(1, ("fallback",))
    real_model_order = primary_scheduler.model_order

    async def slow_model_order():
        clock.advance(4.0)
        return await real_model_order()

    monkeypatch.setattr(primary_scheduler, "model_order", slow_model_order)
    schedulers = iter([primary_scheduler, fallback_scheduler])
    monkeypatch.setattr(gemini_module, "get_gemini_scheduler", lambda _: next(schedulers))

    timeouts: list[float] = []

    async def wait_for(coro, **kwargs):
        timeout = kwargs["timeout"]
        timeouts.append(timeout)
        if len(timeouts) == 1:
            clock.advance(timeout)
            coro.close()
            raise TimeoutError
        return await coro

    async def generate_content(**_kwargs):
        return SimpleNamespace(text="fallback ok", function_calls=None)

    client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)))
    monkeypatch.setattr(gemini_module, "_get_genai_client", lambda _: client)
    monkeypatch.setattr(gemini_module.asyncio, "wait_for", wait_for)

    providers = [
        ProviderSettings(name=name, type="gemini", models=(name,), api_keys={"k": "secret"})
        for name in ("primary", "fallback")
    ]
    answer, _ = await provider_router.call_ai_provider(
        msg=_message(),
        system_prompt="system",
        prompt="hello",
        provider_chain=providers,
        attempt_timeout_seconds=12.0,
        global_timeout_seconds=10.0,
        clock=clock,
    )
    assert answer == "fallback ok"
    assert timeouts == [1.0, 5.0]
    assert clock() == 5.0


@pytest.mark.asyncio
async def test_explicit_clock_cannot_bypass_active_parent_budget(monkeypatch):
    from shin_ai.providers.budget import ProviderBudget, bind_budget

    clock = FakeMonotonic()
    timeouts: list[float] = []
    calls = 0

    async def wait_for(coro, **kwargs):
        timeouts.append(kwargs["timeout"])
        return await coro

    async def generate_content(**_kwargs):
        nonlocal calls
        calls += 1
        return SimpleNamespace(text="ok", function_calls=None)

    client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)))
    monkeypatch.setattr(gemini_module, "_get_genai_client", lambda _: client)
    monkeypatch.setattr(gemini_module.asyncio, "wait_for", wait_for)

    # Bound method lookups have distinct identities (`clock.__call__ is not clock.__call__`).
    parent = ProviderBudget(clock.__call__, 1.0, 10.0, quota_retry_remaining=0.0)
    with bind_budget(parent):
        answer, _ = await gemini_api(
            "system",
            "prompt",
            scheduler=_scheduler(1, ("m",)),
            rotation_budget_seconds=5.0,
            clock=clock.__call__,
        )
    assert answer == "ok"
    assert timeouts == [1.0]

    clock.advance(2.0)
    with bind_budget(parent), pytest.raises(TimeoutError, match="budget exhausted"):
        await gemini_api(
            "system",
            "prompt",
            scheduler=_scheduler(1, ("m",)),
            rotation_budget_seconds=5.0,
            clock=clock.__call__,
        )
    assert calls == 1


@pytest.mark.asyncio
async def test_single_key_single_model_retries_once_on_transient_503(monkeypatch):
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(gemini_module, "_retry_sleep", fake_sleep)

    attempts = 0

    async def recover_on_second(**_kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("503 UNAVAILABLE")
        return SimpleNamespace(text="recovered", function_calls=None)

    client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=recover_on_second)))
    monkeypatch.setattr(gemini_module, "_get_genai_client", lambda _: client)

    scheduler = _scheduler(1, ("solo",))
    answer, _ = await gemini_api("system", "prompt", scheduler=scheduler, rotation_budget_seconds=10.0)
    assert answer == "recovered"
    assert attempts == 2
    assert len(sleeps) == 1
    assert (await scheduler.pair_health("solo", "key-1")).status == "healthy"

    # A persistent 503 still stops after 2 attempts instead of looping.
    attempts = 0
    sleeps.clear()

    async def always_503(**_kwargs):
        nonlocal attempts
        attempts += 1
        raise RuntimeError("503 UNAVAILABLE")

    bad_client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=always_503)))
    monkeypatch.setattr(gemini_module, "_get_genai_client", lambda _: bad_client)
    with pytest.raises(RuntimeError, match="503"):
        await gemini_api("system", "prompt", scheduler=_scheduler(1, ("solo",)), rotation_budget_seconds=10.0)
    assert attempts == 2


@pytest.mark.asyncio
async def test_single_key_four_models_hands_off_to_fallback_and_retries_when_standalone(monkeypatch):
    from shin_ai.providers.budget import ProviderBudget, bind_budget

    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(gemini_module, "_retry_sleep", fake_sleep)

    models = ("m1", "m2", "m3", "m4")
    seen_with_fallback: list[str] = []

    async def all_503(*, model, **_kwargs):
        seen_with_fallback.append(model)
        raise RuntimeError("503 UNAVAILABLE")

    client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=all_503)))
    monkeypatch.setattr(gemini_module, "_get_genai_client", lambda _: client)

    # With a fallback provider reserved, stop after trying all 4 models once.
    clock = FakeMonotonic()
    parent = ProviderBudget(clock, 45.0, 12.0, quota_retry_remaining=0.0)
    with bind_budget(parent), pytest.raises(RuntimeError, match="503"):
        await gemini_api(
            "system",
            "prompt",
            scheduler=_scheduler(1, models),
            rotation_budget_seconds=22.5,
            clock=clock,
        )
    assert seen_with_fallback == list(models)
    assert sleeps == []

    # Standalone (no fallback reserve): retry after backoff when all 4 models hit a 503 blip.
    standalone_seen: list[str] = []

    async def recover_on_second_pass(*, model, **_kwargs):
        standalone_seen.append(model)
        if len(standalone_seen) <= len(models):
            raise RuntimeError("503 UNAVAILABLE")
        return SimpleNamespace(text="recovered on pass 2", function_calls=None)

    client2 = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content=recover_on_second_pass))
    )
    monkeypatch.setattr(gemini_module, "_get_genai_client", lambda _: client2)
    answer, _ = await gemini_api(
        "system",
        "prompt",
        scheduler=_scheduler(1, models),
        rotation_budget_seconds=20.0,
        clock=FakeMonotonic(),
    )
    assert answer == "recovered on pass 2"
    assert standalone_seen == ["m1", "m2", "m3", "m4", "m1"]
    assert len(sleeps) == 1


def _history_tool_request():
    from google.genai import types

    part = types.Part.from_function_call(name="search_chat_history", args={"query": "hi"})
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=[part]))]
    )


@pytest.mark.asyncio
async def test_local_tool_releases_gemini_lease_for_concurrent_chat_and_reclaims(monkeypatch):
    scheduler = _scheduler(1, ("solo",))
    tool_entered = asyncio.Event()
    allow_tool_finish = asyncio.Event()

    async def generate_content(*, contents, **_kwargs):
        first = contents[0]
        if first == "chat-a" and len(contents) == 1:
            return _history_tool_request()
        if first == "chat-a":
            return SimpleNamespace(text="chat-a done", function_calls=None)
        return SimpleNamespace(text="chat-b done", function_calls=None)

    async def slow_tool(_fn_call, _tool_context, *, analyze_image=None, image_budget=None):
        tool_entered.set()
        await allow_tool_finish.wait()
        return "tool result", None

    client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)))
    monkeypatch.setattr(gemini_module, "_get_genai_client", lambda _: client)
    monkeypatch.setattr(gemini_module, "_dispatch_gemini_tool", slow_tool)

    task_a = asyncio.create_task(gemini_api("system", "chat-a", scheduler=scheduler))
    await tool_entered.wait()

    # While Chat A runs a local tool, Chat B uses the exact same single key immediately.
    answer_b, _ = await gemini_api("system", "chat-b", scheduler=scheduler)
    assert answer_b == "chat-b done"

    allow_tool_finish.set()
    answer_a, _ = await task_a
    assert answer_a == "chat-a done"


@pytest.mark.asyncio
async def test_busy_single_key_waits_for_in_flight_request_and_skips_wait_when_cooling(monkeypatch):
    from shin_ai.providers.gemini_errors import GeminiFailure, GeminiFailureKind

    clock = FakeMonotonic()
    scheduler = GeminiScheduler(
        {"k": "secret"}, ["solo"], InMemoryCoordinationStore(clock=clock), clock=clock
    )
    held = await scheduler.reserve("solo")
    assert held is not None
    sleeps = []

    async def release_during_wait(seconds):
        sleeps.append(seconds)
        clock.advance(seconds)
        await held.release()

    async def generate_content(**_kwargs):
        return SimpleNamespace(text="served after wait", function_calls=None)

    client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)))
    monkeypatch.setattr(gemini_module, "_get_genai_client", lambda _: client)
    monkeypatch.setattr(gemini_module, "_retry_sleep", release_during_wait)
    answer, _ = await gemini_api(
        "system", "prompt", scheduler=scheduler, rotation_budget_seconds=10.0, clock=clock
    )
    assert answer == "served after wait"
    assert sleeps == [0.05]

    sleeps.clear()
    pair = await scheduler.reserve("solo")
    assert pair is not None
    await pair.failed(GeminiFailure(GeminiFailureKind.RATE_LIMIT, 429, 60.0, "429 quota"))

    with pytest.raises(RuntimeError, match="No eligible Gemini key/model pair"):
        await gemini_api("system", "prompt", scheduler=scheduler, rotation_budget_seconds=10.0, clock=clock)
    assert sleeps == []


@pytest.mark.asyncio
@pytest.mark.parametrize("handoff", ["same_key", "switch", "switch_then_quota"])
async def test_tool_handoff_tracks_health_and_reuses_successful_keys(monkeypatch, handoff):
    clock = FakeMonotonic()
    scheduler = GeminiScheduler(
        {"key-1": "secret-1", "key-2": "secret-2"}, ["m"], InMemoryCoordinationStore(clock=clock), clock=clock
    )
    held = None
    calls = []

    async def tool(*args, **kwargs):
        nonlocal held
        if handoff != "same_key":
            held = await scheduler.reserve("m", excluded_keys={"key-2"})
            assert held is not None
        return "result", None

    def client(key):
        async def generate(*, contents, **kwargs):
            calls.append(key)
            if len(contents) == 1:
                clock.advance(7)
                return _history_tool_request()
            if key == "secret-2":
                await held.release()
                if handoff == "switch_then_quota":
                    raise RuntimeError("429 quota")
            return SimpleNamespace(text="resumed", function_calls=None)

        return SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate)))

    monkeypatch.setattr(gemini_module, "_get_genai_client", client)
    monkeypatch.setattr(gemini_module, "_dispatch_gemini_tool", tool)
    answer, _ = await gemini_api("system", "prompt", scheduler=scheduler, clock=clock)
    assert answer == "resumed"
    expected = {
        "same_key": ["secret-1", "secret-1"],
        "switch": ["secret-1", "secret-2"],
        "switch_then_quota": ["secret-1", "secret-2", "secret-1"],
    }
    assert calls == expected[handoff]
    assert (await scheduler.pair_health("m", "key-1")).slow_until == 67
    assert (await scheduler.pair_health("m", "key-2")).slow_until == 0


@pytest.mark.asyncio
async def test_single_key_respects_explicit_503_retry_after(monkeypatch, stub_gemini):
    clock = FakeMonotonic()
    scheduler = GeminiScheduler({"k": "secret"}, ["m"], InMemoryCoordinationStore(clock=clock), clock=clock)

    async def unavailable(model):
        error = RuntimeError("503 UNAVAILABLE")
        error.response = SimpleNamespace(status_code=503, headers={"Retry-After": "60"})
        raise error

    async def sleep(seconds):
        clock.advance(seconds)

    monkeypatch.setattr(gemini_module, "_retry_sleep", sleep)
    attempts = stub_gemini(unavailable)
    with pytest.raises(RuntimeError, match="503"):
        await gemini_api("system", "prompt", scheduler=scheduler, clock=clock)
    assert len(attempts) == 1
    assert clock() == 0
    assert (await scheduler.pair_health("m", "k")).cooldown_until == 60


@pytest.mark.asyncio
@pytest.mark.parametrize("during_tool", [False, True])
async def test_lease_freed_as_claim_fails_is_retried(monkeypatch, during_tool):
    clock = FakeMonotonic()
    store = InMemoryCoordinationStore(clock=clock)
    scheduler = GeminiScheduler({"k": "secret"}, ["m"], store, clock=clock)
    held = None if during_tool else await scheduler.reserve("m")
    claim = store.claim
    contended = False

    async def release_on_contention(*args, **kwargs):
        nonlocal contended
        claimed = await claim(*args, **kwargs)
        if not claimed:
            if contended or not during_tool:
                await held.release()
            contended = True
        return claimed

    async def tool(*args, **kwargs):
        nonlocal held
        held = await scheduler.reserve("m")
        return "result", None

    async def generate(*, contents, **kwargs):
        if during_tool and len(contents) == 1:
            return _history_tool_request()
        return SimpleNamespace(text="answered", function_calls=None)

    async def sleep(seconds):
        clock.advance(seconds)

    client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate)))
    monkeypatch.setattr(store, "claim", release_on_contention)
    monkeypatch.setattr(gemini_module, "_get_genai_client", lambda _: client)
    monkeypatch.setattr(gemini_module, "_dispatch_gemini_tool", tool)
    monkeypatch.setattr(gemini_module, "_retry_sleep", sleep)
    answer, _ = await gemini_api("system", "prompt", scheduler=scheduler, clock=clock)
    assert answer == "answered"


@pytest.mark.asyncio
async def test_queued_retry_cannot_bypass_another_chats_retry_after(monkeypatch, stub_gemini):
    from shin_ai.providers.gemini_errors import GeminiFailure, GeminiFailureKind

    clock = FakeMonotonic()
    scheduler = GeminiScheduler({"k": "secret"}, ["m"], InMemoryCoordinationStore(clock=clock), clock=clock)

    async def unavailable(model):
        raise RuntimeError("503 UNAVAILABLE")

    async def another_chat_during_backoff(seconds):
        clock.advance(6)
        other = await scheduler.reserve("m")
        assert other is not None
        await other.failed(GeminiFailure(GeminiFailureKind.TRANSIENT, 503, 60, "busy"))

    monkeypatch.setattr(gemini_module, "_retry_sleep", another_chat_during_backoff)
    attempts = stub_gemini(unavailable)
    with pytest.raises(RuntimeError, match="503"):
        await gemini_api("system", "prompt", scheduler=scheduler, clock=clock)
    assert len(attempts) == 1
    assert (await scheduler.pair_health("m", "k")).cooldown_until == 66


@pytest.mark.asyncio
@pytest.mark.parametrize(("preflight", "reserved", "limit"), [(True, 0, 0.5), (False, 20, 2), (False, 0, 6)])
async def test_busy_wait_is_bounded_across_all_models(monkeypatch, preflight, reserved, limit):
    from shin_ai.providers.budget import ProviderBudget, bind_budget

    clock = FakeMonotonic()
    scheduler = GeminiScheduler(
        {"k": "secret"}, ["m1", "m2"], InMemoryCoordinationStore(clock=clock), clock=clock
    )
    held = [await scheduler.reserve(model) for model in scheduler.models]

    async def sleep(seconds):
        clock.advance(seconds)

    monkeypatch.setattr(gemini_module, "_retry_sleep", sleep)
    with (
        bind_budget(ProviderBudget(clock, 20 + reserved, 12)),
        pytest.raises(RuntimeError, match="No eligible"),
    ):
        await gemini_api(
            "system", "prompt", scheduler=scheduler, preflight=preflight, rotation_budget_seconds=20
        )
    assert clock() == pytest.approx(limit)
    for pair in held:
        await pair.release()


@pytest.mark.asyncio
async def test_post_tool_error_without_active_lease_keeps_healthy_key_available(monkeypatch):
    clock = FakeMonotonic()
    store = InMemoryCoordinationStore(clock=clock)
    scheduler = GeminiScheduler({"k": "secret"}, ["m"], store, clock=clock)
    try_reserve = scheduler.try_reserve
    glitched = False
    calls = []

    async def glitch_first_reclaim(model, **kwargs):
        nonlocal glitched
        if kwargs.get("preferred_key") == "k" and not glitched:
            glitched = True
            raise RuntimeError("transient store error")
        return await try_reserve(model, **kwargs)

    async def tool(*args, **kwargs):
        return "result", None

    async def generate(*, contents, **kwargs):
        calls.append(len(contents))
        if len(contents) == 1:
            return _history_tool_request()
        return SimpleNamespace(text="resumed after glitch", function_calls=None)

    client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate)))
    monkeypatch.setattr(scheduler, "try_reserve", glitch_first_reclaim)
    monkeypatch.setattr(gemini_module, "_get_genai_client", lambda _: client)
    monkeypatch.setattr(gemini_module, "_dispatch_gemini_tool", tool)

    answer, _ = await gemini_api("system", "prompt", scheduler=scheduler, clock=clock)
    assert answer == "resumed after glitch"
    assert calls == [1, 3]
    assert (await scheduler.pair_health("m", "k")).status == "healthy"


@pytest.mark.asyncio
async def test_gemini_hides_fallback_reserve_from_nested_calls_and_restores_on_exit(monkeypatch):
    from shin_ai.providers.budget import ProviderBudget, bind_budget, current_budget

    clock = FakeMonotonic()
    seen_remaining: list[float] = []

    async def tool(*args, **kwargs):
        active = current_budget()
        assert active is not None
        seen_remaining.append(active.remaining())
        clock.advance(4.0)
        return "result", None

    async def generate(*, contents, **kwargs):
        clock.advance(3.0)
        if len(contents) == 1:
            return _history_tool_request()
        return SimpleNamespace(text="done", function_calls=None)

    client = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate)))
    monkeypatch.setattr(gemini_module, "_get_genai_client", lambda _: client)
    monkeypatch.setattr(gemini_module, "_dispatch_gemini_tool", tool)

    parent = ProviderBudget(clock, 40.0, 12.0, quota_retry_remaining=0.0)
    with bind_budget(parent):
        answer, _ = await gemini_api(
            "system",
            "prompt",
            scheduler=_scheduler(1, ("m",)),
            rotation_budget_seconds=15.0,
            clock=clock,
        )
        # Fallback reserve (25s) restored; only the 6s of generation counted, not the 4s local tool.
        assert parent.remaining() == pytest.approx(34.0)

    assert answer == "done"
    assert seen_remaining == [pytest.approx(12.0)]


def test_extract_gemini_text_concatenates_split_parts_without_inserting_newlines():
    from google.genai import types

    split_word = types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(text="thinking", thought=True),
                        types.Part(text="عيوني للب"),
                        types.Part(text="شمهندس بابا والله، خلاص حرمت تكرر يا برعي"),
                    ],
                )
            )
        ]
    )
    assert gemini_module._extract_gemini_text(split_word) == (
        "عيوني للبشمهندس بابا والله، خلاص حرمت تكرر يا برعي"
    )

    split_tag_and_spaces = types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(text="[REPLY_"),
                        types.Part(text="TO:1202542] "),
                        types.Part(text="hello"),
                        types.Part(text=" "),
                        types.Part(text="world"),
                    ],
                )
            ),
            types.Candidate(
                content=types.Content(
                    role="model",
                    parts=[types.Part(text="unused second candidate")],
                )
            ),
        ]
    )
    assert gemini_module._extract_gemini_text(split_tag_and_spaces) == "[REPLY_TO:1202542] hello world"

    explicit_newline = types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part(text="line 1"),
                        types.Part(text="\n"),
                        types.Part(text="line 2"),
                    ],
                )
            )
        ]
    )
    assert gemini_module._extract_gemini_text(explicit_newline) == "line 1\nline 2"
