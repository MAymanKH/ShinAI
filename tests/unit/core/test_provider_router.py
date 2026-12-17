import asyncio
from types import SimpleNamespace

from shin_ai.core.provider_router import call_ai_provider


def run(coro):
    return asyncio.run(coro)


def _provider(name: str, provider_type: str = "openai"):
    return SimpleNamespace(name=name, type=provider_type)


def test_router_retries_openai_then_falls_back() -> None:
    async def scenario() -> None:
        primary = _provider("primary", "openai")
        fallback = _provider("fallback", "gemini")
        calls: list[tuple[str, str]] = []

        async def execute(provider, _msg, _system, prompt, _platform, **_kwargs):
            calls.append((provider.name, prompt))
            if provider is primary:
                raise RuntimeError("temporary failure")
            return "ok", []

        answer, actions = await call_ai_provider(
            msg=None,
            system_prompt="system",
            prompt="hello",
            provider_chain=[primary, fallback],
            executor=execute,
            max_retries=2,
            attempt_timeout_seconds=1,
            global_timeout_seconds=10,
        )

        assert answer == "ok"
        assert actions == []
        assert [name for name, _ in calls] == ["primary", "primary", "fallback"]
        assert "Previous attempt failed with RuntimeError" in calls[1][1]
        assert calls[2][1] == "hello"

    run(scenario())


def test_router_accepts_tool_only_response() -> None:
    async def execute(*_args, **_kwargs):
        return "", [{"type": "reaction", "emoji": "👍"}]

    answer, actions = run(
        call_ai_provider(
            msg=None,
            system_prompt="system",
            prompt="hello",
            provider_chain=[_provider("gemini", "gemini")],
            executor=execute,
        )
    )

    assert answer == ""
    assert actions == [{"type": "reaction", "emoji": "👍"}]


def test_router_lets_a_slow_provider_finish_its_own_rotation(monkeypatch) -> None:
    """The router must not cut a provider off: rotation is the provider's job.

    The executor takes longer than the attempt timeout, which previously killed
    it mid-rotation and left the remaining models untried.
    """

    async def scenario() -> None:
        now = 0.0
        monkeypatch.setattr(asyncio.get_running_loop(), "time", lambda: now)

        async def execute(_provider, _msg, _system, _prompt, _platform, **kwargs):
            nonlocal now
            assert kwargs["attempt_timeout_seconds"] == 1
            now += 4
            await asyncio.sleep(0)
            return "finished", []

        answer, _ = await call_ai_provider(
            msg=None,
            system_prompt="system",
            prompt="hello",
            provider_chain=[_provider("gemini", "gemini")],
            executor=execute,
            max_retries=1,
            attempt_timeout_seconds=1,
            clock=lambda: now,
            global_timeout_seconds=10,
        )

        assert answer == "finished"

    run(scenario())


def test_router_records_and_logs_winning_provider_and_model(caplog) -> None:
    from shin_ai.providers.usage import capture_provider_execution, record_provider_execution

    async def scenario() -> None:
        provider = SimpleNamespace(name="gemini", type="gemini", model=None)

        async def execute(*_args, **_kwargs):
            record_provider_execution("gemini", "gemini-3.8-flash")
            return "YES", []

        with caplog.at_level("INFO", logger="shin_ai"):
            with capture_provider_execution() as info:
                answer, _ = await call_ai_provider(
                    msg=None,
                    system_prompt="system",
                    prompt="hello",
                    provider_chain=[provider],
                    executor=execute,
                    max_retries=1,
                )

        assert answer == "YES"
        assert info == {"provider": "gemini", "model": "gemini-3.8-flash"}
        succeeded = [
            record for record in caplog.records if getattr(record, "event_name", None) == "provider.succeeded"
        ]
        assert len(succeeded) == 1
        assert succeeded[0].event_fields["provider"] == "gemini"
        assert succeeded[0].event_fields["model"] == "gemini-3.8-flash"
        assert "provider=gemini model=gemini-3.8-flash" in succeeded[0].getMessage()

    run(scenario())


def test_gemini_gets_one_rotation_and_leaves_time_for_fallback():
    now = 0.0
    calls = []

    async def execute(provider, *_args, **kwargs):
        nonlocal now
        calls.append((provider.name, kwargs["rotation_budget_seconds"]))
        if provider.name == "primary":
            now += 3.0
            raise RuntimeError("503 unavailable")
        return "ok", []

    answer, _ = run(
        call_ai_provider(
            msg=None,
            system_prompt="system",
            prompt="hello",
            provider_chain=[_provider("primary", "gemini"), _provider("fallback", "gemini")],
            executor=execute,
            max_retries=3,
            global_timeout_seconds=10,
            clock=lambda: now,
        )
    )
    assert answer == "ok"
    assert calls == [("primary", 5), ("fallback", 7)]


def test_router_excludes_local_tool_time_before_falling_back() -> None:
    from shin_ai.providers.budget import provider_time

    now = 0.0
    calls = []

    async def execute(provider, *_args, **kwargs):
        nonlocal now
        calls.append((provider.name, kwargs["rotation_budget_seconds"]))
        if provider.name == "primary":
            # 50s inside local Whisper plus 2s model failure should leave 8s for fallback.
            with provider_time(local=True):
                now += 50.0
            now += 2.0
            raise RuntimeError("503 unavailable")
        return "fallback ok", []

    answer, _ = run(
        call_ai_provider(
            msg=None,
            system_prompt="system",
            prompt="hello",
            provider_chain=[_provider("primary", "gemini"), _provider("fallback", "gemini")],
            executor=execute,
            global_timeout_seconds=10,
            clock=lambda: now,
        )
    )
    assert answer == "fallback ok"
    assert calls == [("primary", 5.0), ("fallback", 8.0)]


def test_nested_vision_charges_generation_and_excludes_image_download(monkeypatch):
    from unittest.mock import AsyncMock

    from shin_ai.coordination import InMemoryCoordinationStore
    from shin_ai.core import chat_tools
    from shin_ai.platforms.models import UnifiedChat, UnifiedMessage
    from shin_ai.providers import gemini, openai_compatible, registry
    from shin_ai.providers.gemini_scheduler import GeminiScheduler
    from shin_ai.settings import ProviderSettings

    now = 0
    msg = UnifiedMessage("telegram", 1, UnifiedChat(10, None, "PRIVATE"), None)
    platform = SimpleNamespace(supported_moderation_actions=frozenset(), supports_stickers=False)
    primary = ProviderSettings(name="openai", type="openai", model="chat", api_key="key", base_url="url")
    vision = ProviderSettings(name="vision", type="gemini", models=("vision",), api_keys={"k": "secret"})
    scheduler = GeminiScheduler(vision.api_keys, vision.models, InMemoryCoordinationStore())
    monkeypatch.setattr(registry, "get_first_gemini_provider", lambda *_: vision)
    monkeypatch.setattr(gemini, "get_gemini_scheduler", lambda _: scheduler)
    calls = []
    timeouts = []

    async def wait_for(call, **kwargs):
        timeouts.append(kwargs["timeout"])
        return await call

    async def download(*args):
        nonlocal now
        now += 50
        return [dict(bytes=b"x", mime_type="image/png", sender="u", position="1", media_type="photo")]

    async def analyze(**kwargs):
        nonlocal now
        calls.append("vision")
        now += 3
        return SimpleNamespace(text="a cat", function_calls=None)

    async def complete(**kwargs):
        nonlocal now
        calls.append("chat")
        now += 2
        if len(calls) > 1:
            raise RuntimeError("unexpected extra generation")
        function = SimpleNamespace(name="ask_gemini_about_image", arguments='{"question":"what?"}')
        message = SimpleNamespace(
            tool_calls=[SimpleNamespace(id="id", function=function)], model_dump=lambda **_: {}
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=complete)))
    monkeypatch.setattr(asyncio, "wait_for", wait_for)
    monkeypatch.setattr(openai_compatible, "_get_client", AsyncMock(return_value=client))
    monkeypatch.setattr(chat_tools, "load_chat_images", download)
    monkeypatch.setattr(
        gemini,
        "_get_genai_client",
        lambda _: SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=analyze))),
    )
    answer, _ = run(
        call_ai_provider(
            msg=msg,
            platform=platform,
            system_prompt="system",
            prompt="hello",
            provider_chain=[primary, vision],
            max_retries=1,
            attempt_timeout_seconds=12,
            global_timeout_seconds=5,
            clock=lambda: now,
        )
    )
    assert answer is None
    assert calls == ["chat", "vision"]
    assert timeouts == [5, 3]


def test_nested_vision_skips_download_when_generation_budget_is_exhausted(monkeypatch, caplog):
    from unittest.mock import AsyncMock

    from shin_ai.coordination import InMemoryCoordinationStore
    from shin_ai.core import chat_tools
    from shin_ai.platforms.models import UnifiedChat, UnifiedMessage
    from shin_ai.providers import gemini, openai_compatible, registry
    from shin_ai.providers.gemini_scheduler import GeminiScheduler
    from shin_ai.settings import ProviderSettings

    now = 0
    msg = UnifiedMessage("telegram", 1, UnifiedChat(10, None, "PRIVATE"), None)
    platform = SimpleNamespace(supported_moderation_actions=frozenset(), supports_stickers=False)
    primary = ProviderSettings(name="openai", type="openai", model="chat", api_key="key", base_url="url")
    vision = ProviderSettings(name="vision", type="gemini", models=("vision",), api_keys={"k": "secret"})
    scheduler = GeminiScheduler(vision.api_keys, vision.models, InMemoryCoordinationStore())
    monkeypatch.setattr(registry, "get_first_gemini_provider", lambda *_: vision)
    monkeypatch.setattr(gemini, "get_gemini_scheduler", lambda _: scheduler)
    downloads = 0
    vision_calls = 0

    async def wait_for(call, **kwargs):
        return await call

    async def download(*args):
        nonlocal downloads, now
        downloads += 1
        now += 10
        return [dict(bytes=b"x", mime_type="image/png", sender="u", position="1", media_type="photo")]

    async def analyze(**kwargs):
        nonlocal vision_calls, now
        vision_calls += 1
        now += 3
        return SimpleNamespace(text="first image", function_calls=None)

    async def complete(**kwargs):
        nonlocal now
        now += 2
        tool_calls = [
            SimpleNamespace(
                id="id-1",
                function=SimpleNamespace(name="ask_gemini_about_image", arguments='{"question":"first?"}'),
            ),
            SimpleNamespace(
                id="id-2",
                function=SimpleNamespace(name="ask_gemini_about_image", arguments='{"question":"second?"}'),
            ),
        ]
        message = SimpleNamespace(tool_calls=tool_calls, model_dump=lambda **_: {})
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=complete)))
    monkeypatch.setattr(asyncio, "wait_for", wait_for)
    monkeypatch.setattr(openai_compatible, "_get_client", AsyncMock(return_value=client))
    monkeypatch.setattr(chat_tools, "load_chat_images", download)
    monkeypatch.setattr(
        gemini,
        "_get_genai_client",
        lambda _: SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=analyze))),
    )
    with caplog.at_level("ERROR"):
        answer, _ = run(
            call_ai_provider(
                msg=msg,
                platform=platform,
                system_prompt="system",
                prompt="hello",
                provider_chain=[primary],
                max_retries=1,
                attempt_timeout_seconds=12,
                global_timeout_seconds=5,
                clock=lambda: now,
            )
        )
    assert answer is None
    assert downloads == 1
    assert vision_calls == 1
    assert any(
        getattr(record, "event_name", None) == "tool.failed"
        and record.exc_info is not None
        and isinstance(record.exc_info[1], TimeoutError)
        for record in caplog.records
    )
