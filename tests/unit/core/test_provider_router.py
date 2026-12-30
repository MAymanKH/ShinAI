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
        assert [prompt for _, prompt in calls] == ["hello"] * 3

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


def test_internal_memory_update_alone_does_not_suppress_provider_fallback() -> None:
    async def execute(provider, *_args, **_kwargs):
        if provider.name == "primary":
            return "", [{"type": "memory_update"}]
        return "hello", []

    result = run(
        call_ai_provider(
            msg=None,
            system_prompt="system",
            prompt="hello",
            provider_chain=[_provider("primary"), _provider("fallback")],
            executor=execute,
            max_retries=1,
        )
    )
    assert result == ("hello", [])


def test_literal_or_incomplete_tool_call_triggers_fallback_while_skip_is_retained() -> None:
    for bad_answer in (
        'update_memory(action="remember", scope="user", key="name", value="Sam")',
        'update_memory(action="remember", scope="user", key="name", value="Sam --- [SKIP]',
        '```python\nupdate_memory(key="name", value="Sam")\n```',
        '```\n[update_memory key="name" value="Sam"]\n```',
        'send_reaction(emoji="👍")',
    ):

        async def execute(provider, *_args, _bad=bad_answer, **_kwargs):
            if provider.name == "primary":
                return _bad, [{"type": "memory_update"}]
            return "fallback reply", []

        result = run(
            call_ai_provider(
                msg=None,
                system_prompt="system",
                prompt="hello",
                provider_chain=[_provider("primary"), _provider("fallback")],
                executor=execute,
                max_retries=1,
            )
        )
        assert result == ("fallback reply", [])

    # Intentional [SKIP] does not fall back to the secondary provider.
    seen: list[str] = []

    async def execute_skip(provider, *_args, **_kwargs):
        seen.append(provider.name)
        return "[SKIP]", []

    skip_result = run(
        call_ai_provider(
            msg=None,
            system_prompt="system",
            prompt="hello",
            provider_chain=[_provider("primary"), _provider("fallback")],
            executor=execute_skip,
            max_retries=1,
        )
    )
    assert skip_result == ("[SKIP]", [])
    assert seen == ["primary"]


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


def _setup_nested_vision(monkeypatch, *, complete, download, analyze):
    from unittest.mock import AsyncMock

    from shin_ai.coordination import InMemoryCoordinationStore
    from shin_ai.core import chat_tools
    from shin_ai.platforms.models import UnifiedChat, UnifiedMessage
    from shin_ai.providers import gemini, openai_compatible, registry
    from shin_ai.providers.gemini_scheduler import GeminiScheduler
    from shin_ai.settings import ProviderSettings

    msg = UnifiedMessage("telegram", 1, UnifiedChat(10, None, "PRIVATE"), None)
    platform = SimpleNamespace(supported_moderation_actions=frozenset(), supports_stickers=False)
    primary = ProviderSettings(name="openai", type="openai", model="chat", api_key="key", base_url="url")
    vision = ProviderSettings(name="vision", type="gemini", models=("vision",), api_keys={"k": "secret"})
    scheduler = GeminiScheduler(vision.api_keys, vision.models, InMemoryCoordinationStore())
    timeouts: list[float] = []

    async def wait_for(call, **kwargs):
        timeouts.append(kwargs["timeout"])
        return await call

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=complete)))
    monkeypatch.setattr(registry, "get_first_gemini_provider", lambda *_: vision)
    monkeypatch.setattr(gemini, "get_gemini_scheduler", lambda _: scheduler)
    monkeypatch.setattr(asyncio, "wait_for", wait_for)
    monkeypatch.setattr(openai_compatible, "_get_client", AsyncMock(return_value=client))
    monkeypatch.setattr(chat_tools, "load_chat_images", download)
    monkeypatch.setattr(
        gemini,
        "_get_genai_client",
        lambda _: SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(generate_content=analyze))),
    )
    return msg, platform, primary, vision, timeouts


def test_nested_vision_charges_generation_and_excludes_image_download(monkeypatch):
    now = 0
    calls = []

    async def download(*args, budget=None):
        nonlocal now
        now += 50
        return [dict(bytes=b"x", mime_type="image/png", sender="u", position="1", media_type="photo")]

    async def analyze(**kwargs):
        nonlocal now
        if kwargs["contents"] == ["hello"]:
            calls.append("fallback")
            return SimpleNamespace(text="fallback answered", function_calls=None)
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

    msg, platform, primary, vision, timeouts = _setup_nested_vision(
        monkeypatch, complete=complete, download=download, analyze=analyze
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
            global_timeout_seconds=10,
            clock=lambda: now,
        )
    )
    assert answer == "fallback answered"
    assert calls == ["chat", "vision", "fallback"]
    assert timeouts == [5, 3, 5]


def test_nested_vision_skips_download_when_generation_budget_is_exhausted(monkeypatch, caplog):
    now = 0
    downloads = 0
    vision_calls = 0

    async def download(*args, budget=None):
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

    msg, platform, primary, _vision, _timeouts = _setup_nested_vision(
        monkeypatch, complete=complete, download=download, analyze=analyze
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


def test_openai_primary_preserves_fallback_budget_instead_of_exhausting_retries() -> None:
    now = 0.0
    calls: list[tuple[str, float]] = []

    async def execute(provider, *_args, **kwargs):
        nonlocal now
        timeout = kwargs["attempt_timeout_seconds"]
        calls.append((provider.name, timeout))
        if provider.name == "openai":
            now += timeout
            raise TimeoutError("slow openai")
        return "gemini ok", []

    answer, _ = run(
        call_ai_provider(
            msg=None,
            system_prompt="system",
            prompt="hello",
            provider_chain=[_provider("openai", "openai"), _provider("gemini", "gemini")],
            executor=execute,
            max_retries=3,
            attempt_timeout_seconds=12.0,
            global_timeout_seconds=45.0,
            clock=lambda: now,
        )
    )
    assert answer == "gemini ok"
    # Attempt 1 takes 12s, attempt 2 is capped at 10.5s, attempt 3 is skipped so Gemini keeps 22.5s.
    assert calls == [("openai", 12.0), ("openai", 10.5), ("gemini", 12.0)]
    assert now == 22.5


def test_openai_fast_fails_auth_and_rate_limit_to_fallback_and_retries_503_cleanly(monkeypatch) -> None:
    from shin_ai.core import provider_router

    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(provider_router, "_retry_sleep", fake_sleep)

    class _StatusError(RuntimeError):
        def __init__(self, status_code: int, message: str) -> None:
            super().__init__(message)
            self.status_code = status_code

    # 401 and 429 skip remaining retries when a fallback exists.
    for status_code in (401, 429):
        seen: list[str] = []

        async def fail_fast(provider, *_args, _code=status_code, _seen=seen, **_kwargs):
            _seen.append(provider.name)
            if provider.name == "openai":
                raise _StatusError(_code, f"HTTP {_code}")
            return "fallback ok", []

        answer, _ = run(
            call_ai_provider(
                msg=None,
                system_prompt="system",
                prompt="hello",
                provider_chain=[_provider("openai", "openai"), _provider("gemini", "gemini")],
                executor=fail_fast,
                max_retries=3,
                global_timeout_seconds=30.0,
            )
        )
        assert answer == "fallback ok"
        assert seen == ["openai", "gemini"]

    # 503 retries cleanly with backoff and without mutating the user prompt.
    prompts: list[str] = []

    async def transient_503(_provider, _msg, _sys, prompt, _platform, **_kwargs):
        prompts.append(prompt)
        if len(prompts) == 1:
            raise _StatusError(503, "Service Unavailable")
        return "recovered", []

    answer, _ = run(
        call_ai_provider(
            msg=None,
            system_prompt="system",
            prompt="hello",
            provider_chain=[_provider("openai", "openai")],
            executor=transient_503,
            max_retries=3,
            global_timeout_seconds=30.0,
        )
    )
    assert answer == "recovered"
    assert prompts == ["hello", "hello"]
    assert sleeps == [0.5]


def test_openai_semaphore_wait_leaves_time_for_fallback(monkeypatch) -> None:
    from unittest.mock import AsyncMock

    from shin_ai.core.provider_router import execute_provider_once
    from shin_ai.providers import openai_compatible
    from shin_ai.settings import ProviderSettings

    primary = ProviderSettings(
        name="limited",
        type="openai",
        base_url="https://example.invalid/v1",
        api_key="k",
        model="m",
        concurrency=1,
    )
    now = 0.0
    waits = []
    sem = asyncio.Semaphore(0)

    async def wait_for_slot(acquire, **kwargs):
        nonlocal now
        acquire.close()
        timeout = kwargs["timeout"]
        waits.append(timeout)
        now += timeout
        raise TimeoutError

    async def execute(provider, *args, **kwargs):
        if provider is primary:
            return await execute_provider_once(provider, *args, **kwargs)
        return "fallback", []

    monkeypatch.setattr(openai_compatible, "_get_semaphore", AsyncMock(return_value=sem))
    monkeypatch.setattr(openai_compatible, "_get_client", AsyncMock(return_value=AsyncMock()))
    monkeypatch.setattr(asyncio, "wait_for", wait_for_slot)
    answer, _ = run(
        call_ai_provider(
            msg=SimpleNamespace(platform="telegram", chat=SimpleNamespace(id=1)),
            system_prompt="system",
            prompt="hello",
            provider_chain=[primary, _provider("fallback", "gemini")],
            executor=execute,
            clock=lambda: now,
            global_timeout_seconds=10,
            attempt_timeout_seconds=2,
        )
    )
    assert answer == "fallback"
    assert waits == [5.0]
    assert sem.locked()


def test_openai_retry_resumes_completed_turns_without_replaying_actions(monkeypatch):
    from unittest.mock import AsyncMock

    from shin_ai.platforms.models import UnifiedChat, UnifiedMessage
    from shin_ai.providers import openai_compatible, tool_loop
    from shin_ai.settings import ProviderSettings

    primary = ProviderSettings(name="primary", type="openai", base_url="url", api_key="k", model="chat")
    fallback = ProviderSettings(name="fallback", type="openai", base_url="url", api_key="k", model="other")
    action = {"type": "reaction", "emoji": "👍"}
    dispatch = AsyncMock(return_value=("result", action))
    monkeypatch.setattr(tool_loop, "dispatch_tool", dispatch)

    def response(**kwargs):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(**kwargs))])

    async def scenario(fail_again):
        turns = []

        async def complete(*, messages, model, **options):
            turns.append((model, len(messages), "tools" in options))
            if model == "other":
                return response(content="fallback")
            if len(turns) <= 3:
                call = SimpleNamespace(
                    id=str(len(turns)), function=SimpleNamespace(name="send_reaction", arguments="{}")
                )
                return response(tool_calls=[call], model_dump=lambda **_: {"role": "assistant"})
            assert messages[-1]["content"].startswith("result")
            if len(turns) == 4 or fail_again:
                raise TimeoutError()
            return response(content="resumed")

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=complete)))
        monkeypatch.setattr(openai_compatible, "_get_client", AsyncMock(return_value=client))
        answer, actions = await call_ai_provider(
            msg=UnifiedMessage("telegram", 1, UnifiedChat(10, None, "PRIVATE"), None),
            system_prompt="system",
            prompt="hello",
            provider_chain=[primary, fallback],
            max_retries=2,
        )
        assert turns[3:5] == [("chat", 8, False)] * 2
        assert dispatch.await_count == 3
        if fail_again:
            assert turns[-1] == ("other", 2, True)
            assert (answer, actions) == ("fallback", [])
        else:
            assert (answer, actions) == ("resumed", [action] * 3)

    run(scenario(False))
    dispatch.reset_mock()
    run(scenario(True))
