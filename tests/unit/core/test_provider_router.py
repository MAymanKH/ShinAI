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


def test_router_lets_a_slow_provider_finish_its_own_rotation() -> None:
    """The router must not cut a provider off: rotation is the provider's job.

    The executor takes longer than the attempt timeout, which previously killed
    it mid-rotation and left the remaining models untried.
    """

    async def scenario() -> None:
        async def execute(_provider, _msg, _system, _prompt, _platform, **kwargs):
            assert kwargs["attempt_timeout_seconds"] == 0.05
            await asyncio.sleep(0.2)
            return "finished", []

        answer, _ = await call_ai_provider(
            msg=None,
            system_prompt="system",
            prompt="hello",
            provider_chain=[_provider("gemini", "gemini")],
            executor=execute,
            max_retries=1,
            attempt_timeout_seconds=0.05,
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
    from shin_ai.providers.usage import record_local_tool_seconds

    now = 0.0
    calls = []

    async def execute(provider, *_args, **kwargs):
        nonlocal now
        calls.append((provider.name, kwargs["rotation_budget_seconds"]))
        if provider.name == "primary":
            # 50s inside local Whisper plus 2s model failure should leave 8s for fallback.
            now += 50.0
            record_local_tool_seconds(50.0)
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
