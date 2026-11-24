from shin_ai.core.request_context import (
    reset_request_context,
    web_search_count,
    web_search_exhausted,
    web_search_start_time,
)


def test_reset_request_context_clears_tool_state() -> None:
    web_search_count.set(3)
    web_search_start_time.set(123.0)
    web_search_exhausted.set(True)

    reset_request_context()

    assert web_search_count.get() == 0
    assert web_search_start_time.get() == 0.0
    assert web_search_exhausted.get() is False


def test_media_call_budget_is_shared_across_tasks_and_resets_per_request():
    import asyncio

    from shin_ai.core.request_context import bind_media_tool_budget, claim_media_tool_call

    async def attempt(tool):
        return claim_media_tool_call(tool)

    async def scenario():
        with bind_media_tool_budget():
            results = await asyncio.gather(*(attempt("ask_gemini_about_image") for _ in range(3)))
            assert results == [True, True, False]
            assert claim_media_tool_call("transcribe_audio")
        with bind_media_tool_budget():
            assert claim_media_tool_call("ask_gemini_about_image")

    asyncio.run(scenario())
