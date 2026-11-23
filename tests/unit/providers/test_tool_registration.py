"""The system prompt advertises a fixed tool set; every provider must honour it."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from shin_ai.core import chat_tools
from shin_ai.core.chat_tools import (
    ASK_GEMINI_ABOUT_IMAGE_TOOL_SCHEMA,
    TOOLS,
)
from shin_ai.utils.action_tools import ACTION_TOOL_HANDLERS, POST_ACTION_TOOL_REMINDER

# Tools named in the static system prompt under "TOOLS & CAPABILITIES".
ADVERTISED_TOOLS = {
    "search_web_tool",
    "memory_lookup_tool",
    "ask_gemini_about_image",
    "transcribe_audio",
    "send_reaction",
    "send_sticker",
    "moderate_user",
}


def _tool_names(schemas) -> set[str]:
    return {schema["function"]["name"] for schema in schemas}


def test_every_advertised_tool_has_a_schema() -> None:
    available = _tool_names(TOOLS) | _tool_names([ASK_GEMINI_ABOUT_IMAGE_TOOL_SCHEMA])
    assert ADVERTISED_TOOLS <= available


def test_action_tools_all_have_handlers() -> None:
    assert set(ACTION_TOOL_HANDLERS) == {"send_reaction", "send_sticker", "moderate_user"}


def test_post_action_reminder_has_one_definition() -> None:
    from shin_ai.providers import gemini, tool_loop

    assert gemini.POST_ACTION_TOOL_REMINDER is POST_ACTION_TOOL_REMINDER
    assert tool_loop.POST_ACTION_TOOL_REMINDER is POST_ACTION_TOOL_REMINDER


def test_image_tool_is_available_to_both_providers_before_media_is_loaded(monkeypatch):
    from shin_ai.providers import gemini, tool_loop

    platform = SimpleNamespace(
        supported_moderation_actions=frozenset(),
        supports_stickers=False,
    )
    from shin_ai.platforms.models import UnifiedChat, UnifiedMessage

    msg = UnifiedMessage("telegram", 1, UnifiedChat(7, "chat", "GROUP"), None)
    context = (platform, msg)
    ask = AsyncMock(return_value="an image")
    monkeypatch.setattr(chat_tools, "ask_gemini_about_image", ask)

    assert "ask_gemini_about_image" in _tool_names(chat_tools.tools_for_context(context))
    config = gemini._build_gemini_config("system", "model", context)
    assert "ask_gemini_about_image" in {tool.function_declarations[0].name for tool in config.tools}
    openai_call = SimpleNamespace(
        function=SimpleNamespace(name="ask_gemini_about_image", arguments='{"question": "openai"}')
    )
    gemini_call = SimpleNamespace(name="ask_gemini_about_image", args={"question": "gemini"})

    async def scenario():
        await tool_loop._execute_tool_call("openai", openai_call, context)
        await gemini._dispatch_gemini_tool(gemini_call, context)

    asyncio.run(scenario())
    assert [call.args for call in ask.await_args_list] == [
        ("openai", platform, msg, None),
        ("gemini", platform, msg, None),
    ]


def test_image_tool_does_not_expose_tools_on_vision_request(monkeypatch):
    from shin_ai.platforms.models import UnifiedChat, UnifiedMessage
    from shin_ai.providers import gemini, registry

    msg = UnifiedMessage("telegram", 1, UnifiedChat(7, "chat", "GROUP"), None)
    provider = object()
    monkeypatch.setattr(registry, "get_first_gemini_provider", lambda *_: provider)
    monkeypatch.setattr(chat_tools, "load_chat_images", AsyncMock(return_value=[{"bytes": b"x"}]))
    vision = AsyncMock(return_value=("a cat", []))
    monkeypatch.setattr(gemini, "gemini_api", vision)

    assert asyncio.run(chat_tools.ask_gemini_about_image("what is this?", object(), msg, None)) == "a cat"
    assert vision.await_args.kwargs["allow_tools"] is False
    assert vision.await_args.kwargs["provider"] is provider
    assert gemini._build_gemini_config("system", "model", allow_tools=False).tools is None


@pytest.mark.parametrize("schema", TOOLS)
def test_schemas_are_well_formed(schema) -> None:
    assert schema["type"] == "function"
    function = schema["function"]
    assert function["name"] and function["description"]
    parameters = function["parameters"]
    assert parameters["type"] == "object"
    for required in parameters.get("required", []):
        assert required in parameters["properties"]


def test_chat_history_search_is_credential_and_chat_scoped(monkeypatch):
    import json

    from shin_ai.platforms.models import UnifiedChat, UnifiedMessage, UnifiedUser
    from shin_ai.providers import gemini, tool_loop
    from shin_ai.utils import context_manager

    monkeypatch.setattr(context_manager, "_context_buffer", None)
    platform = SimpleNamespace(coordination_scope="telegram:primary")
    user = UnifiedUser(10, "nora", "Nora", False)

    def record(mid, chat, scope, text):
        msg = UnifiedMessage("telegram", mid, UnifiedChat(chat, None, "GROUP"), user, text=text)
        context_manager.add_message_to_context(msg, coordination_scope=scope)
        return msg

    record(1, 20, platform.coordination_scope, "Release notes are ready")
    record(2, 20, "telegram:other", "Other account release notes")
    record(3, 21, platform.coordination_scope, "Other chat release notes")
    current = record(4, 20, platform.coordination_scope, "Find the release notes")
    context = (platform, current)
    args = {"query": "RELEASE NOTES", "sender": "@nora", "limit": 1}
    openai = SimpleNamespace(function=SimpleNamespace(name="search_chat_history", arguments=json.dumps(args)))
    gemini_call = SimpleNamespace(name="search_chat_history", args=args)

    async def scenario():
        openai_result, openai_action = await tool_loop._execute_tool_call("openai", openai, context)
        gemini_result, gemini_action = await gemini._dispatch_gemini_tool(gemini_call, context)
        assert openai_action is gemini_action is None
        assert openai_result == gemini_result
        assert [entry["message_id"] for entry in json.loads(openai_result)["matches"]] == ["1"]

    asyncio.run(scenario())
