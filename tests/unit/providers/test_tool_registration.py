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
    "update_memory",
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


def test_preflight_has_no_tools_and_reports_zero_cached_tokens(caplog):
    from shin_ai.providers import gemini, tool_loop

    completion = AsyncMock(
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="NO", tool_calls=[object()]))],
            usage=SimpleNamespace(
                prompt_tokens=400, completion_tokens=1, prompt_tokens_details=SimpleNamespace(cached_tokens=0)
            ),
        )
    )
    with caplog.at_level("INFO"):
        result = asyncio.run(
            tool_loop.run_tool_calling_chat(
                provider_name="test",
                create_completion=completion,
                system_prompt="classifier",
                prompt="message",
                model="model",
                preflight=True,
            )
        )
    assert result == ("NO", [])
    completion.assert_awaited_once()
    assert "tools" not in completion.await_args.kwargs
    assert "stage=preflight turn=1 input=400 cached=0 output=1" in caplog.text
    config = gemini._build_gemini_config("classifier", "gemini-3-flash", allow_tools=False, preflight=True)
    assert config.tools is None
    assert config.thinking_config.thinking_level.value == "LOW"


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

    context_manager.reset_context_buffer()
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
    long_message = (
        "First detail. " + "Filler. " * 190 + " Middle detail. " + "Filler. " * 190 + " Last detail."
    )
    record(5, 20, platform.coordination_scope, long_message)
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

        result, _ = await chat_tools.dispatch_tool(
            "test", "search_chat_history", {"message_id": "5"}, context
        )
        assert json.loads(result)["matches"][0]["text"] == long_message
        for inaccessible in ("2", "3"):
            result, _ = await chat_tools.dispatch_tool(
                "test", "search_chat_history", {"message_id": inaccessible}, context
            )
            assert result == "No message with that ID in this chat's recent history."

    asyncio.run(scenario())


def test_openai_provider_slow_tool_does_not_trip_attempt_timeout(monkeypatch):
    from shin_ai.providers import openai_compatible, tool_loop
    from shin_ai.settings import ProviderSettings

    class ToolMessage:
        def __init__(self, tool_calls):
            self.content = None
            self.tool_calls = tool_calls

        def model_dump(self, exclude_unset=True):
            return {"role": "assistant", "content": None, "tool_calls": []}

    tool_call = SimpleNamespace(
        id="call-1",
        function=SimpleNamespace(name="transcribe_audio", arguments="{}"),
    )
    responses = iter(
        [
            SimpleNamespace(choices=[SimpleNamespace(message=ToolMessage([tool_call]))], usage=None),
            SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Heard it.", tool_calls=None))],
                usage=None,
            ),
        ]
    )

    semaphore = asyncio.BoundedSemaphore(1)

    async def create_completion(**_kwargs):
        assert semaphore.locked()
        return next(responses)

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(side_effect=create_completion)))
    )
    monkeypatch.setattr(openai_compatible, "_get_client", AsyncMock(return_value=client))
    monkeypatch.setattr(openai_compatible, "_get_semaphore", AsyncMock(return_value=semaphore))

    now = 0.0

    async def slow_dispatch(_provider, tool_name, _args, _context):
        nonlocal now
        assert tool_name == "transcribe_audio"
        assert not semaphore.locked()
        now += 50
        return "Whisper transcription:\nالسلام عليكم", None

    monkeypatch.setattr(tool_loop, "dispatch_tool", slow_dispatch)

    cfg = ProviderSettings(
        name="test_openai",
        type="openai",
        base_url="https://example.invalid/v1",
        api_key="test-key",
        model="test-model",
    )
    from shin_ai.core.provider_router import call_ai_provider
    from shin_ai.platforms.models import UnifiedChat, UnifiedMessage

    answer, actions = asyncio.run(
        call_ai_provider(
            msg=UnifiedMessage("telegram", 1, UnifiedChat(10, None, "PRIVATE"), None),
            provider_chain=[cfg],
            max_retries=1,
            system_prompt="system",
            prompt="prompt",
            attempt_timeout_seconds=3,
            global_timeout_seconds=5,
            clock=lambda: now,
        )
    )
    assert answer == "Heard it."
    assert actions == []
    assert client.chat.completions.create.await_count == 2

    async def hung_completion(**_kwargs):
        nonlocal now
        now += 4
        await asyncio.Event().wait()

    async def timeout_scenario():
        monkeypatch.setattr(asyncio.get_running_loop(), "time", lambda: now)
        client.chat.completions.create = AsyncMock(side_effect=hung_completion)
        with pytest.raises(TimeoutError):
            await openai_compatible.openai_provider(cfg, "system", "prompt", attempt_timeout_seconds=3)

    asyncio.run(timeout_scenario())
    assert not semaphore.locked()


def test_openai_uses_results_of_last_tool_round_before_answering(monkeypatch):
    from shin_ai.providers import tool_loop

    turns = []
    dispatch = AsyncMock(return_value=("transcript", None))
    monkeypatch.setattr(tool_loop, "dispatch_tool", dispatch)

    async def complete(**kwargs):
        turns.append(len(kwargs["messages"]))
        if "tools" in kwargs:
            calls = [
                SimpleNamespace(id=str(i), function=SimpleNamespace(name="transcribe_audio", arguments="{}"))
                for i in range(2)
            ]
            msg = SimpleNamespace(tool_calls=calls, model_dump=lambda **_: {"role": "assistant"})
        else:
            assert kwargs["messages"][-1]["content"] == "transcript"
            msg = SimpleNamespace(content="all done")
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    result = asyncio.run(
        tool_loop.run_tool_calling_chat(
            provider_name="test",
            create_completion=complete,
            system_prompt="sys",
            prompt="msg",
            model="model",
        )
    )
    assert turns == [2, 5, 8, 11]
    assert dispatch.await_count == 6
    assert result == ("all done", [])


@pytest.mark.asyncio
async def test_openai_native_images_follow_all_tool_results_and_survive_retry(monkeypatch):
    import json

    import httpx
    from openai import AsyncOpenAI

    from shin_ai.core.provider_router import call_ai_provider
    from shin_ai.platforms.models import UnifiedChat, UnifiedMessage
    from shin_ai.providers import openai_compatible
    from shin_ai.settings import ProviderSettings

    provider = ProviderSettings(
        name="vision",
        type="openai",
        model="chat",
        api_key="test",
        base_url="https://example.invalid/v1",
        supports_vision=True,
    )
    platform = SimpleNamespace(supported_moderation_actions=frozenset(), supports_stickers=False)
    msg = UnifiedMessage("telegram", 1, UnifiedChat(10, None, "PRIVATE"), None)
    requests = []

    def respond(request):
        requests.append(json.loads(request.content)["messages"])
        message = {"role": "assistant", "content": "two images"}
        if len(requests) == 1:
            message["tool_calls"] = [
                {
                    "id": key,
                    "type": "function",
                    "function": {
                        "name": "ask_gemini_about_image",
                        "arguments": json.dumps({"question": "What?", "message_id": key}),
                    },
                }
                for key in ("2", "3")
            ]
        elif len(requests) == 2:
            raise httpx.ReadTimeout("transient", request=request)
        return httpx.Response(200, json={"choices": [{"index": 0, "message": message}]})

    async def download(_platform, _msg, key, *, budget):
        return [
            dict(
                bytes=key.encode(),
                mime_type="image/png",
                sender="user",
                position=f"Message ID {key}",
                media_type="photo",
            )
        ]

    loader = AsyncMock(side_effect=download)
    monkeypatch.setattr(chat_tools, "load_chat_images", loader)
    async with AsyncOpenAI(
        api_key="test",
        base_url=provider.base_url,
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    ) as client:
        monkeypatch.setattr(openai_compatible, "_get_client", AsyncMock(return_value=client))
        answer, _ = await call_ai_provider(
            msg=msg,
            platform=platform,
            provider_chain=[provider],
            max_retries=2,
            system_prompt="system",
            prompt="compare",
        )

    assert answer == "two images"
    assert loader.await_count == 2
    assert len(requests[0]) == 2
    assert requests[1] == requests[2]
    first, second, images = requests[1][3:]
    assert [first["tool_call_id"], second["tool_call_id"]] == ["2", "3"]
    assert images["role"] == "user"
    assert [part["image_url"]["url"] for part in images["content"] if part["type"] == "image_url"] == [
        "data:image/png;base64,Mg==",
        "data:image/png;base64,Mw==",
    ]


@pytest.mark.asyncio
async def test_native_vision_mixed_formats_share_one_byte_limit_across_rounds(override_settings):
    from shin_ai.platforms.models import UnifiedChat, UnifiedMedia, UnifiedMessage, UnifiedUser
    from shin_ai.providers.tool_loop import OpenAIConversation, run_tool_calling_chat
    from shin_ai.services import media

    override_settings(media, "runtime", media_max_file_bytes=5, media_max_total_bytes=6)
    platform = SimpleNamespace(
        coordination_scope="discord:test",
        supports_stickers=False,
        supported_moderation_actions=frozenset(),
        uses_integer_message_ids=True,
        download_media=AsyncMock(side_effect=lambda handle, *, max_bytes: handle.id.encode()),
    )
    msg = UnifiedMessage(
        "discord",
        1,
        UnifiedChat(10, None, "GROUP"),
        UnifiedUser(2, "alice", "Alice", False),
        photo=UnifiedMedia("PHOTO", "gif", mime_type="image/gif"),
        extra_photos=[
            UnifiedMedia("PHOTO", "png", mime_type="IMAGE/PNG; charset=utf-8"),
            UnifiedMedia("PHOTO", "jpg", mime_type="image/jpg"),
        ],
    )

    def response(*ids):
        calls = [
            SimpleNamespace(
                id=key,
                function=SimpleNamespace(
                    name="ask_gemini_about_image", arguments='{"question":"what?", "message_id":"1"}'
                ),
            )
            for key in ids
        ]
        message = SimpleNamespace(tool_calls=calls, content="done", model_dump=lambda **_: {})
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    complete = AsyncMock(side_effect=[response("a", "b"), TimeoutError, response("c"), response()])
    conversation = OpenAIConversation()

    async def run():
        return await run_tool_calling_chat(
            provider_name="test",
            model="vision",
            create_completion=complete,
            system_prompt="",
            prompt="compare",
            tool_context=(platform, msg),
            supports_vision=True,
            conversation=conversation,
        )

    with pytest.raises(TimeoutError):
        await run()
    assert await run() == ("done", [])
    parts = [part for m in conversation.messages if m.get("role") == "user" for part in m["content"]]
    assert [part["image_url"]["url"] for part in parts if part["type"] == "image_url"] == [
        "data:image/png;base64,cG5n",
        "data:image/jpeg;base64,anBn",
    ]
    assert "photo from alice, Message ID 1 (2/3)" in parts[0]["text"]
    assert platform.download_media.await_count == 2
    results = [m["content"] for m in conversation.messages if m.get("role") == "tool"]
    assert "unsupported" in results[0].lower()
    assert all("limit" in text.lower() for text in results[1:])


def test_update_memory_schema_converts_cleanly_for_openai_and_gemini() -> None:
    from shin_ai.platforms.models import UnifiedChat, UnifiedMessage, UnifiedUser
    from shin_ai.providers import gemini

    platform = SimpleNamespace(
        supported_moderation_actions=frozenset(),
        supports_stickers=False,
    )
    user = UnifiedUser(42, "sam", "Sam", False)
    msg = UnifiedMessage("telegram", 1, UnifiedChat(-100, "Group", "GROUP"), user)
    anon_msg = UnifiedMessage("telegram", 2, UnifiedChat(-100, "Group", "GROUP"), None)
    self_msg = UnifiedMessage(
        "telegram", 3, UnifiedChat(-100, "Group", "GROUP"), UnifiedUser(1, "bot", "Bot", True)
    )

    assert "update_memory" in _tool_names(chat_tools.tools_for_context((platform, msg)))
    assert "update_memory" not in _tool_names(chat_tools.tools_for_context((platform, anon_msg)))
    assert "update_memory" not in _tool_names(chat_tools.tools_for_context((platform, self_msg)))

    config = gemini._build_gemini_config("system", "gemini-3-flash", (platform, msg))
    decl = next(
        tool.function_declarations[0]
        for tool in config.tools
        if tool.function_declarations[0].name == "update_memory"
    )
    props = decl.parameters.properties
    assert set(props) == {"action", "scope", "key", "value", "category", "confidence", "query"}
    assert props["action"].enum == ["remember", "forget", "list"]
    assert props["scope"].enum == ["user", "chat"]
    assert props["category"].enum == [
        "identity",
        "preference",
        "interest",
        "personality",
        "moment",
        "ongoing",
    ]
    assert props["confidence"].enum == ["explicit", "tentative"]
    assert decl.parameters.required == ["action"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("args", "expected_chat_scope"),
    [
        ({"keywords": "rust"}, ("telegram", -1001)),
        ({"keywords": "rust", "all_chats": True}, None),
        ({"chat_titles": ["Other Group"]}, None),
        ({"platform": "discord", "usernames": ["sam"]}, None),
        ({"platform": "telegram", "usernames": ["sam"]}, ("telegram", -1001)),
    ],
)
async def test_memory_lookup_dispatch_always_passes_viewer_scope(
    monkeypatch, args, expected_chat_scope
) -> None:
    from shin_ai.platforms.models import UnifiedChat, UnifiedMessage, UnifiedUser

    lookup = AsyncMock(return_value='{"results": []}')
    monkeypatch.setattr(chat_tools, "memory_lookup_tool", lookup)
    msg = UnifiedMessage(
        "telegram",
        77,
        UnifiedChat(-1001, "Dev", "GROUP"),
        UnifiedUser(10, "sam", "Sam", False),
    )

    result, action = await chat_tools.dispatch_tool("test", "memory_lookup_tool", args, (object(), msg))
    assert result == '{"results": []}'
    assert action is None
    lookup.assert_awaited_once()
    kwargs = lookup.await_args.kwargs
    assert kwargs["chat_scope"] == expected_chat_scope
    assert kwargs["viewer_scope"] == ("telegram", -1001)
