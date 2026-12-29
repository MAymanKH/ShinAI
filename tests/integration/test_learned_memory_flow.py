"""Exercise learned notes through provider dispatch, delivery, and the next chat turn."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from openai.types.chat import ChatCompletionMessage

from shin_ai.core import handler
from shin_ai.core.chat_tools import dispatch_tool
from shin_ai.core.request_context import InteractionHistory
from shin_ai.platforms.models import UnifiedChat, UnifiedMessage, UnifiedUser
from shin_ai.providers import gemini, tool_loop
from shin_ai.services.memory_admin import backup
from shin_ai.utils import db
from shin_ai.utils.learned_memory import commit_memory_updates, load_learned_memory_context

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.fixture
def interaction(monkeypatch):
    platform = SimpleNamespace(
        platform_name="telegram",
        coordination_scope="test",
        uses_integer_message_ids=True,
        supports_stickers=False,
        supported_moderation_actions=set(),
        react=AsyncMock(),
    )
    msg = UnifiedMessage(
        "telegram",
        10,
        UnifiedChat(42, None, "PRIVATE"),
        UnifiedUser(42, "old_name", "Alex", False),
        text="Call me Sam",
    )
    history = InteractionHistory("telegram", "42", "test", None)
    monkeypatch.setattr(handler, "acquire_interaction_history", AsyncMock(return_value=history))
    monkeypatch.setattr(handler, "check_rate_limit_shared", AsyncMock(return_value=True))
    monkeypatch.setattr(handler, "start_typing", AsyncMock())
    monkeypatch.setattr(handler, "stop_typing", AsyncMock())
    monkeypatch.setattr(handler, "execute_text_messages", AsyncMock(return_value=["Sure!"]))
    return platform, msg


async def test_name_survives_a_handle_change_and_backup_without_indexing_notes(
    interaction, monkeypatch, memory_archive, tmp_path, override_settings
):
    platform, msg = interaction
    call = {
        "id": "1",
        "type": "function",
        "function": {
            "name": "update_memory",
            "arguments": '{"action":"remember","key":"preferred_name","scope":"user","value":"Sam","importance":"core"}',
        },
    }

    def reply(content, calls=None):
        message = ChatCompletionMessage(role="assistant", content=content, tool_calls=calls)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    generate = AsyncMock(side_effect=[reply(None, [call]), reply("Sure!"), reply("[SKIP]")])

    async def provider(*, system_prompt, prompt, **kwargs):
        return await tool_loop.run_tool_calling_chat(
            provider_name="test",
            create_completion=generate,
            system_prompt=system_prompt,
            prompt=prompt,
            model="test",
            tool_context=(platform, msg),
        )

    monkeypatch.setattr(handler, "call_ai_provider", provider)
    assert await handler._run_interaction(platform, msg) == ("delivered", None)
    assert memory_archive.status() == {"total": 1, "pending": 1, "vectors": 0}
    copy = tmp_path / "backup.sqlite3"
    backup(memory_archive, copy)
    override_settings(db, "memory", database_path=copy)
    msg.id, msg.text, msg.from_user.username = 11, "See you tomorrow", "new_name"
    assert await handler._run_interaction(platform, msg) == ("skipped", "model_skipped")
    prompt = generate.await_args.kwargs["messages"][1]["content"]
    assert "Sam" in prompt.split("<context>")[1] and "new_name" in prompt


@pytest.mark.parametrize(
    ("answer", "delivered", "reaction", "saved"),
    [
        ("[SKIP]", [], False, False),
        ("Okay", [], False, False),
        ("A---B", ["A"], False, False),
        ("[SKIP]", [], True, True),
    ],
)
async def test_only_successful_delivery_commits_notes(
    interaction, monkeypatch, answer, delivered, reaction, saved
):
    platform, msg = interaction
    call = SimpleNamespace(
        name="update_memory",
        args=dict(action="remember", scope="user", key="name", value="Sam", importance="core"),
    )
    _, note = await gemini._dispatch_gemini_tool(call, interaction)
    assert note
    actions = [note]
    if reaction:
        actions.append({"type": "reaction", "emoji": "👍"})
    monkeypatch.setattr(handler, "call_ai_provider", AsyncMock(return_value=(answer, actions)))
    handler.execute_text_messages.return_value = delivered
    await handler._run_interaction(platform, msg)
    assert ("Sam" in await load_learned_memory_context(msg)) is saved


async def test_broken_archive_does_not_break_delivery(interaction, monkeypatch, memory_archive, caplog):
    def broken_connect():
        raise OSError("private note content")

    monkeypatch.setattr(memory_archive, "connect", broken_connect)
    monkeypatch.setattr(
        handler, "call_ai_provider", AsyncMock(return_value=("Sure!", [{"type": "memory_update"}]))
    )
    assert await handler._run_interaction(*interaction) == ("delivered", None)
    assert "private note content" not in caplog.text


async def test_late_delivery_in_another_group_cannot_restore_a_forgotten_note(interaction):
    platform, msg = interaction
    first = replace(msg, chat=UnifiedChat(-1, "Club", "GROUP"))
    second = replace(msg, chat=UnifiedChat(-2, "Cafe", "GROUP"))

    async def stage(message, value=None):
        args = {"scope": "user", "key": "nickname", "action": "forget"}
        if value:
            args.update(action="remember", value=value)
        _, pending = await dispatch_tool("test", "update_memory", args, (platform, message))
        assert pending
        return [pending]

    await commit_memory_updates(first, await stage(first, "Sam"))
    delayed = await stage(first, "Sammy")
    await commit_memory_updates(second, await stage(second))
    await commit_memory_updates(first, delayed)
    assert await load_learned_memory_context(second) == ""
    await commit_memory_updates(first, await stage(first, "Sami"))
    assert "Sami" in await load_learned_memory_context(second)
