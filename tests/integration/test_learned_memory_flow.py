"""Exercise learned notes through provider dispatch, delivery, and the next chat turn."""

import asyncio
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from openai.types.chat import ChatCompletionMessage

from shin_ai.core import handler
from shin_ai.core.chat_tools import dispatch_tool
from shin_ai.core.provider_router import call_ai_provider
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

    delayed = await stage(first, "Sammy")
    await commit_memory_updates(second, await stage(second))
    await commit_memory_updates(first, delayed)
    assert await load_learned_memory_context(second) == ""
    await commit_memory_updates(first, await stage(first, "Sami"))
    assert "Sami" in await load_learned_memory_context(second)


async def test_model_can_correct_a_core_name_without_downgrading_it(interaction):
    platform, msg = interaction

    async def edit(value, **options):
        args = dict(action="remember", scope="user", key="name", value=value, **options)
        return await dispatch_tool("test", "update_memory", args, (platform, msg))

    _, name = await edit("Sam", importance="core")
    await commit_memory_updates(msg, [name])
    reason, rejected = await edit("guess", importance="impression")
    assert rejected is None and "core" in reason
    _, correction = await edit("Sami")
    await commit_memory_updates(msg, [correction])
    assert "[core] name: Sami" in await load_learned_memory_context(msg)


async def test_another_speaker_cannot_cancel_a_chat_note_or_claim_its_key(interaction):
    platform, msg = interaction
    alice = replace(msg, chat=UnifiedChat(-1, "Club", "GROUP"))
    bob = replace(alice, from_user=UnifiedUser(75, "bob", "Bob", False))
    args = dict(scope="chat", key="meetup")
    create = dict(args, action="remember", value="Friday")
    forget = dict(args, action="forget")

    _, pending = await dispatch_tool("test", "update_memory", create, (platform, alice))
    _, cancellation = await dispatch_tool("test", "update_memory", forget, (platform, bob))
    if cancellation:
        await commit_memory_updates(bob, [cancellation])
    await commit_memory_updates(alice, [pending])
    assert "Friday" in await load_learned_memory_context(bob)
    for request in (forget, dict(create, value="Monday")):
        _, rejected = await dispatch_tool("test", "update_memory", request, (platform, bob))
        assert rejected is None


async def test_list_finds_notes_in_the_original_language(interaction):
    platform, msg = interaction
    args = dict(action="remember", scope="user", key="practice", value="Übung im Café")
    _, note = await dispatch_tool("test", "update_memory", args, (platform, msg))
    await commit_memory_updates(msg, [note])
    result, _ = await dispatch_tool(
        "test", "update_memory", {"action": "list", "query": "üBUNG"}, interaction
    )
    assert "practice" in result


async def test_speaker_impressions_cannot_crowd_out_core_chat_memories(interaction):
    platform, msg = interaction
    group = replace(msg, chat=UnifiedChat(-1, "Club", "GROUP"))
    for scope, weight, count in (("user", "impression", 32), ("chat", "core", 3)):
        for start in range(0, count, 8):
            pending = []
            for i in range(start, min(start + 8, count)):
                args = dict(
                    action="remember", scope=scope, importance=weight, key=f"{scope}_{i}", value="x" * 230
                )
                _, note = await dispatch_tool("test", "update_memory", args, (platform, group))
                pending.append(note)
            await commit_memory_updates(group, pending)
    context = await load_learned_memory_context(group)
    listed, _ = await dispatch_tool("test", "update_memory", {"action": "list"}, (platform, group))
    for key in ("chat_0", "chat_1", "chat_2"):
        assert key in context and key in listed


@pytest.mark.parametrize(
    ("newer_action", "expected_fragment"),
    [
        ({"action": "forget", "scope": "user", "key": "nickname"}, ""),
        (
            {"action": "remember", "scope": "user", "key": "nickname", "value": "Sami"},
            "nickname: Sami",
        ),
    ],
)
async def test_stale_group_a_invocation_after_retry_cannot_clobber_group_b_forget_or_correction(
    interaction, monkeypatch, newer_action, expected_fragment
):
    platform, msg = interaction
    group_a = replace(msg, id=101, chat=UnifiedChat(-10, "Group A", "GROUP"))
    group_b = replace(msg, id=102, chat=UnifiedChat(-20, "Group B", "GROUP"))
    monkeypatch.setattr(handler, "check_group_rate_limit_shared", AsyncMock(return_value=True))

    group_a_started = asyncio.Event()
    group_b_committed = asyncio.Event()
    group_a_timestamps: list[int] = []

    async def provider_for(*, msg, system_prompt, prompt, platform=None, **_kwargs):
        if msg.chat.id == group_a.chat.id:

            async def execute(provider, current_msg, *_args, **_kw):
                if provider.name == "primary":
                    group_a_started.set()
                    await group_b_committed.wait()
                    _, staged = await dispatch_tool(
                        provider.name,
                        "update_memory",
                        {"action": "remember", "scope": "user", "key": "nickname", "value": "Attempt1"},
                        (platform, current_msg),
                    )
                    assert staged
                    group_a_timestamps.append(staged["staged_at"])
                    raise RuntimeError("transient provider failure")
                _, staged = await dispatch_tool(
                    provider.name,
                    "update_memory",
                    {"action": "remember", "scope": "user", "key": "nickname", "value": "StaleSammy"},
                    (platform, current_msg),
                )
                assert staged
                group_a_timestamps.append(staged["staged_at"])
                return "Got it!", [staged]

            return await call_ai_provider(
                msg=msg,
                system_prompt=system_prompt,
                prompt=prompt,
                platform=platform,
                provider_chain=[
                    SimpleNamespace(name="primary", type="openai"),
                    SimpleNamespace(name="fallback", type="openai"),
                ],
                executor=execute,
                max_retries=1,
            )

        _, newer = await dispatch_tool("fast", "update_memory", newer_action, (platform, msg))
        assert newer
        return "Done!", [newer]

    monkeypatch.setattr(handler, "call_ai_provider", provider_for)

    task_a = asyncio.create_task(handler._run_interaction(platform, group_a))
    await group_a_started.wait()

    # Group B starts after Group A snapshotted, invokes update_memory, and commits first.
    assert await handler._run_interaction(platform, group_b) == ("delivered", None)
    group_b_committed.set()

    # Group A now invokes remember on both primary and fallback AFTER Group B committed.
    assert await task_a == ("delivered", None)
    assert len(group_a_timestamps) == 2
    assert group_a_timestamps[0] == group_a_timestamps[1]

    context = await load_learned_memory_context(group_b)
    assert "StaleSammy" not in context
    if expected_fragment:
        assert expected_fragment in context
    else:
        assert context == ""
