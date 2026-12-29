"""Integration tests for end-to-end evolving memory across turns, providers, and failures."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from shin_ai.core import handler
from shin_ai.core.action_executor import ActionExecutionResult
from shin_ai.core.provider_router import call_ai_provider
from shin_ai.core.request_context import InteractionHistory
from shin_ai.platforms.models import UnifiedChat, UnifiedMessage, UnifiedUser
from shin_ai.providers import gemini, tool_loop
from shin_ai.settings import ProviderSettings
from shin_ai.utils import db as db_module
from shin_ai.utils.db import MemoryArchive
from shin_ai.utils.learned_memory import load_scoped_notes_sync


class _Platform:
    platform_name = "telegram"
    coordination_scope = "telegram:learned-test"
    persists_chat_history = True
    uses_integer_message_ids = True
    supports_stickers = True
    supports_member_restrictions = True
    supported_moderation_actions = frozenset({"kick"})
    supported_group_actions = frozenset()

    async def fetch_interaction_history(self, _message, *, limit: int = 100):
        _ = limit
        return None


def _msg(
    *,
    msg_id: int = 10,
    chat_id: int = -1001,
    chat_type: str = "GROUP",
    chat_title: str = "Dev Club",
    user_id: int = 42,
    username: str = "alice_v1",
    first_name: str = "Alice",
    text: str = "Call me Sam",
) -> UnifiedMessage:
    return UnifiedMessage(
        platform="telegram",
        id=msg_id,
        chat=UnifiedChat(id=chat_id, title=chat_title, type=chat_type),
        from_user=UnifiedUser(id=user_id, username=username, first_name=first_name, is_self=False),
        text=text,
        mentioned=True,
        date=1_798_500_000.0 + msg_id,
    )


def _patch_handler_io(monkeypatch, *, send_result=None, actions_result=None):
    monkeypatch.setattr(handler, "check_rate_limit_shared", AsyncMock(return_value=True))
    monkeypatch.setattr(handler, "check_group_rate_limit_shared", AsyncMock(return_value=True))
    monkeypatch.setattr(
        handler,
        "_resolve_reply_chain_safe",
        AsyncMock(return_value=handler.ReplyChainResult([], set(), 0)),
    )
    monkeypatch.setattr(handler, "start_typing", AsyncMock(return_value="typing"))
    monkeypatch.setattr(handler, "stop_typing", AsyncMock())
    monkeypatch.setattr(handler, "save_interaction_memory", AsyncMock())
    if send_result is not None:
        monkeypatch.setattr(handler, "execute_text_messages", AsyncMock(return_value=send_result))
    if actions_result is not None:
        monkeypatch.setattr(handler, "execute_pending_actions", AsyncMock(return_value=actions_result))


def _fake_history(msg: UnifiedMessage) -> InteractionHistory:
    return InteractionHistory(
        platform=msg.platform,
        chat_id=str(msg.chat.id),
        coordination_scope=_Platform.coordination_scope,
        thread_id=None,
        entries=[],
        messages_by_id={str(msg.id): msg},
        deleted_ids=frozenset(),
        extra_entries_by_id={},
        source="sqlite",
    )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_openai_tool_loop_commits_on_delivery_and_surfaces_after_handle_change_and_restart(
    monkeypatch, memory_archive
) -> None:
    platform = _Platform()
    turn1 = _msg(msg_id=10, username="alice_old", first_name="Alice", text="Call me Sam, I love Rust")
    turn2 = _msg(msg_id=20, username="alice_new", first_name="TotallyNew", text="Hey what's up?")

    _patch_handler_io(
        monkeypatch,
        send_result=["Got it, Sam!"],
        actions_result=ActionExecutionResult([], []),
    )

    # Turn 1 runs through the real OpenAI tool loop to stage update_memory.
    tool_calls_turn1 = [
        SimpleNamespace(
            id="call-1",
            function=SimpleNamespace(
                name="update_memory",
                arguments=json.dumps(
                    {
                        "action": "remember",
                        "scope": "user",
                        "key": "preferred_name",
                        "value": "Sam",
                        "category": "identity",
                        "confidence": "explicit",
                    }
                ),
            ),
        ),
        SimpleNamespace(
            id="call-2",
            function=SimpleNamespace(
                name="update_memory",
                arguments=json.dumps(
                    {
                        "action": "remember",
                        "scope": "chat",
                        "key": "ongoing_rust",
                        "value": "Group is discussing a Rust rewrite",
                        "category": "ongoing",
                    }
                ),
            ),
        ),
    ]
    openai_responses = iter(
        [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=None,
                            tool_calls=tool_calls_turn1,
                            model_dump=lambda **_kw: {"role": "assistant", "tool_calls": []},
                        )
                    )
                ],
                usage=None,
            ),
            SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Got it, Sam!", tool_calls=None))],
                usage=None,
            ),
        ]
    )
    tool_messages_seen: list[dict] = []

    async def fake_completion(**kwargs):
        tool_messages_seen.extend(m for m in kwargs["messages"] if m.get("role") == "tool")
        return next(openai_responses)

    async def turn1_provider(*, msg, system_prompt, prompt, platform=None, **_kwargs):
        return await tool_loop.run_tool_calling_chat(
            provider_name="openai_test",
            create_completion=fake_completion,
            system_prompt=system_prompt,
            prompt=prompt,
            model="test-model",
            tool_context=(platform, msg),
        )

    monkeypatch.setattr(handler, "acquire_interaction_history", AsyncMock(return_value=_fake_history(turn1)))
    monkeypatch.setattr(handler, "call_ai_provider", turn1_provider)

    outcome1 = await handler._run_interaction(platform, turn1)
    assert outcome1 == ("delivered", None)
    # update_memory results must not append the side-effect POST_ACTION_TOOL_REMINDER.
    assert tool_messages_seen
    assert all("[ACTION QUEUED]" not in m["content"] for m in tool_messages_seen)

    # Simulate process restart by clearing the archive cache.
    db_module._archive.cache_clear()
    restarted_archive = MemoryArchive(memory_archive.path, memory_archive.model)
    assert [n.value for n in load_scoped_notes_sync(turn2, archive=restarted_archive)[0]] == ["Sam"]

    # Turn 2 with a changed username and display name receives the learned notes in <context>.
    captured_prompts: list[str] = []

    async def turn2_provider(*, prompt, **_kwargs):
        captured_prompts.append(prompt)
        return "Hey Sam!", []

    monkeypatch.setattr(handler, "acquire_interaction_history", AsyncMock(return_value=_fake_history(turn2)))
    monkeypatch.setattr(handler, "call_ai_provider", turn2_provider)
    monkeypatch.setattr(handler, "execute_text_messages", AsyncMock(return_value=["Hey Sam!"]))

    outcome2 = await handler._run_interaction(platform, turn2)
    assert outcome2 == ("delivered", None)
    assert len(captured_prompts) == 1
    assert "preferred_name: Sam" in captured_prompts[0]
    assert "ongoing_rust: Group is discussing a Rust rewrite" in captured_prompts[0]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_memory_writes_commit_only_on_delivery_and_discard_on_skip_failure_or_fallback(
    monkeypatch, memory_archive
) -> None:
    platform = _Platform()
    msg = _msg(msg_id=30, text="Remember I like Go")
    staged = {
        "type": "memory_update",
        "action": "remember",
        "scope": "user",
        "key": "fav_lang",
        "value": "Go",
        "category": "interest",
        "confidence": "explicit",
    }

    _patch_handler_io(monkeypatch)
    monkeypatch.setattr(handler, "acquire_interaction_history", AsyncMock(return_value=_fake_history(msg)))

    # 1. Model outputs [SKIP] with no visible platform action -> NOT committed.
    monkeypatch.setattr(handler, "call_ai_provider", AsyncMock(return_value=("[SKIP]", [staged])))
    monkeypatch.setattr(
        handler, "execute_pending_actions", AsyncMock(return_value=ActionExecutionResult([], []))
    )
    monkeypatch.setattr(handler, "execute_text_messages", AsyncMock(return_value=[]))
    assert await handler._run_interaction(platform, msg) == ("skipped", "model_skipped")
    assert load_scoped_notes_sync(msg, archive=memory_archive) == ([], [])

    # 2. Text delivery fails (returns []) -> NOT committed.
    monkeypatch.setattr(handler, "call_ai_provider", AsyncMock(return_value=("Sure thing!", [staged])))
    assert await handler._run_interaction(platform, msg) == ("failed", "delivery_failed")
    assert load_scoped_notes_sync(msg, archive=memory_archive) == ([], [])

    # 3. Provider 1 stages memory_update then fails; Provider 2 succeeds cleanly -> Provider 1 write discarded.
    p1 = ProviderSettings(
        name="primary", type="openai", base_url="https://a.invalid", api_key="k", model="m1"
    )
    p2 = ProviderSettings(
        name="fallback", type="openai", base_url="https://b.invalid", api_key="k", model="m2"
    )

    async def flaky_exec(provider, *_args, **_kwargs):
        if provider.name == "primary":
            return "", [staged]
        return "Hello from fallback", []

    answer, pending = await call_ai_provider(
        msg=msg,
        system_prompt="sys",
        prompt="hi",
        platform=platform,
        provider_chain=[p1, p2],
        executor=flaky_exec,
        max_retries=1,
    )
    assert answer == "Hello from fallback"
    assert pending == []

    # 4. Reaction-only delivery ([SKIP] text + completed reaction) -> DOES commit!
    reaction = {"type": "reaction", "emoji": "👍"}
    monkeypatch.setattr(handler, "call_ai_provider", AsyncMock(return_value=("[SKIP]", [reaction, staged])))
    exec_actions = AsyncMock(return_value=ActionExecutionResult([], [reaction]))
    monkeypatch.setattr(handler, "execute_pending_actions", exec_actions)
    assert await handler._run_interaction(platform, msg) == ("delivered", None)
    # Only platform actions are handed to execute_pending_actions.
    assert exec_actions.await_args.kwargs["pending_actions"] == [reaction]
    assert [n.value for n in load_scoped_notes_sync(msg, archive=memory_archive)[0]] == ["Go"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_dm_memory_stays_private_in_group_and_gemini_dispatch_matches_openai(
    monkeypatch, memory_archive
) -> None:
    platform = _Platform()
    dm_msg = _msg(msg_id=50, chat_id=42, chat_type="PRIVATE", chat_title="DM", user_id=42, text="Secret")
    group_msg = _msg(msg_id=51, chat_id=-1001, chat_type="GROUP", chat_title="Public", user_id=42, text="Hi")

    # Stage through Gemini's dispatcher helper directly to verify provider parity.
    fn_call = SimpleNamespace(
        name="update_memory",
        args={
            "action": "remember",
            "scope": "user",
            "key": "dm_note",
            "value": "Only for DM",
            "category": "ongoing",
        },
    )
    tool_result, staged = await gemini._dispatch_gemini_tool(fn_call, (platform, dm_msg))
    assert json.loads(tool_result)["status"] == "staged"
    assert staged is not None and staged["type"] == "memory_update"

    _patch_handler_io(
        monkeypatch,
        send_result=["Got it privately"],
        actions_result=ActionExecutionResult([], []),
    )
    monkeypatch.setattr(handler, "acquire_interaction_history", AsyncMock(return_value=_fake_history(dm_msg)))
    monkeypatch.setattr(handler, "call_ai_provider", AsyncMock(return_value=("Got it privately", [staged])))
    assert await handler._run_interaction(platform, dm_msg) == ("delivered", None)

    # Group turn by the same user must NOT see the DM note in its prompt.
    captured_group: list[str] = []

    async def group_provider(*, prompt, **_kwargs):
        captured_group.append(prompt)
        return "Hey!", []

    monkeypatch.setattr(
        handler, "acquire_interaction_history", AsyncMock(return_value=_fake_history(group_msg))
    )
    monkeypatch.setattr(handler, "call_ai_provider", group_provider)
    monkeypatch.setattr(handler, "execute_text_messages", AsyncMock(return_value=["Hey!"]))
    assert await handler._run_interaction(platform, group_msg) == ("delivered", None)
    assert "Only for DM" not in captured_group[0]
    assert "dm_note" not in captured_group[0]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_storage_errors_degrade_gracefully_without_breaking_delivery(monkeypatch) -> None:
    platform = _Platform()
    msg = _msg(msg_id=60, text="Hello")
    staged = {
        "type": "memory_update",
        "action": "remember",
        "scope": "user",
        "key": "k",
        "value": "v",
        "category": "interest",
        "confidence": "explicit",
    }

    _patch_handler_io(
        monkeypatch,
        send_result=["Still works!"],
        actions_result=ActionExecutionResult([], []),
    )
    monkeypatch.setattr(handler, "acquire_interaction_history", AsyncMock(return_value=_fake_history(msg)))
    monkeypatch.setattr(handler, "call_ai_provider", AsyncMock(return_value=("Still works!", [staged])))

    def broken_connect():
        raise sqlite3.OperationalError("database is locked")

    import sqlite3

    monkeypatch.setattr(db_module.get_archive(), "connect", broken_connect)

    outcome = await handler._run_interaction(platform, msg)
    assert outcome == ("delivered", None)
