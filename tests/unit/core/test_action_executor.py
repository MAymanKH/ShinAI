import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from shin_ai.core.action_executor import (
    execute_pending_actions,
    execute_text_messages,
    save_interaction_memory,
)
from shin_ai.platforms.models import UnifiedChat, UnifiedMessage, UnifiedUser


def run(coro):
    return asyncio.run(coro)


def _message() -> UnifiedMessage:
    return UnifiedMessage(
        platform="telegram",
        id=10,
        chat=UnifiedChat(id=20, title="Test", type="GROUP"),
        from_user=UnifiedUser(id=30, username="user", first_name="User", is_self=False),
        text="hello",
    )


class _Platform:
    platform_name = "telegram"
    supports_stickers = True

    def __init__(self, *, fail_reaction: bool = False) -> None:
        self.fail_reaction = fail_reaction

    async def react(self, _chat_id, _message_id, _emoji) -> None:
        if self.fail_reaction:
            raise RuntimeError("reaction failed")


def test_action_result_contains_only_completed_actions() -> None:
    async def scenario() -> None:
        action = {"type": "reaction", "emoji": "👍"}
        succeeded = await execute_pending_actions(_Platform(), _message(), [action], 10)
        failed = await execute_pending_actions(
            _Platform(fail_reaction=True),
            _message(),
            [action],
            10,
        )

        assert succeeded.completed_actions == [action]
        assert failed.completed_actions == []

    run(scenario())


def test_interaction_memory_combines_text_and_actions_once() -> None:
    async def scenario() -> None:
        saved: list[dict] = []

        async def save(**kwargs) -> None:
            saved.append(kwargs)

        await save_interaction_memory(
            platform="telegram",
            msg=_message(),
            messages=["sent text"],
            completed_actions=[{"type": "reaction", "emoji": "👍"}],
            original_prompt="hello",
            reply_text="",
            memory_saver=save,
            trigger="mention",
        )

        assert len(saved) == 1
        assert saved[0]["response"] == "sent text [Reacted: 👍]"
        assert saved[0]["trigger"] == "mention"
        assert saved[0]["deliveries"] == "reaction,text"

    run(scenario())


def test_interaction_memory_skips_when_nothing_was_delivered() -> None:
    async def scenario() -> None:
        calls = 0

        async def save(**_kwargs) -> None:
            nonlocal calls
            calls += 1

        await save_interaction_memory(
            platform="telegram",
            msg=_message(),
            messages=[],
            completed_actions=[],
            original_prompt="hello",
            reply_text="",
            memory_saver=save,
        )
        assert calls == 0

    run(scenario())


def test_unicode_superscript_message_ids_never_raise_value_error() -> None:
    class _StrictIntPlatform:
        platform_name = "telegram"
        supports_stickers = True
        sticker_id_prefix = ""
        uses_integer_message_ids = True
        prefers_native_reply = False
        coordination_scope = "telegram:test"

        async def react(self, _chat_id, message_id, _emoji) -> None:
            int(message_id)

        async def send_sticker(self, _chat_id, _sticker_id, reply_to_id) -> int:
            assert reply_to_id is None
            return 0

        async def send_message_with_target(self, _chat_id, _text, reply_to_id) -> tuple[int, None]:
            assert reply_to_id is None
            return 0, None

    async def scenario() -> None:
        platform = _StrictIntPlatform()
        msg = _message()
        result = await execute_pending_actions(
            platform,
            msg,
            [
                {"type": "reaction", "emoji": "👍", "message_id": "²"},
                {"type": "sticker", "sticker_id": "stk1", "reply_to_message_id": "²"},
            ],
            10,
        )
        assert result.completed_actions == []
        sent = await execute_text_messages(platform, msg, [("hi", "²")], 10)
        assert sent == []

    run(scenario())


@pytest.mark.asyncio
async def test_moderation_rejects_unverified_targets_without_redirecting_to_sender_or_reply():
    trigger = _message()
    trigger.chat.thread_id = 10
    user = UnifiedUser(20, "other", "Other", False)
    trigger.reply_to_message = UnifiedMessage("telegram", 19, trigger.chat, user)
    other_topic = UnifiedChat(20, "Test", "GROUP", thread_id=11)
    platform = SimpleNamespace(
        platform_name="telegram",
        get_message=AsyncMock(),
        get_user_by_username=AsyncMock(return_value=None),
        get_chat_member_status=AsyncMock(return_value="MEMBER"),
        kick_chat_member=AsyncMock(),
    )
    action = {"type": "moderation", "action": "kick", "target_message_id": "40"}
    for invalid in (
        UnifiedMessage("telegram", 40, other_topic, user),
        UnifiedMessage("telegram", 41, trigger.chat, user),
        UnifiedMessage("telegram", 40, trigger.chat, UnifiedUser(1, "bot", "Bot", True)),
        None,
    ):
        platform.get_message.return_value = invalid
        result = await execute_pending_actions(platform, trigger, [action], trigger.id)
        assert result.errors and not result.completed_actions
    missing_user = {"type": "moderation", "action": "kick", "target_username": "missing_user"}
    for invalid_action in (
        missing_user,
        {**action, "target_username": "other"},
        {"type": "moderation", "action": "add"},
    ):
        result = await execute_pending_actions(platform, trigger, [invalid_action], trigger.id)
        assert result.errors and not result.completed_actions
    platform.get_chat_member_status.assert_not_awaited()
    platform.kick_chat_member.assert_not_awaited()

    platform.get_message.return_value = UnifiedMessage("telegram", 40, trigger.chat, user)
    platform.get_chat_member_status.return_value = "Unknown"
    result = await execute_pending_actions(platform, trigger, [action], trigger.id)
    assert result.errors and not result.completed_actions
    platform.kick_chat_member.assert_not_awaited()

    platform.get_chat_member_status.return_value = "MEMBER"
    result = await execute_pending_actions(platform, trigger, [action], trigger.id)
    assert result.completed_actions == [action]
    platform.kick_chat_member.assert_awaited_once_with(trigger.chat.id, user.id)


@pytest.mark.asyncio
@pytest.mark.parametrize(("numeric", "expected"), [(False, "00123"), (True, 123)])
async def test_reaction_and_sticker_targets_follow_adapter_id_type(numeric, expected):
    platform = SimpleNamespace(
        uses_integer_message_ids=numeric,
        supports_stickers=True,
        sticker_id_prefix="",
        react=AsyncMock(),
        send_sticker=AsyncMock(return_value=None),
    )
    actions = [
        {"type": "reaction", "emoji": "👍", "message_id": "00123"},
        {"type": "sticker", "sticker_id": "abc", "reply_to_message_id": "00123"},
    ]
    await execute_pending_actions(platform, _message(), actions, 10)
    platform.react.assert_awaited_once_with(20, expected, "👍")
    platform.send_sticker.assert_awaited_once_with(20, "abc", expected)


@pytest.mark.asyncio
async def test_interrupted_multipart_reply_reanchors_followup_part(monkeypatch) -> None:
    from shin_ai.core import action_executor
    from shin_ai.handlers.common import should_respond_to_message

    sent_calls: list[tuple[str, str | int | None, bool]] = []
    chat = UnifiedChat(id="120363408334284615@g.us", title="Homelab", type="GROUP")
    user = UnifiedUser(id="167778770284796@lid", username="user", first_name="User", is_self=False)
    trigger = UnifiedMessage("whatsapp", "AC281E68", chat, user, text="الريكورد ده")
    interrupter = UnifiedMessage("whatsapp", "AC828B45", chat, user, text="وده", mentioned=True)

    class _MultipartPlatform:
        platform_name = "whatsapp"
        coordination_scope = "whatsapp:test"
        uses_integer_message_ids = False
        prefers_native_reply = True
        persists_chat_history = False

        async def send_chat_action(self, _chat_id, _action) -> None:
            return None

        async def reply_to_message(self, message, text) -> str:
            sent_calls.append((text, message.id, True))
            return f"SENT-{len(sent_calls)}"

        async def send_message_with_target(self, _chat_id, text, reply_to_id):
            sent_calls.append((text, reply_to_id, False))
            return f"SENT-{len(sent_calls)}", reply_to_id

    platform = _MultipartPlatform()
    monkeypatch.setattr(action_executor, "save_reply", AsyncMock())
    monkeypatch.setattr(action_executor, "_human_inter_message_delay", lambda _: 0.01)

    original_sleep = asyncio.sleep

    async def interrupting_sleep(delay: float) -> None:
        # Simulate the user sending a new message while part 2/2 is waiting to send.
        await should_respond_to_message(interrupter, coordination_scope=platform.coordination_scope)
        await original_sleep(0)

    monkeypatch.setattr(action_executor.asyncio, "sleep", interrupting_sleep)

    sent = await execute_text_messages(
        platform,
        trigger,
        [("part 1", "AC281E68"), ("part 2", None)],
        trigger.id,
    )
    assert sent == ["part 1", "part 2"]
    assert sent_calls == [
        ("part 1", "AC281E68", False),
        ("part 2", "AC281E68", True),
    ]


@pytest.mark.asyncio
async def test_uninterrupted_or_other_chat_activity_keeps_followup_unquoted(monkeypatch) -> None:
    from shin_ai.core import action_executor
    from shin_ai.handlers.common import should_respond_to_message

    sent_calls: list[tuple[str, str | int | None, bool]] = []
    chat = UnifiedChat(id="120363408334284615@g.us", title="Homelab", type="GROUP")
    other_chat = UnifiedChat(id="120363043003259485@g.us", title="Other", type="GROUP")
    user = UnifiedUser(id="167778770284796@lid", username="user", first_name="User", is_self=False)
    trigger = UnifiedMessage("whatsapp", "AC281E68", chat, user, text="الريكورد ده")
    other_msg = UnifiedMessage("whatsapp", "OTHER-1", other_chat, user, text="hello elsewhere")

    class _MultipartPlatform:
        platform_name = "whatsapp"
        coordination_scope = "whatsapp:test"
        uses_integer_message_ids = False
        prefers_native_reply = True
        persists_chat_history = False

        async def send_chat_action(self, _chat_id, _action) -> None:
            return None

        async def reply_to_message(self, message, text) -> str:
            sent_calls.append((text, message.id, True))
            return f"SENT-{len(sent_calls)}"

        async def send_message_with_target(self, _chat_id, text, reply_to_id):
            sent_calls.append((text, reply_to_id, False))
            return f"SENT-{len(sent_calls)}", reply_to_id

    platform = _MultipartPlatform()
    monkeypatch.setattr(action_executor, "save_reply", AsyncMock())
    monkeypatch.setattr(action_executor, "_human_inter_message_delay", lambda _: 0.01)

    original_sleep = asyncio.sleep

    async def other_chat_sleep(_delay: float) -> None:
        await should_respond_to_message(other_msg, coordination_scope=platform.coordination_scope)
        await original_sleep(0)

    monkeypatch.setattr(action_executor.asyncio, "sleep", other_chat_sleep)

    sent = await execute_text_messages(
        platform,
        trigger,
        [("part 1", None), ("part 2", None)],
        trigger.id,
    )
    assert sent == ["part 1", "part 2"]
    assert sent_calls == [
        ("part 1", "AC281E68", True),
        ("part 2", None, False),
    ]
