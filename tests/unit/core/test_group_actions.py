import asyncio
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from shin_ai.core.action_executor import execute_pending_actions
from shin_ai.core.chat_tools import dispatch_tool, tools_for_context
from shin_ai.platforms.discord import DiscordPlatform
from shin_ai.platforms.models import UnifiedChat, UnifiedMessage, UnifiedUser
from shin_ai.platforms.telegram import TelegramPlatform
from shin_ai.platforms.whatsapp import WhatsAppPlatform


def _message(*, chat_type="GROUP", mentioned=True, text="@shin rename the group to New Title"):
    return UnifiedMessage(
        "telegram",
        2,
        UnifiedChat(10, "group", chat_type),
        UnifiedUser(40, "user", "User", False),
        text=text,
        mentioned=mentioned,
        reply_to_message_id=1,
    )


@pytest.mark.parametrize(
    ("platform", "tools"),
    [
        (TelegramPlatform, {"rename_group"}),
        (DiscordPlatform, {"rename_group"}),
        (WhatsAppPlatform, {"rename_group"}),
    ],
)
def test_group_tool_declarations_match_adapter_capabilities(platform, tools):
    adapter = platform.__new__(platform)
    for msg, expected in [
        (_message(), tools),
        (_message(mentioned=False), set()),
        (_message(chat_type="PRIVATE"), set()),
    ]:
        names = {schema["function"]["name"] for schema in tools_for_context((adapter, msg))}
        assert names.intersection({"pin_group_message", "unpin_group_message", "rename_group"}) == expected


@pytest.mark.parametrize(
    ("role", "allowed"), [("OWNER", True), ("ADMINISTRATOR", True), ("MEMBER", False), ("Unknown", False)]
)
def test_pin_runs_only_after_generation_and_requester_authorization(role, allowed):
    async def run():
        platform = SimpleNamespace(
            supported_group_actions={"pin_group_message"},
            uses_integer_message_ids=True,
            get_chat_member_status=AsyncMock(return_value=role),
            set_message_pinned=AsyncMock(),
        )
        msg = _message(text="@shin pin")
        result, action = await dispatch_tool("Gemini", "pin_group_message", {}, (platform, msg))
        assert "queued" in result
        platform.set_message_pinned.assert_not_awaited()

        executed = await execute_pending_actions(platform, msg, [action], msg.id)
        platform.get_chat_member_status.assert_awaited_once_with(msg.chat.id, msg.from_user.id)
        if allowed:
            platform.set_message_pinned.assert_awaited_once_with(msg.chat.id, 1, pinned=True)
            assert executed.completed_actions == [action]
            assert executed.errors == []
        else:
            platform.set_message_pinned.assert_not_awaited()
            assert executed.completed_actions == []
            assert "administrator" in executed.errors[0]

    asyncio.run(run())


def test_rename_validates_title_and_executes_through_telegram_adapter():
    async def run():
        client = SimpleNamespace(set_chat_title=AsyncMock(return_value=True))
        platform = TelegramPlatform(client)
        platform.get_chat_member_status = AsyncMock(return_value="ADMINISTRATOR")
        msg = _message()

        _, invalid = await dispatch_tool("Gemini", "rename_group", {"title": "Other"}, (platform, msg))
        assert invalid is None
        _, action = await dispatch_tool("Gemini", "rename_group", {"title": "New Title"}, (platform, msg))
        assert action is not None
        executed = await execute_pending_actions(platform, msg, [action], msg.id)

        assert executed.completed_actions == [action]
        client.set_chat_title.assert_awaited_once_with(10, "New Title")

    asyncio.run(run())


def test_whatsapp_rename_propagates_platform_error(monkeypatch):
    async def run():
        platform = WhatsAppPlatform.__new__(WhatsAppPlatform)
        platform.client = SimpleNamespace(set_group_name=object())
        monkeypatch.setattr(platform, "_run_sync", AsyncMock(return_value="no permission"))
        with pytest.raises(RuntimeError, match="no permission"):
            await platform.set_chat_title("123@g.us", "New Title")

    asyncio.run(run())


def test_admin_rename_message_cannot_queue_pin():
    platform = SimpleNamespace(
        supported_group_actions={"pin_group_message", "rename_group"}, uses_integer_message_ids=True
    )
    msg = _message()
    _, action = asyncio.run(dispatch_tool("Gemini", "pin_group_message", {}, (platform, msg)))
    assert action is None


def test_whatsapp_rename_matches_sender_alias_and_refreshes_title():
    from neonize.proto.Neonize_pb2 import JID, GroupInfo, GroupParticipant

    async def run():
        platform = WhatsAppPlatform.__new__(WhatsAppPlatform)
        platform.client = SimpleNamespace(get_group_info=object(), set_group_name=object())
        platform._group_title_cache = OrderedDict({"123@g.us": "Old"})
        platform._trim_cache_if_needed = lambda: None
        admin = GroupParticipant(
            JID=JID(User="444", Server="lid"),
            PhoneNumber=JID(User="555", Server="s.whatsapp.net"),
            IsAdmin=True,
        )
        platform._run_sync = AsyncMock(side_effect=[GroupInfo(Participants=[admin]), ""])
        status = await platform.get_chat_member_status("123@g.us", "555@s.whatsapp.net")
        await platform.set_chat_title("123@g.us", "New")
        assert (status, platform._group_title_cache.get("123@g.us")) == ("ADMINISTRATOR", "New")

    asyncio.run(run())


def test_group_tool_cannot_redirect_or_repeat_explicit_pin():
    async def run():
        platform = SimpleNamespace(
            supported_group_actions={"pin_group_message"},
            uses_integer_message_ids=True,
            get_chat_member_status=AsyncMock(return_value="ADMINISTRATOR"),
            set_message_pinned=AsyncMock(),
        )
        msg = _message(text="@shin pin 20")
        _, wrong_target = await dispatch_tool(
            "Gemini", "pin_group_message", {"message_id": "21"}, (platform, msg)
        )
        assert wrong_target is None
        _, action = await dispatch_tool("Gemini", "pin_group_message", {}, (platform, msg))
        assert action is not None
        outcome = await execute_pending_actions(platform, msg, [action, action], msg.id)
        platform.set_message_pinned.assert_awaited_once_with(msg.chat.id, 20, pinned=True)
        assert outcome.completed_actions == [action]

    asyncio.run(run())


def test_group_pin_rejects_cross_topic_reply_parent():
    platform = SimpleNamespace(
        supported_group_actions={"pin_group_message"},
        uses_integer_message_ids=True,
    )
    topic_a = UnifiedChat(-1001, "Forum", "SUPERGROUP", thread_id=10)
    topic_b = UnifiedChat(-1001, "Forum", "SUPERGROUP", thread_id=20)
    parent_b = UnifiedMessage(
        "telegram",
        55,
        topic_b,
        UnifiedUser(99, "other", "Other", False),
        text="topic B message",
    )
    msg_a = UnifiedMessage(
        "telegram",
        56,
        topic_a,
        UnifiedUser(40, "admin", "Admin", False),
        text="@shin pin",
        mentioned=True,
        reply_to_message_id=55,
        reply_to_message=parent_b,
    )
    _, action = asyncio.run(dispatch_tool("Gemini", "pin_group_message", {}, (platform, msg_a)))
    assert action is None
