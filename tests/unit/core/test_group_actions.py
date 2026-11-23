import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from shin_ai.core.action_executor import execute_pending_actions
from shin_ai.core.chat_tools import dispatch_tool, tools_for_context
from shin_ai.platforms.discord import DiscordPlatform
from shin_ai.platforms.models import UnifiedChat, UnifiedMessage, UnifiedUser
from shin_ai.platforms.telegram import TelegramPlatform
from shin_ai.platforms.whatsapp import WhatsAppPlatform


def _message(*, chat_type="GROUP", mentioned=True):
    return UnifiedMessage(
        "telegram",
        2,
        UnifiedChat(10, "group", chat_type),
        UnifiedUser(40, "user", "User", False),
        text="@shin rename the group to New Title",
        mentioned=mentioned,
        reply_to_message_id=1,
    )


@pytest.mark.parametrize(
    ("platform", "tools"),
    [
        (TelegramPlatform, {"pin_group_message", "unpin_group_message", "rename_group"}),
        (DiscordPlatform, {"pin_group_message", "unpin_group_message", "rename_group"}),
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
        msg = _message()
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
