from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import discord
import pytest

from shin_ai.core import action_executor
from shin_ai.platforms.discord import DiscordPlatform
from shin_ai.platforms.models import UnifiedChat, UnifiedMessage


@pytest.fixture
def discord_sender():
    channel = SimpleNamespace(send=AsyncMock())
    platform = DiscordPlatform.__new__(DiscordPlatform)
    platform.client = SimpleNamespace(get_channel=lambda _: channel)
    platform.token = "test"
    return platform, channel.send


def invalid_form(field):
    return discord.HTTPException(
        SimpleNamespace(status=400, reason="Bad Request"),
        {
            "code": 50035,
            "message": "Invalid Form Body",
            "errors": {field: {"_errors": [{"message": "Unknown message"}]}},
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("rejected", [False, True])
async def test_missing_reply_sent_once_and_saved_as_plain_text(discord_sender, monkeypatch, rejected):
    platform, send = discord_sender
    sent = SimpleNamespace(id=99, reference=None)
    send.side_effect = [invalid_form("message_reference"), sent] if rejected else [sent]
    trigger = UnifiedMessage("discord", 42, UnifiedChat(5, "chat", "GROUP"), None)
    record = AsyncMock()
    monkeypatch.setattr(action_executor, "_record_outgoing_context", record)
    monkeypatch.setattr(action_executor, "save_reply", AsyncMock())
    warning = Mock()
    monkeypatch.setattr(action_executor.logger, "warning", warning)

    result = await action_executor.execute_text_messages(platform, trigger, [("hello", "77")], 42)

    assert result == ["hello"]
    reference = send.await_args_list[0].kwargs["reference"]
    assert reference.message_id == 77
    assert reference.fail_if_not_exists is False
    assert send.await_args_list[1:] == ([call(content="hello")] if rejected else [])
    record.assert_awaited_once()
    assert record.await_args.kwargs["sent_id"] == 99
    assert record.await_args.kwargs["reply_to_id"] is None
    warning.assert_called_once()
    template, *values = warning.call_args.args
    assert "chat=5 reply_to=77" in template % tuple(values)


@pytest.mark.asyncio
async def test_valid_discord_reply_keeps_target(discord_sender):
    platform, send = discord_sender
    send.return_value = SimpleNamespace(id=99, reference=SimpleNamespace(message_id=42))
    assert await platform.send_message_with_target(5, "hello", 42) == (99, 42)
    send.assert_awaited_once()


@pytest.mark.asyncio
async def test_unrelated_invalid_form_is_not_retried(discord_sender):
    platform, send = discord_sender
    send.side_effect = invalid_form("content")
    with pytest.raises(discord.HTTPException):
        await platform.send_message(5, "hello", 42)
    send.assert_awaited_once()


@pytest.mark.asyncio
async def test_missing_message_retry_failure_propagates(discord_sender):
    platform, send = discord_sender
    missing = discord.NotFound(
        SimpleNamespace(status=404, reason="Not Found"), {"code": 10008, "message": "Unknown Message"}
    )
    send.side_effect = [missing, TimeoutError()]
    with pytest.raises(TimeoutError):
        await platform.send_message(5, "hello", 42)
    assert send.await_args_list[1:] == [call(content="hello")]


@pytest.mark.asyncio
async def test_moderation_lookup_ignores_display_name_collisions(discord_sender):
    platform, _ = discord_sender
    impostor = SimpleNamespace(id=88, name="other", display_name="alex")
    real = SimpleNamespace(id=89, name="Alex", display_name="Al")
    guild = SimpleNamespace(
        get_member_named=Mock(return_value=impostor),
        query_members=AsyncMock(return_value=[impostor, real]),
    )
    platform.client.guilds = [guild]
    platform.client.user = SimpleNamespace(id=999)
    user = await platform.get_user_by_username("alex")
    assert user and user.id == real.id
    guild.query_members.return_value = [impostor]
    assert await platform.get_user_by_username("alex") is None


@pytest.mark.asyncio
async def test_discord_unwraps_backticked_and_uid_prefixed_mentions_on_send(discord_sender):
    platform, send = discord_sender
    send.return_value = SimpleNamespace(id=101, reference=None)

    await platform.send_message(
        5,
        "hey `<@1081351186>` and `<@u:987654321>`\n```\n<@u:111111111>\n```",
    )
    assert send.await_args.kwargs["content"] == (
        "hey <@1081351186> and <@987654321>\n```\n<@u:111111111>\n```"
    )


def test_discord_recognizes_bot_mentions_even_when_backticked_or_unpopulated():
    from datetime import UTC, datetime

    platform = DiscordPlatform.__new__(DiscordPlatform)
    platform.client = SimpleNamespace(user=SimpleNamespace(id=999))
    platform.token = "test"

    def make_msg(content: str, mentions: list | None = None):
        return SimpleNamespace(
            id=10,
            channel=SimpleNamespace(id=5, name="general"),
            guild=SimpleNamespace(id=1, name="Server"),
            author=SimpleNamespace(id=42, name="alex", display_name="Alex"),
            content=content,
            created_at=datetime(2026, 12, 28, 12, 0, tzinfo=UTC),
            mentions=mentions or [],
            reference=None,
            attachments=[],
            stickers=[],
        )

    assert platform.to_unified_message(make_msg("hey `<@999>`")).mentioned is True
    assert platform.to_unified_message(make_msg("hey <@!999>")).mentioned is True
    assert platform.to_unified_message(make_msg("hey <@12345>")).mentioned is False
