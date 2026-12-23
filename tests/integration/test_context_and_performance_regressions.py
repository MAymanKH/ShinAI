"""Regression tests for cold backfill, context refresh, embeddings, WhatsApp caching, timeouts, and timings."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from datetime import UTC, datetime
from threading import RLock
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from shin_ai.core import handler
from shin_ai.platforms.discord import DiscordPlatform
from shin_ai.platforms.models import UnifiedChat, UnifiedMessage, UnifiedUser
from shin_ai.platforms.telegram import TelegramPlatform
from shin_ai.platforms.whatsapp import WhatsAppPlatform
from shin_ai.platforms.whatsapp_mentions import WhatsAppParticipantDirectory
from shin_ai.services import replies
from shin_ai.utils import context_manager


def _tg_native(msg_id: int, text: str, chat_id: int = -1001, user_id: int = 10, name: str = "Alex"):
    return SimpleNamespace(
        id=msg_id,
        chat=SimpleNamespace(id=chat_id, title="Group", type="ChatType.SUPERGROUP"),
        from_user=SimpleNamespace(
            id=user_id, username=name.lower(), first_name=name, last_name=None, is_self=False
        ),
        sender_chat=None,
        text=text,
        caption=None,
        date=datetime(2026, 12, 20, 12, 0, msg_id % 60, tzinfo=UTC),
        mentioned=False,
        reply_to_message_id=None,
        reply_to_message=None,
        photo=None,
        sticker=None,
        video=None,
        animation=None,
        voice=None,
        audio=None,
        document=None,
        media_group_id=None,
        entities=None,
        caption_entities=None,
    )


def _discord_native(msg_id: int, text: str, channel_id: int = 555):
    return SimpleNamespace(
        id=msg_id,
        channel=SimpleNamespace(id=channel_id, name="general"),
        guild=SimpleNamespace(id=777, name="Server"),
        author=SimpleNamespace(id=42, name="alex", display_name="Alex"),
        content=text,
        created_at=datetime(2026, 12, 20, 12, 0, msg_id % 60, tzinfo=UTC),
        mentions=[],
        reference=None,
        attachments=[],
        stickers=[],
    )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_buffered_prior_message_still_backfills_earlier_history() -> None:
    """Known repro: buffered #2 plus trigger #3 must still fetch #1."""
    client = SimpleNamespace(
        get_messages=AsyncMock(return_value=[_tg_native(1, "first message"), _tg_native(2, "fetched two")])
    )
    platform = TelegramPlatform(client)
    chat = UnifiedChat(-1001, "Group", "SUPERGROUP")
    user = UnifiedUser(10, "alex", "Alex", False)

    msg2 = UnifiedMessage("telegram", 2, chat, user, text="live two", date=1_700_000_002.0)
    msg3 = UnifiedMessage("telegram", 3, chat, user, text="@shin hi", mentioned=True, date=1_700_000_003.0)
    context_manager.add_message_to_context(msg2, coordination_scope=platform.coordination_scope)
    context_manager.add_message_to_context(msg3, coordination_scope=platform.coordination_scope)

    await handler._hydrate_cold_context(platform, msg3)

    client.get_messages.assert_awaited_once()
    rendered, _ = context_manager.get_recent_context(
        "telegram", chat.id, msg3.id, coordination_scope=platform.coordination_scope
    )
    lines = rendered.splitlines()
    assert len(lines) == 2
    assert '(id:1) Alex (@alex) [u:10] "first message"' in lines[0]
    assert '(id:2) Alex (@alex) [u:10] "live two"' in lines[1]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_telegram_and_discord_transient_failures_allow_retry_while_empty_history_hydrates() -> None:
    """Known repro: one Telegram timeout must not suppress the next cold backfill fetch."""
    # Telegram: timeout first -> retry succeeds -> third call does not re-fetch.
    tg_client = SimpleNamespace(
        get_messages=AsyncMock(
            side_effect=[TimeoutError("tg slow"), [_tg_native(1, "recovered", chat_id=-1002)]]
        )
    )
    tg_platform = TelegramPlatform(tg_client)
    tg_chat = UnifiedChat(-1002, "TG Retry", "SUPERGROUP")
    user = UnifiedUser(10, "alex", "Alex", False)
    tg_trigger = UnifiedMessage("telegram", 5, tg_chat, user, text="hi", date=1_700_000_005.0)
    context_manager.add_message_to_context(tg_trigger, coordination_scope=tg_platform.coordination_scope)

    await handler._hydrate_cold_context(tg_platform, tg_trigger)
    assert tg_client.get_messages.await_count == 1
    assert not context_manager.is_chat_history_hydrated(
        "telegram", tg_chat.id, coordination_scope=tg_platform.coordination_scope
    )

    await handler._hydrate_cold_context(tg_platform, tg_trigger)
    assert tg_client.get_messages.await_count == 2
    assert context_manager.is_chat_history_hydrated(
        "telegram", tg_chat.id, coordination_scope=tg_platform.coordination_scope
    )
    rendered, _ = context_manager.get_recent_context(
        "telegram", tg_chat.id, tg_trigger.id, coordination_scope=tg_platform.coordination_scope
    )
    assert "(id:1)" in rendered and "recovered" in rendered

    await handler._hydrate_cold_context(tg_platform, tg_trigger)
    assert tg_client.get_messages.await_count == 2

    # Telegram successful empty history marks hydrated and does not re-query.
    empty_tg_client = SimpleNamespace(get_messages=AsyncMock(return_value=[]))
    empty_tg = TelegramPlatform(empty_tg_client)
    new_chat = UnifiedChat(-1003, "Brand New", "SUPERGROUP")
    first_msg = UnifiedMessage("telegram", 2, new_chat, user, text="hello")
    await handler._hydrate_cold_context(empty_tg, first_msg)
    await handler._hydrate_cold_context(empty_tg, first_msg)
    assert empty_tg_client.get_messages.await_count == 1

    # Discord: transient history failure retries on next call; success hydrates.
    attempts = 0

    async def flaky_history(*, limit: int, before):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("discord 502")
        yield _discord_native(10, "discord prior")

    channel = SimpleNamespace(id=555, history=flaky_history)
    dc_platform = DiscordPlatform.__new__(DiscordPlatform)
    dc_platform.client = SimpleNamespace(
        user=SimpleNamespace(id=999),
        get_channel=lambda cid: channel if cid == 555 else None,
        fetch_channel=AsyncMock(return_value=channel),
    )
    dc_platform.token = "dc-retry-token"
    dc_trigger = UnifiedMessage("discord", 11, UnifiedChat(555, "general", "GROUP"), user, text="yo")

    await handler._hydrate_cold_context(dc_platform, dc_trigger)
    assert attempts == 1
    assert not context_manager.is_chat_history_hydrated(
        "discord", 555, coordination_scope=dc_platform.coordination_scope
    )

    await handler._hydrate_cold_context(dc_platform, dc_trigger)
    assert attempts == 2
    assert context_manager.is_chat_history_hydrated(
        "discord", 555, coordination_scope=dc_platform.coordination_scope
    )
    dc_rendered, _ = context_manager.get_recent_context(
        "discord", 555, dc_trigger.id, coordination_scope=dc_platform.coordination_scope
    )
    assert "(id:10)" in dc_rendered and "discord prior" in dc_rendered


@pytest.mark.integration
@pytest.mark.asyncio
async def test_whatsapp_deduplicates_group_info_calls_for_sender_and_reply_target() -> None:
    """Known repro: two WhatsApp group lookups for different sender/target must make only 1 RPC."""
    from neonize.proto.Neonize_pb2 import JID, GroupInfo, GroupParticipant

    group_info = GroupInfo(
        Participants=[
            GroupParticipant(JID=JID(User="201111111111", Server="s.whatsapp.net"), IsAdmin=True),
            GroupParticipant(JID=JID(User="202222222222", Server="s.whatsapp.net"), IsSuperAdmin=True),
        ]
    )
    get_group_info = MagicMock(return_value=group_info)

    platform = WhatsAppPlatform.__new__(WhatsAppPlatform)
    platform._cache_lock = RLock()
    platform._cache_limit = 64
    platform._group_title_cache = OrderedDict()
    platform._participant_directory = WhatsAppParticipantDirectory()
    platform.client = SimpleNamespace(get_group_info=get_group_info)

    chat = UnifiedChat("120363000111@g.us", "Friends", "GROUP")
    sender = UnifiedUser("201111111111@s.whatsapp.net", "201111111111", "Nora", False)
    target = UnifiedUser("202222222222@s.whatsapp.net", "202222222222", "Omar", False)
    parent = UnifiedMessage("whatsapp", "WA1", chat, target, text="hey")
    trigger = UnifiedMessage("whatsapp", "WA2", chat, sender, text="hi", reply_to_message=parent)

    user_status, reply_target_status = await handler._get_member_statuses(platform, trigger)
    assert (user_status, reply_target_status) == ("ADMINISTRATOR", "OWNER")
    assert get_group_info.call_count == 1

    # Calling again within TTL reuses cached group info rather than hitting RPC again.
    again = await handler._get_member_statuses(platform, trigger)
    assert again == ("ADMINISTRATOR", "OWNER")
    assert get_group_info.call_count == 1

    # Action authorization must see role changes made by another admin.
    get_group_info.return_value = GroupInfo(
        Participants=[GroupParticipant(JID=JID(User="201111111111", Server="s.whatsapp.net"))]
    )
    assert await platform.get_chat_member_status(chat.id, sender.id) == "MEMBER"
    assert get_group_info.call_count == 2


@pytest.mark.integration
@pytest.mark.asyncio
async def test_external_context_lookup_timeouts_fall_back_gracefully(monkeypatch, override_settings) -> None:
    override_settings(handler, "runtime", context_lookup_timeout_seconds=0.05)
    override_settings(replies, "runtime", context_lookup_timeout_seconds=0.05)

    async def hang(*_args, **_kwargs):
        await asyncio.sleep(5.0)

    chat = UnifiedChat(50, "Slow Group", "GROUP")
    user = UnifiedUser(10, "alex", "Alex", False)
    parent = UnifiedMessage("telegram", 1, chat, UnifiedUser(11, "nora", "Nora", False), text="old")
    trigger = UnifiedMessage("telegram", 2, chat, user, text="hi", reply_to_message_id=1)

    platform = SimpleNamespace(
        platform_name="telegram",
        coordination_scope="telegram:timeout",
        get_recent_messages_before=hang,
        get_message=hang,
        get_chat_member_statuses=hang,
    )

    # 1. Cold backfill timeout falls back without marking hydrated.
    await handler._hydrate_cold_context(platform, trigger)
    assert not context_manager.is_chat_history_hydrated(
        "telegram", chat.id, coordination_scope=platform.coordination_scope
    )

    # 2. Reply chain remote lookup timeout falls back to empty list.
    assert await replies.get_reply_chain(trigger, platform, included_ids=set()) == []

    # 3. Member status lookup timeout falls back to Unknown.
    trigger.reply_to_message = parent
    assert await handler._get_member_statuses(platform, trigger) == ("Unknown", "Unknown")

    # 4. WhatsApp _ensure_group_participants timeout falls back cleanly without raising.
    from shin_ai.platforms import whatsapp as wa_module
    from shin_ai.platforms.whatsapp_runtime import build_jid

    override_settings(wa_module, "runtime", context_lookup_timeout_seconds=0.05)
    wa_platform = WhatsAppPlatform.__new__(WhatsAppPlatform)
    wa_platform._cache_lock = RLock()
    wa_platform._cache_limit = 64
    wa_platform._group_title_cache = OrderedDict()
    wa_platform._participant_directory = WhatsAppParticipantDirectory()
    wa_platform.client = SimpleNamespace(get_group_info=lambda _jid: None)
    wa_platform._run_sync = hang
    assert (
        await wa_platform._ensure_group_participants(build_jid("120363000111", "g.us"), "120363000111@g.us")
        is None
    )


@pytest.mark.asyncio
async def test_unavailable_context_store_retries_after_platform_success(monkeypatch):
    load = AsyncMock(side_effect=[OSError(), []])
    monkeypatch.setattr(context_manager, "load_persisted_chat_entries", load)
    platform = SimpleNamespace(
        coordination_scope="telegram:retry", get_recent_messages_before=AsyncMock(return_value=[])
    )
    msg = UnifiedMessage(
        "telegram", 12, UnifiedChat(1, "Group", "GROUP"), UnifiedUser(2, None, "Alex", False)
    )
    for _ in range(3):
        await handler._hydrate_cold_context(platform, msg)
    assert load.await_count == 2
    assert platform.get_recent_messages_before.await_count == 1
