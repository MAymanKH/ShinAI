"""Tests for Telegram outgoing mention formatting and incoming mention recognition."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pyrogram.parser import Parser

from shin_ai.platforms.models import UnifiedUser
from shin_ai.platforms.telegram import TelegramPlatform


def _make_telegram_platform(*, bot_id: int = 777, bot_username: str = "shinobi7kbot"):
    client = SimpleNamespace(send_message=AsyncMock(return_value=SimpleNamespace(id=50)))
    platform = TelegramPlatform(client)
    platform._bot_user = UnifiedUser(id=bot_id, username=bot_username, first_name="Shin", is_self=True)
    return platform, client.send_message


def _tg_message(
    *,
    text: str | None = None,
    caption: str | None = None,
    mentioned: bool = False,
    entities: list | None = None,
    caption_entities: list | None = None,
):
    return SimpleNamespace(
        id=10,
        chat=SimpleNamespace(id=-1001, title="Giga Chat", type="ChatType.SUPERGROUP", is_forum=False),
        from_user=SimpleNamespace(id=42, username="ahmed", first_name="Ahmed", is_self=False, last_name=None),
        text=text,
        caption=caption,
        date=datetime(2026, 12, 28, 12, 0, tzinfo=UTC),
        mentioned=mentioned,
        reply_to_message_id=None,
        reply_to_message=None,
        photo=None,
        sticker=None,
        video=None,
        animation=None,
        voice=None,
        audio=None,
        document=None,
        entities=entities or [],
        caption_entities=caption_entities or [],
    )


@pytest.mark.asyncio
async def test_telegram_send_unwraps_backticked_mentions_so_markdown_keeps_real_mentions() -> None:
    platform, send_message = _make_telegram_platform()

    await platform.send_message(-1001, "يا بابا `@MAymanKH`", reply_to_message_id=9)
    sent_text = send_message.await_args.args[1]
    assert sent_text == "يا بابا @MAymanKH"

    # Pyrogram's default parser must NOT wrap @MAymanKH in MessageEntityCode.
    parsed = await Parser(None).parse(sent_text, None)
    assert parsed["message"] == "يا بابا @MAymanKH"
    assert parsed["entities"] is None

    await platform.send_thread_message(-1001, 2, "cc `@MAymanKH`", 9)
    assert send_message.await_args.args[1] == "cc @MAymanKH"


def test_telegram_recognizes_bot_mentions_from_entities_captions_and_backticked_text() -> None:
    platform, _ = _make_telegram_platform(bot_id=777, bot_username="shinobi7kbot")

    # 1. Standard MENTION entity with msg.mentioned=False (e.g. get_messages / caption / bot update).
    entity_mention = _tg_message(
        text="hey @Shinobi7kBot check this",
        mentioned=False,
        entities=[SimpleNamespace(type="MessageEntityType.MENTION", offset=4, length=13, user=None)],
    )
    assert platform.to_unified_message(entity_mention).mentioned is True

    # 2. TEXT_MENTION entity targeting the bot by user ID even when is_self is False.
    text_mention = _tg_message(
        text="hey Shin",
        mentioned=False,
        entities=[
            SimpleNamespace(
                type="MessageEntityType.TEXT_MENTION",
                offset=4,
                length=4,
                user=SimpleNamespace(id=777, username="shinobi7kbot", first_name="Shin", is_self=False),
            )
        ],
    )
    unified_tm = platform.to_unified_message(text_mention)
    assert unified_tm.mentioned is True
    assert unified_tm.entities[0].user is not None
    assert unified_tm.entities[0].user.is_self is True

    # 3. Backticked mention (Telegram emits CODE instead of MENTION) and caption mention.
    backticked = _tg_message(
        text="hey `@shinobi7kbot`",
        mentioned=False,
        entities=[SimpleNamespace(type="MessageEntityType.CODE", offset=4, length=13, user=None)],
    )
    assert platform.to_unified_message(backticked).mentioned is True

    caption_mention = _tg_message(caption="look @SHINOBI7KBOT", mentioned=False)
    assert platform.to_unified_message(caption_mention).mentioned is True

    # 4. Emails and other usernames must not false-trigger.
    for unrelated in (
        _tg_message(text="mail a@shinobi7kbot.com", mentioned=False),
        _tg_message(text="hey @shinobi7kbot2", mentioned=False),
        _tg_message(text="hey @MAymanKH", mentioned=False),
    ):
        assert platform.to_unified_message(unrelated).mentioned is False
