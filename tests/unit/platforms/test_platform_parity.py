"""Tests for cross-platform history hydration, multi-image, and WhatsApp HistorySync parity."""

from __future__ import annotations

from collections import OrderedDict
from datetime import UTC, datetime
from threading import RLock
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from shin_ai.core import interaction_history, transcript
from shin_ai.platforms.discord import DiscordPlatform
from shin_ai.platforms.models import UnifiedChat, UnifiedMessage, UnifiedUser
from shin_ai.platforms.whatsapp import WhatsAppPlatform
from shin_ai.platforms.whatsapp_mentions import WhatsAppParticipantDirectory
from shin_ai.platforms.whatsapp_message import apply_media
from shin_ai.platforms.whatsapp_runtime import WaMessage, build_jid
from shin_ai.services.media import load_chat_images
from shin_ai.services.native_work import NativeWorkLimiter
from shin_ai.utils import context_manager


def _discord_native_message(
    *,
    msg_id: int,
    channel_id: int = 555,
    author_id: int = 42,
    author_name: str = "alex",
    display_name: str = "Alex",
    content: str = "",
    attachments: list | None = None,
):
    return SimpleNamespace(
        id=msg_id,
        channel=SimpleNamespace(id=channel_id, name="general"),
        guild=SimpleNamespace(id=777, name="Server"),
        author=SimpleNamespace(id=author_id, name=author_name, display_name=display_name),
        content=content,
        created_at=datetime(2026, 12, 3, 20, 0, msg_id % 60, tzinfo=UTC),
        mentions=[],
        reference=None,
        attachments=attachments or [],
        stickers=[],
    )


@pytest.mark.asyncio
async def test_discord_live_history_loads_multi_image_without_sqlite_or_refetch(monkeypatch) -> None:
    from shin_ai.core.request_context import set_interaction_history

    context_manager.reset_context_buffer()

    att1 = SimpleNamespace(id=1, content_type="image/jpeg", filename="a.jpg", size=100, url="https://x/1")
    att2 = SimpleNamespace(id=2, content_type=None, filename="b.png", size=120, url="https://x/2")
    att3 = SimpleNamespace(id=3, content_type="image/webp", filename="c.webp", size=140, url="https://x/3")
    att_pdf = SimpleNamespace(
        id=4, content_type="application/pdf", filename="spec.pdf", size=500, url="https://x/4"
    )

    photo_msg = _discord_native_message(
        msg_id=101,
        content="Here are the 3 screenshots",
        attachments=[att1, att2, att3, att_pdf],
    )
    chat_msg = _discord_native_message(msg_id=102, content="Can you check them?")
    trigger_native = _discord_native_message(msg_id=103, content="Read all 3 images")

    history_calls = 0

    async def fake_history(*, limit: int, before=None):
        nonlocal history_calls
        history_calls += 1
        assert limit == 100
        assert before is None
        # Discord returns newest first.
        for item in (trigger_native, chat_msg, photo_msg):
            yield item

    fetch_message = AsyncMock(side_effect=AssertionError("should reuse fetched InteractionHistory"))
    channel = SimpleNamespace(id=555, history=fake_history, fetch_message=fetch_message)
    platform = DiscordPlatform.__new__(DiscordPlatform)
    platform.client = SimpleNamespace(
        user=SimpleNamespace(id=999),
        get_channel=lambda cid: channel if cid == 555 else None,
        fetch_channel=AsyncMock(return_value=channel),
    )
    platform.token = "discord-token"
    monkeypatch.setattr(
        platform,
        "download_media",
        AsyncMock(side_effect=lambda media, **_: f"img-{media.id}".encode()),
    )

    trigger = UnifiedMessage(
        platform="discord",
        id=103,
        chat=UnifiedChat(555, "general", "GROUP"),
        from_user=UnifiedUser(42, "alex", "Alex", False),
        text="Read all 3 images",
        date=datetime(2026, 12, 3, 20, 0, 43, tzinfo=UTC).timestamp(),
    )

    history = await interaction_history.acquire_interaction_history(platform, trigger)
    set_interaction_history(history)
    # Discord does not record to SQLite.
    assert (
        context_manager.buffered_chat_messages("discord", 555, coordination_scope=platform.coordination_scope)
        == []
    )
    rendered = transcript.render_conversation_transcript(
        history.entries, interaction_history.build_trigger_entry(trigger)
    )
    assert "#101 " in rendered.rendered and "[photo, document]" in rendered.rendered
    assert "#102 " in rendered.rendered and "#103 " in rendered.rendered

    # Converting the multi-image Discord message keeps all 3 photos and sets document size_bytes.
    unified_photo = platform.to_unified_message(photo_msg)
    assert unified_photo.photo is not None
    assert len(unified_photo.extra_photos) == 2
    assert unified_photo.document is not None
    assert unified_photo.document.size_bytes == 500

    # Loading images from the trigger reuses InteractionHistory with ZERO extra history/fetch_message RPCs!
    images = await load_chat_images(platform, trigger)
    assert history_calls == 1
    fetch_message.assert_not_awaited()
    assert [img["bytes"] for img in images] == [b"img-1", b"img-2", b"img-3"]
    assert [img["position"] for img in images] == [
        "Message ID 101 (1/3)",
        "Message ID 101 (2/3)",
        "Message ID 101 (3/3)",
    ]


@pytest.mark.asyncio
async def test_whatsapp_history_sync_warms_ram_context_mentions_and_image_documents(monkeypatch) -> None:
    context_manager.reset_context_buffer()

    platform = WhatsAppPlatform.__new__(WhatsAppPlatform)
    platform._session_name = "test"
    platform._loop = None
    platform._connect_task = None
    platform._bot_user_cache = None
    platform._cache_lock = RLock()
    platform._raw_message_cache = OrderedDict()
    platform._unified_message_cache = OrderedDict()
    platform._cache_limit = 64
    platform._group_title_cache = OrderedDict()
    platform._participant_directory = WhatsAppParticipantDirectory()
    platform._media_downloads = NativeWorkLimiter(1, task_name="test-wa-parity")
    platform.client = SimpleNamespace(
        me=SimpleNamespace(
            JID=build_jid("201000000000", "s.whatsapp.net"),
            LID=build_jid("98765432101234", "lid"),
            PushName="Shin",
        ),
        download_any=MagicMock(return_value=b"png-bytes"),
    )

    doc_wa = WaMessage()
    doc_wa.documentMessage.mimetype = "image/png"
    doc_wa.documentMessage.fileLength = 9
    doc_wa.documentMessage.caption = "High-res receipt"

    text_wa = WaMessage()
    text_wa.extendedTextMessage.text = "@45776516415716 check that receipt"
    text_wa.extendedTextMessage.contextInfo.mentionedJID.append("45776516415716@lid")

    sync_event = SimpleNamespace(
        Data=SimpleNamespace(
            phoneNumberToLidMappings=[
                SimpleNamespace(pnJID="201234567890@s.whatsapp.net", lidJID="45776516415716@lid"),
            ],
            pushnames=[
                SimpleNamespace(ID="201234567890@s.whatsapp.net", pushname="Omar"),
            ],
            conversations=[
                SimpleNamespace(ID="status@broadcast", name="Status", messages=[]),
                SimpleNamespace(
                    ID="120363000111@g.us",
                    name="Cairo Friends",
                    messages=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                key=SimpleNamespace(
                                    remoteJID="120363000111@g.us",
                                    fromMe=False,
                                    ID="SYNC-2",
                                    participant="201111111111@s.whatsapp.net",
                                ),
                                participant="",
                                pushName="Nora",
                                messageTimestamp=1700000020,
                                message=text_wa,
                            )
                        ),
                        SimpleNamespace(
                            message=SimpleNamespace(
                                key=SimpleNamespace(
                                    remoteJID="120363000111@g.us",
                                    fromMe=False,
                                    ID="SYNC-1",
                                    participant="45776516415716@lid",
                                ),
                                participant="",
                                pushName="",
                                messageTimestamp=1700000010,
                                message=doc_wa,
                            )
                        ),
                    ],
                ),
            ],
        )
    )

    summary = platform.ingest_history_sync(sync_event)
    assert summary == {"mappings": 1, "pushnames": 1, "chats": 1, "messages": 2}

    trigger = UnifiedMessage(
        platform="whatsapp",
        id="WA-LIVE",
        chat=UnifiedChat("120363000111@g.us", "Cairo Friends", "GROUP"),
        from_user=UnifiedUser("201111111111@s.whatsapp.net", "201111111111", "Nora", False),
        text="read the receipt",
        date=1700000030.0,
    )
    scoped = context_manager.buffered_chat_messages(
        "whatsapp",
        "120363000111@g.us",
        coordination_scope=platform.coordination_scope,
    )
    rendered = transcript.render_conversation_transcript(
        scoped, interaction_history.build_trigger_entry(trigger)
    )
    assert '#SYNC-1 Omar [u:201234567890] [photo]: "High-res receipt"' in rendered.rendered
    assert (
        '#SYNC-2 Nora [u:201111111111] mentions:201234567890: "@201234567890 check that receipt"'
        in rendered.rendered
    )

    # Even if ContextBuffer is reset, WhatsAppPlatform recovers synced messages & image docs from its cache.
    context_manager.reset_context_buffer()
    images = await load_chat_images(platform, trigger)
    assert len(images) == 1
    assert images[0]["position"] == "Message ID SYNC-1"
    assert images[0]["bytes"] == b"png-bytes"
    assert images[0]["mime_type"] == "image/png"

    # Direct apply_media also populates document.size_bytes.
    doc_msg = UnifiedMessage("whatsapp", "D1", trigger.chat, trigger.from_user)
    apply_media(doc_msg, doc_wa)
    assert doc_msg.document is not None
    assert doc_msg.document.size_bytes == 9
