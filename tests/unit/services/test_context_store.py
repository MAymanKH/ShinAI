"""Tests for bounded, credential-scoped SQLite WAL recent chat context persistence."""

from __future__ import annotations

import asyncio
import dataclasses
import sqlite3
from collections import OrderedDict
from threading import RLock
from types import SimpleNamespace

import pytest

from shin_ai.platforms.models import UnifiedChat, UnifiedMedia, UnifiedMessage, UnifiedUser
from shin_ai.platforms.whatsapp import WhatsAppPlatform
from shin_ai.platforms.whatsapp_mentions import WhatsAppParticipantDirectory
from shin_ai.platforms.whatsapp_runtime import WaMessage, build_jid
from shin_ai.services import context_store
from shin_ai.services.context_store import ChatContextStore
from shin_ai.services.native_work import NativeWorkLimiter
from shin_ai.utils import context_manager


@pytest.mark.asyncio
async def test_context_store_wal_scoping_bounds_retention_and_sanitization(tmp_path) -> None:
    now = [1_000.0]
    db_path = tmp_path / "chat_context.sqlite3"
    store = ChatContextStore(db_path, clock=lambda: now[0])
    try:
        # Credential/platform/chat scoping + sanitization (raw objects & bytes excluded).
        store.submit_upsert(
            platform="telegram",
            chat_key="telegram:credA_100",
            entries=[
                {
                    "platform": "telegram",
                    "msg_id": 1,
                    "user_id": 10,
                    "user_name": "Alex",
                    "text": "0123456789",
                    "media_types": ("photo",),
                    "timestamp": 1_000.0,
                    "native_msg": object(),
                    "raw_bytes": b"\x89PNG\r\n\x1a\nsecret",
                }
            ],
            overwrite=True,
            max_chats=2,
            messages_per_chat=2,
            max_text_chars=6,
            retention_seconds=60.0,
        )
        store.submit_upsert(
            platform="telegram",
            chat_key="telegram:credB_100",
            entries=[
                {
                    "platform": "telegram",
                    "msg_id": 1,
                    "user_id": 20,
                    "user_name": "Nora",
                    "text": "other",
                    "media_types": (),
                    "timestamp": 1_000.0,
                }
            ],
            overwrite=True,
            max_chats=2,
            messages_per_chat=2,
            max_text_chars=6,
            retention_seconds=60.0,
        )
        await store.flush()

        # Verify SQLite WAL mode and no raw bytes/objects persisted.
        with sqlite3.connect(db_path) as conn:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            assert mode.lower() == "wal"
            payloads = [row[0] for row in conn.execute("SELECT payload_json FROM chat_context_messages")]
            assert all("raw_bytes" not in p and "native_msg" not in p for p in payloads)

        cred_a = await store.load_chat("telegram", "telegram:credA_100", limit=10, retention_seconds=60.0)
        cred_b = await store.load_chat("telegram", "telegram:credB_100", limit=10, retention_seconds=60.0)
        assert len(cred_a) == 1 and cred_a[0]["text"] == "012345"
        assert cred_a[0]["media_types"] == ("photo",)
        assert len(cred_b) == 1 and cred_b[0]["text"] == "other"

        # Backfill (overwrite=False) never clobbers a live entry in SQLite.
        store.submit_upsert(
            platform="telegram",
            chat_key="telegram:credA_100",
            entries=[
                {
                    "platform": "telegram",
                    "msg_id": 1,
                    "user_id": 10,
                    "user_name": "Alex",
                    "text": "stale",
                    "media_types": (),
                    "timestamp": 1_000.0,
                },
                {
                    "platform": "telegram",
                    "msg_id": 2,
                    "user_id": 10,
                    "user_name": "Alex",
                    "text": "two",
                    "media_types": (),
                    "timestamp": 1_001.0,
                },
                {
                    "platform": "telegram",
                    "msg_id": 3,
                    "user_id": 10,
                    "user_name": "Alex",
                    "text": "three",
                    "media_types": (),
                    "timestamp": 1_002.0,
                },
            ],
            overwrite=False,
            max_chats=2,
            messages_per_chat=2,
            max_text_chars=6,
            retention_seconds=60.0,
        )
        # Per-chat cap (2) retains newest 2 messages [2, 3].
        loaded = await store.load_chat("telegram", "telegram:credA_100", limit=10, retention_seconds=60.0)
        assert [item["msg_id"] for item in loaded] == [2, 3]

        # Global max_chats cap (2) evicts oldest chat when a 3rd chat arrives.
        now[0] = 1_010.0
        store.submit_upsert(
            platform="discord",
            chat_key="discord:credC_200",
            entries=[
                {
                    "platform": "discord",
                    "msg_id": 50,
                    "user_id": 30,
                    "user_name": "Sam",
                    "text": "hi",
                    "media_types": (),
                    "timestamp": 1_010.0,
                }
            ],
            overwrite=True,
            max_chats=2,
            messages_per_chat=2,
            max_text_chars=6,
            retention_seconds=60.0,
        )
        await store.flush()
        assert await store.load_chat("telegram", "telegram:credB_100", limit=10, retention_seconds=60.0) == []
        assert (
            len(await store.load_chat("discord", "discord:credC_200", limit=10, retention_seconds=60.0)) == 1
        )

        # Retention expiration excludes aged-out rows.
        now[0] = 1_200.0
        assert await store.load_chat("discord", "discord:credC_200", limit=10, retention_seconds=60.0) == []
    finally:
        store.close_sync()


@pytest.mark.asyncio
async def test_context_persistence_survives_restart_ram_ttl_eviction_and_supports_all_platforms(
    monkeypatch,
) -> None:
    # Telegram incoming + bot outgoing + Discord incoming + WhatsApp HistorySyncEv & outgoing.
    tg_chat = UnifiedChat(-1001, "TG Group", "SUPERGROUP")
    dc_chat = UnifiedChat(555, "general", "GROUP")
    user = UnifiedUser(42, "alex", "Alex", False)
    bot_user = UnifiedUser(999, "shinai", "ShinAI", True)

    context_manager.add_message_to_context(
        UnifiedMessage(
            "telegram",
            10,
            tg_chat,
            user,
            text="tg hello",
            photo=UnifiedMedia("PHOTO", "p1", native_obj=b"raw-image-bytes"),
            native_msg=object(),
            date=1_700_000_010.0,
        ),
        coordination_scope="telegram:scope1",
    )
    context_manager.add_bot_message_to_context(
        platform="telegram",
        chat_id=tg_chat.id,
        msg_id=11,
        text="tg reply",
        bot_user=bot_user,
        reply_to_id=10,
        reply_to_user_id=user.id,
        timestamp=1_700_000_011.0,
        coordination_scope="telegram:scope1",
    )
    context_manager.add_message_to_context(
        UnifiedMessage("discord", 20, dc_chat, user, text="dc hello", date=1_700_000_020.0),
        coordination_scope="discord:scope1",
    )

    # WhatsApp HistorySyncEv + live outgoing
    wa_platform = WhatsAppPlatform.__new__(WhatsAppPlatform)
    wa_platform._session_name = "wa-persist-test"
    wa_platform._loop = None
    wa_platform._connect_task = None
    wa_platform._bot_user_cache = None
    wa_platform._cache_lock = RLock()
    wa_platform._raw_message_cache = OrderedDict()
    wa_platform._unified_message_cache = OrderedDict()
    wa_platform._cache_limit = 64
    wa_platform._group_title_cache = OrderedDict()
    wa_platform._participant_directory = WhatsAppParticipantDirectory()
    wa_platform._media_downloads = NativeWorkLimiter(1, task_name="test-wa-store")
    wa_platform.client = SimpleNamespace(
        me=SimpleNamespace(
            JID=build_jid("201000000000", "s.whatsapp.net"),
            LID=build_jid("98765432101234", "lid"),
            PushName="Shin",
        ),
    )
    wa_text = WaMessage()
    wa_text.conversation = "wa synced hello"
    sync_event = SimpleNamespace(
        Data=SimpleNamespace(
            phoneNumberToLidMappings=[],
            pushnames=[],
            conversations=[
                SimpleNamespace(
                    ID="120363000111@g.us",
                    name="Friends",
                    messages=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                key=SimpleNamespace(
                                    remoteJID="120363000111@g.us",
                                    fromMe=False,
                                    ID="WA-SYNC-1",
                                    participant="201111111111@s.whatsapp.net",
                                ),
                                participant="",
                                pushName="Nora",
                                messageTimestamp=1_700_000_030,
                                message=wa_text,
                            )
                        )
                    ],
                )
            ],
        )
    )
    wa_platform.ingest_history_sync(sync_event)
    context_manager.add_bot_message_to_context(
        platform="whatsapp",
        chat_id="120363000111@g.us",
        msg_id="WA-BOT-2",
        text="wa bot reply",
        bot_user=UnifiedUser("201000000000@s.whatsapp.net", "201000000000", "Shin", True),
        timestamp=1_700_000_035.0,
        coordination_scope=wa_platform.coordination_scope,
    )

    # Simulate clean shutdown + restart (close store and wipe RAM buffer).
    await context_store.close_chat_context_store()
    context_manager.reset_context_buffer()
    assert (
        context_manager.buffered_chat_messages("telegram", tg_chat.id, coordination_scope="telegram:scope1")
        == []
    )

    # Restore each platform after restart.
    assert (
        await context_manager.restore_chat_history(
            "telegram", tg_chat.id, coordination_scope="telegram:scope1"
        )
        == 2
    )
    assert (
        await context_manager.restore_chat_history("discord", dc_chat.id, coordination_scope="discord:scope1")
        == 1
    )
    assert (
        await context_manager.restore_chat_history(
            "whatsapp", "120363000111@g.us", coordination_scope=wa_platform.coordination_scope
        )
        == 2
    )

    tg_msgs = context_manager.buffered_chat_messages(
        "telegram", tg_chat.id, coordination_scope="telegram:scope1"
    )
    assert [(m["msg_id"], m["text"], bool(m.get("is_bot"))) for m in tg_msgs] == [
        (10, "tg hello", False),
        (11, "tg reply", True),
    ]
    dc_msgs = context_manager.buffered_chat_messages(
        "discord", dc_chat.id, coordination_scope="discord:scope1"
    )
    assert [(m["msg_id"], m["text"]) for m in dc_msgs] == [(20, "dc hello")]
    wa_msgs = context_manager.buffered_chat_messages(
        "whatsapp", "120363000111@g.us", coordination_scope=wa_platform.coordination_scope
    )
    assert [(m["msg_id"], m["text"]) for m in wa_msgs] == [
        ("WA-SYNC-1", "wa synced hello"),
        ("WA-BOT-2", "wa bot reply"),
    ]

    # Simulate RAM TTL eviction while process stays alive, then live message + restore.
    clock = [0.0]
    expiring_buffer = context_manager.ContextBuffer(
        max_chats=10, messages_per_chat=50, ttl_seconds=10.0, clock=lambda: clock[0]
    )
    monkeypatch.setattr(context_manager, "_context_buffer", expiring_buffer)
    assert (
        await context_manager.restore_chat_history(
            "telegram", tg_chat.id, coordination_scope="telegram:scope1"
        )
        == 2
    )
    clock[0] = 20.0  # Exceeds RAM TTL
    assert (
        expiring_buffer.snapshot(context_manager._get_chat_key("telegram", tg_chat.id, "telegram:scope1"))
        == []
    )
    # New live message arrives after RAM TTL eviction; restore merges persisted [10, 11] before [12].
    context_manager.add_message_to_context(
        UnifiedMessage("telegram", 12, tg_chat, user, text="after ttl", date=1_700_000_050.0),
        coordination_scope="telegram:scope1",
    )
    restored = await context_manager.restore_chat_history(
        "telegram", tg_chat.id, coordination_scope="telegram:scope1"
    )
    assert restored == 2
    assert [
        m["msg_id"]
        for m in context_manager.buffered_chat_messages(
            "telegram", tg_chat.id, coordination_scope="telegram:scope1"
        )
    ] == [10, 11, 12]
    await wa_platform._media_downloads.close()


@pytest.mark.asyncio
async def test_context_store_opt_out_creates_no_sqlite_file(monkeypatch, tmp_path) -> None:
    unused_path = tmp_path / "should_not_exist.sqlite3"
    base = context_store.get_settings()
    opted_out = dataclasses.replace(
        base,
        runtime=dataclasses.replace(base.runtime, context_database_path=None),
    )
    monkeypatch.setattr(context_store, "get_settings", lambda: opted_out)
    context_store.close_chat_context_store_sync()

    chat = UnifiedChat(1, "Chat", "GROUP")
    user = UnifiedUser(2, "alex", "Alex", False)
    context_manager.add_message_to_context(
        UnifiedMessage("telegram", 1, chat, user, text="ram only"), coordination_scope="telegram:optout"
    )
    await asyncio.sleep(0)
    assert not unused_path.exists()
    context_manager.reset_context_buffer()
    assert (
        await context_manager.restore_chat_history("telegram", 1, coordination_scope="telegram:optout") == 0
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", ["telegram", "whatsapp"])
async def test_writes_during_sqlite_contention_keep_newest_messages(tmp_path, platform):
    """A slow transaction must not block ingestion or let backfill evict live data."""
    from threading import Event

    store = ChatContextStore(tmp_path / "busy.sqlite3")
    writing, release = Event(), Event()

    def pause_transaction(statement):
        if statement == "BEGIN IMMEDIATE":
            writing.set()
            release.wait(timeout=3)

    def trace_writes():
        store._ensure_connection().set_trace_callback(pause_transaction)

    def submit(ids, *, live):
        store.submit_upsert(
            platform=platform,
            chat_key="chat",
            entries=[{"msg_id": i, "timestamp": i, "platform": platform} for i in ids],
            overwrite=live,
            max_chats=2,
            messages_per_chat=3,
            max_text_chars=100,
            retention_seconds=60,
        )

    try:
        await asyncio.wrap_future(store._executor.submit(trace_writes))
        submit([1], live=True)
        assert await asyncio.to_thread(writing.wait, 1)
        try:
            async with asyncio.timeout(1):
                await asyncio.to_thread(submit, [5], live=True)
                await asyncio.to_thread(submit, [2, 3, 4], live=False)
        finally:
            release.set()
        rows = await store.load_chat(platform, "chat", limit=3, retention_seconds=60)
        assert [row["msg_id"] for row in rows] == [3, 4, 5]
    finally:
        release.set()
        await asyncio.to_thread(store.close_sync)
