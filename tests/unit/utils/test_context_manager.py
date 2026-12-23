import sqlite3

from shin_ai.platforms.models import (
    UnifiedChat,
    UnifiedMedia,
    UnifiedMessage,
    UnifiedMessageEntity,
    UnifiedUser,
)
from shin_ai.utils import context_manager
from shin_ai.utils.context_manager import ChatHistoryStore


def _entry(msg_id: int | str, text: str = "hi", *, platform: str = "telegram", ts: float = 1_000.0) -> dict:
    return {
        "platform": platform,
        "msg_id": msg_id,
        "user_id": 10,
        "user_name": "Alex",
        "text": text,
        "media_types": (),
        "reply_to_id": None,
        "reply_to_user_id": None,
        "mentioned_users": [],
        "timestamp": ts,
    }


def test_history_store_wal_scoping_bounds_retention_and_sanitization(tmp_path) -> None:
    now = [1_000.0]
    db_path = tmp_path / "chat_context.sqlite3"
    store = ChatHistoryStore(
        db_path,
        max_chats=2,
        messages_per_chat=2,
        max_text_chars=6,
        retention_seconds=60.0,
        clock=lambda: now[0],
    )
    try:
        store.upsert(
            "telegram:credA_100",
            [
                {
                    **_entry(1, "0123456789", ts=1_000.0),
                    "media_types": ("photo",),
                    "native_msg": object(),
                    "raw_bytes": b"\x89PNG\r\n\x1a\nsecret",
                }
            ],
            overwrite=True,
        )
        store.upsert("telegram:credB_100", [_entry(1, "other", ts=1_000.0)], overwrite=True)

        with sqlite3.connect(db_path) as conn:
            mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            assert mode.lower() == "wal"
            payloads = [row[0] for row in conn.execute("SELECT payload_json FROM chat_history_messages")]
            assert all("raw_bytes" not in p and "native_msg" not in p for p in payloads)

        cred_a = store.load_messages("telegram:credA_100")
        cred_b = store.load_messages("telegram:credB_100")
        assert len(cred_a) == 1 and cred_a[0]["text"] == "012345"
        assert cred_a[0]["media_types"] == ("photo",)
        assert len(cred_b) == 1 and cred_b[0]["text"] == "other"

        # Backfill (overwrite=False) never clobbers a live entry and trims to messages_per_chat=2.
        store.upsert(
            "telegram:credA_100",
            [
                _entry(1, "stale", ts=1_000.0),
                _entry(2, "two", ts=1_001.0),
                _entry(3, "three", ts=1_002.0),
            ],
            overwrite=False,
        )
        assert [item["msg_id"] for item in store.load_messages("telegram:credA_100")] == [2, 3]

        # Global max_chats cap (2) evicts oldest chat when a 3rd chat arrives.
        now[0] = 1_010.0
        store.upsert(
            "discord:credC_200",
            [_entry(50, "hi", platform="discord", ts=1_010.0)],
            overwrite=True,
        )
        assert store.chat_count() == 2
        assert store.load_messages("telegram:credB_100") == []
        assert len(store.load_messages("discord:credC_200")) == 1

        # Relative age cutoff excludes aged-out rows.
        assert store.load_messages("discord:credC_200", reference_timestamp=1_200.0) == []
    finally:
        store.close()


def test_history_store_survives_restart_and_supports_memory_opt_out(tmp_path, override_settings) -> None:
    chat = UnifiedChat(-1001, "TG Group", "SUPERGROUP")
    user = UnifiedUser(42, "alex", "Alex", False)
    bot_user = UnifiedUser(999, "shinai", "ShinAI", True)

    context_manager.add_message_to_context(
        UnifiedMessage("telegram", 10, chat, user, text="tg hello", date=1_700_000_010.0),
        coordination_scope="telegram:scope1",
    )
    context_manager.add_bot_message_to_context(
        platform="telegram",
        chat_id=chat.id,
        msg_id=11,
        text="tg reply",
        bot_user=bot_user,
        reply_to_id=10,
        reply_to_user_id=user.id,
        timestamp=1_700_000_011.0,
        coordination_scope="telegram:scope1",
    )

    # Closing and reopening reads straight from SQLite without needing a separate restore step.
    context_manager.reset_context_buffer()
    reloaded = context_manager.buffered_chat_messages(
        "telegram", chat.id, coordination_scope="telegram:scope1"
    )
    assert [(m["msg_id"], m["text"], bool(m.get("is_bot"))) for m in reloaded] == [
        (10, "tg hello", False),
        (11, "tg reply", True),
    ]

    # Opt-out (database_path=None) uses :memory: and creates no file on disk.
    unused_path = tmp_path / "should_not_exist.sqlite3"
    override_settings(context_manager, "runtime", context_database_path=None)
    context_manager.reset_context_buffer()
    context_manager.add_message_to_context(
        UnifiedMessage("telegram", 1, chat, user, text="ram only", date=1_700_000_020.0),
        coordination_scope="telegram:optout",
    )
    assert not unused_path.exists()
    assert [
        m["text"]
        for m in context_manager.buffered_chat_messages(
            "telegram", chat.id, coordination_scope="telegram:optout"
        )
    ] == ["ram only"]
    context_manager.reset_context_buffer()
    assert (
        context_manager.buffered_chat_messages("telegram", chat.id, coordination_scope="telegram:optout")
        == []
    )


def test_history_store_orders_overlapping_numeric_and_whatsapp_entries_preserving_live() -> None:
    store = ChatHistoryStore(None, max_chats=4, messages_per_chat=10)
    try:
        store.upsert("tg_1", [_entry(2, "live-2-rich", ts=100.0), _entry(4, "live-4", ts=100.5)])
        added = store.upsert(
            "tg_1",
            [
                _entry(1, "fetched-1", ts=200.0),
                _entry(2, "fetched-2-stale", ts=200.1),
                _entry(3, "fetched-3", ts=200.2),
            ],
            overwrite=False,
        )
        assert added == 2
        snap = store.load_messages("tg_1")
        assert [item["msg_id"] for item in snap] == [1, 2, 3, 4]
        assert snap[1]["text"] == "live-2-rich"

        store.upsert(
            "wa_a",
            [
                _entry("WA2", "live-2", platform="whatsapp", ts=20.0),
                _entry("WA4", "live-4", platform="whatsapp", ts=40.0),
            ],
        )
        wa_added = store.upsert(
            "wa_a",
            [
                _entry("WA1", "sync-1", platform="whatsapp", ts=10.0),
                _entry("WA2", "sync-2-stale", platform="whatsapp", ts=20.0),
                _entry("WA3", "sync-3", platform="whatsapp", ts=30.0),
            ],
            overwrite=False,
        )
        assert wa_added == 2
        assert [(item["msg_id"], item["text"]) for item in store.load_messages("wa_a")] == [
            ("WA1", "sync-1"),
            ("WA2", "live-2"),
            ("WA3", "sync-3"),
            ("WA4", "live-4"),
        ]
    finally:
        store.close()


def test_rendered_group_context_preserves_links_speakers_and_media_within_a_budget() -> None:
    chat = UnifiedChat(1, "Group", "GROUP")
    first_alex = UnifiedUser(10, None, "Alex", False)
    other_alex = UnifiedUser(11, None, "Alex", False)
    base_ts = 1_700_000_000.0
    for message_id in range(1, 20):
        context_manager.add_message_to_context(
            UnifiedMessage(
                "discord",
                message_id,
                chat,
                first_alex,
                text="old message " * 120 + "Important suffix.",
                date=base_ts + message_id,
            ),
            coordination_scope="test",
        )
    context_manager.add_message_to_context(
        UnifiedMessage("discord", 20, chat, first_alex, text="Which picture?", date=base_ts + 20),
        coordination_scope="test",
    )
    context_manager.add_message_to_context(
        UnifiedMessage(
            "discord",
            21,
            chat,
            other_alex,
            text="This one",
            reply_to_message_id=20,
            photo=UnifiedMedia("PHOTO", "image"),
            audio=UnifiedMedia("AUDIO", "audio"),
            entities=[UnifiedMessageEntity("MENTION", 0, 4, first_alex)],
            date=base_ts + 21,
        ),
        coordination_scope="test",
    )

    rendered, ids = context_manager.get_recent_context("discord", 1, 22, coordination_scope="test")
    assert len(rendered) <= 12_000
    assert "Important suffix." in rendered
    assert "Alex [u:10]" in rendered
    assert '(id:21) Alex [u:11] reply:20 mentions:10 [photo, audio] "This one"' in rendered
    assert {"20", "21"} <= ids
    assert "19" not in ids
    assert (
        context_manager.get_recent_audio_messages("discord", 1, coordination_scope="test")[0]["msg_id"] == 21
    )
    assert (
        context_manager.get_recent_media_messages("discord", 1, coordination_scope="test")[0]["msg_id"] == 21
    )


def test_preflight_keeps_six_turns_within_the_smaller_prompt_budget() -> None:
    chat = UnifiedChat(1, "Group", "GROUP")
    user = UnifiedUser(10, None, "Alex", False)
    for number in range(1, 10):
        context_manager.add_message_to_context(
            UnifiedMessage("discord", number, chat, user, text='"quoted"\n' * 300, date=1_700_000_000 + number),
            coordination_scope="test",
        )
    rendered, _ = context_manager.get_recent_context(
        "discord", 1, 10, coordination_scope="test", max_chars=2_000, max_messages=6
    )
    assert len(rendered) <= 2_000
    assert len(rendered.splitlines()) == 6
    assert "(id:4)" in rendered.splitlines()[0]


def test_rollover_window_preserves_stable_prefix_and_never_mutates_older_lines() -> None:
    chat = UnifiedChat(1, "Group", "GROUP")
    user = UnifiedUser(10, "alex", "Alex", False)
    base_ts = 1_700_000_000.0

    for message_id in range(1, 51):
        context_manager.add_message_to_context(
            UnifiedMessage(
                "telegram", message_id, chat, user, text=f"Short message {message_id}", date=base_ts + message_id
            ),
            coordination_scope="test",
        )

    # First render at full 50-message buffer locks start_id=1.
    before_rollover, _ = context_manager.get_recent_context("telegram", 1, 999, coordination_scope="test")
    assert len(before_rollover.splitlines()) == 50

    # Message 51 evicts message 1 -> start_id advances once by stride (15) to keep subsequent turns stable.
    context_manager.add_message_to_context(
        UnifiedMessage("telegram", 51, chat, user, text="Short message 51", date=base_ts + 51),
        coordination_scope="test",
    )
    first, _ = context_manager.get_recent_context("telegram", 1, 999, coordination_scope="test")
    assert len(first.splitlines()) == 35

    context_manager.add_message_to_context(
        UnifiedMessage("telegram", 52, chat, user, text="Short message 52", date=base_ts + 52),
        coordination_scope="test",
    )
    second, _ = context_manager.get_recent_context("telegram", 1, 999, coordination_scope="test")
    assert second.startswith(first + "\n")
    assert len(second.splitlines()) == 36

    # Earlier messages skipped by the chunked window remain searchable in the 50-message store.
    trigger = UnifiedMessage("telegram", 999, chat, user, text="find old", date=base_ts + 60)
    matches = context_manager.search_chat_history(trigger, "Short message 8", coordination_scope="test")
    assert [m["message_id"] for m in matches] == ["8"]
    assert context_manager.get_chat_history_message(trigger, "8", coordination_scope="test")[0]["text"] == (
        "Short message 8"
    )

    # Flat per-message cap means a long message never shrinks when newer turns arrive.
    chat2 = UnifiedChat(2, "Long", "GROUP")
    for message_id in range(1, 10):
        context_manager.add_message_to_context(
            UnifiedMessage(
                "telegram",
                message_id,
                chat2,
                user,
                text=f"Msg {message_id}: " + "word " * 120,
                date=base_ts + message_id,
            ),
            coordination_scope="test",
        )
    turn1 = context_manager.get_recent_context("telegram", 2, 999, coordination_scope="test")[0]
    context_manager.add_message_to_context(
        UnifiedMessage("telegram", 10, chat2, user, text="Msg 10: " + "word " * 120, date=base_ts + 10),
        coordination_scope="test",
    )
    turn2 = context_manager.get_recent_context("telegram", 2, 999, coordination_scope="test")[0]
    assert turn2.startswith(turn1 + "\n")


def test_whatsapp_headers_compact_jids_and_keep_phone_searchable() -> None:
    chat = UnifiedChat("120363000@g.us", "Friends", "GROUP")
    nora = UnifiedUser("12025550111@s.whatsapp.net", "12025550111", "Nora", False)
    omar = UnifiedUser("12025550122@s.whatsapp.net", "12025550122", "Omar", False)
    lid_user = UnifiedUser("999888@lid", None, "Sam", False)

    msg1 = UnifiedMessage("whatsapp", "WA1", chat, nora, text="Where are we meeting?", date=1_700_000_001.0)
    msg2 = UnifiedMessage(
        "whatsapp",
        "WA2",
        chat,
        omar,
        text="East gate",
        reply_to_message_id="WA1",
        reply_to_message=msg1,
        entities=[UnifiedMessageEntity("MENTION", 0, 12, nora)],
        date=1_700_000_002.0,
    )
    msg3 = UnifiedMessage("whatsapp", "WA3", chat, lid_user, text="On my way", date=1_700_000_003.0)
    for item in (msg1, msg2, msg3):
        context_manager.add_message_to_context(item, coordination_scope="wa")

    rendered, _ = context_manager.get_recent_context("whatsapp", chat.id, "WA4", coordination_scope="wa")
    assert "@s.whatsapp.net" not in rendered
    assert "(@12025550111)" not in rendered
    assert "(id:WA2) Omar [u:12025550122] reply:WA1 to Nora [u:12025550111] mentions:12025550111" in rendered
    assert "Sam [u:999888@lid]" in rendered

    trigger = UnifiedMessage("whatsapp", "WA4", chat, nora, text="check", date=1_700_000_004.0)
    matches = context_manager.search_chat_history(
        trigger, "East gate", coordination_scope="wa", sender="12025550122"
    )
    assert [m["message_id"] for m in matches] == ["WA2"]


def test_telegram_username_mentions_extracted_with_utf16_offsets() -> None:
    chat = UnifiedChat(1, "Group", "GROUP")
    nora = UnifiedUser(15, "nora", "Nora", False)
    text = "🔥 @alex check this"
    msg = UnifiedMessage(
        "telegram",
        10,
        chat,
        nora,
        text=text,
        entities=[UnifiedMessageEntity("MENTION", 3, 5, None)],
        date=1_700_000_010.0,
    )
    context_manager.add_message_to_context(msg, coordination_scope="tg")
    assert context_manager.mentioned_users(msg) == ["@alex"]

    rendered, _ = context_manager.get_recent_context("telegram", 1, 11, coordination_scope="tg")
    assert "mentions:@alex" in rendered
