from shin_ai.platforms.models import (
    UnifiedChat,
    UnifiedMedia,
    UnifiedMessage,
    UnifiedMessageEntity,
    UnifiedUser,
)
from shin_ai.utils import context_manager
from shin_ai.utils.context_manager import ContextBuffer


def _entry(value: int) -> dict:
    return {"value": value}


def test_context_buffer_bounds_messages_and_chat_count() -> None:
    buffer = ContextBuffer(max_chats=2, messages_per_chat=2, ttl_seconds=60)

    buffer.append("a", _entry(1))
    buffer.append("a", _entry(2))
    buffer.append("a", _entry(3))
    buffer.append("b", _entry(4))
    buffer.append("c", _entry(5))

    assert buffer.snapshot("a") == []
    assert buffer.snapshot("b") == [_entry(4)]
    assert buffer.snapshot("c") == [_entry(5)]
    assert len(buffer) == 2


def test_context_buffer_refreshes_lru_on_read() -> None:
    buffer = ContextBuffer(max_chats=2, messages_per_chat=2, ttl_seconds=60)
    buffer.append("a", _entry(1))
    buffer.append("b", _entry(2))

    assert buffer.snapshot("a") == [_entry(1)]
    buffer.append("c", _entry(3))

    assert buffer.snapshot("a") == [_entry(1)]
    assert buffer.snapshot("b") == []


def test_context_buffer_expires_idle_chats() -> None:
    now = [0.0]
    buffer = ContextBuffer(
        max_chats=2,
        messages_per_chat=2,
        ttl_seconds=10,
        clock=lambda: now[0],
    )
    buffer.append("a", _entry(1))
    now[0] = 11

    assert buffer.snapshot("a") == []
    assert len(buffer) == 0


def test_context_buffer_stays_bounded_under_many_unique_chats() -> None:
    buffer = ContextBuffer(max_chats=128, messages_per_chat=10, ttl_seconds=60)

    for chat_index in range(10_000):
        buffer.append(f"chat-{chat_index}", _entry(chat_index))

    assert len(buffer) == 128
    assert buffer.snapshot("chat-0") == []
    assert buffer.snapshot("chat-9999") == [_entry(9_999)]


def test_context_buffer_caps_retained_text_per_message() -> None:
    buffer = ContextBuffer(
        max_chats=2,
        messages_per_chat=2,
        ttl_seconds=60,
        max_text_chars=5,
    )
    original = {"text": "123456789", "other": "preserved"}

    buffer.append("chat", original)

    assert buffer.snapshot("chat") == [{"text": "12345", "other": "preserved"}]
    assert original["text"] == "123456789"


def test_rendered_group_context_preserves_links_speakers_and_media_within_a_budget(monkeypatch):
    buffer = ContextBuffer(max_chats=2, messages_per_chat=50, ttl_seconds=60)
    monkeypatch.setattr(context_manager, "_context_buffer", buffer)
    chat = UnifiedChat(1, "Group", "GROUP")
    first_alex = UnifiedUser(10, None, "Alex", False)
    other_alex = UnifiedUser(11, None, "Alex", False)
    for message_id in range(1, 48):
        context_manager.add_message_to_context(
            UnifiedMessage(
                "discord",
                message_id,
                chat,
                first_alex,
                text="old message " * 330 + "Important suffix.",
            ),
            coordination_scope="test",
        )
    context_manager.add_message_to_context(
        UnifiedMessage("discord", 48, chat, first_alex, text="Which picture?"), coordination_scope="test"
    )
    context_manager.add_message_to_context(
        UnifiedMessage(
            "discord",
            49,
            chat,
            other_alex,
            text="This one",
            reply_to_message_id=48,
            photo=UnifiedMedia("PHOTO", "image"),
            audio=UnifiedMedia("AUDIO", "audio"),
            entities=[UnifiedMessageEntity("MENTION", 0, 4, first_alex)],
        ),
        coordination_scope="test",
    )

    rendered, ids = context_manager.get_recent_context("discord", 1, 50, coordination_scope="test")
    assert len(rendered) <= 12_000
    assert rendered.count("(id:") == 49
    assert "(id:1)" in rendered.splitlines()[0]
    assert "Important suffix." in rendered.splitlines()[0]
    assert "Alex [u:10]" in rendered
    assert '(id:49) Alex [u:11] reply:48 mentions:10 [photo, audio] "This one"' in rendered
    assert {"48", "49"} <= ids
    assert "1" not in ids
    assert len(buffer.snapshot(context_manager._get_chat_key("discord", 1, "test"))) == 49
    assert (
        context_manager.get_recent_audio_messages("discord", 1, coordination_scope="test")[0]["msg_id"] == 49
    )
    assert (
        context_manager.get_recent_media_messages("discord", 1, coordination_scope="test")[0]["msg_id"] == 49
    )


def test_preflight_keeps_six_turns_within_the_smaller_prompt_budget(monkeypatch):
    buffer = ContextBuffer(max_chats=2, messages_per_chat=50, ttl_seconds=60)
    monkeypatch.setattr(context_manager, "_context_buffer", buffer)
    chat = UnifiedChat(1, "Group", "GROUP")
    user = UnifiedUser(10, None, "Alex", False)
    for number in range(1, 10):
        context_manager.add_message_to_context(
            UnifiedMessage("discord", number, chat, user, text='"quoted"\n' * 300),
            coordination_scope="test",
        )
    rendered, _ = context_manager.get_recent_context(
        "discord", 1, 10, coordination_scope="test", max_chars=2_000, max_messages=6
    )
    assert len(rendered) <= 2_000
    assert len(rendered.splitlines()) == 6
    assert "(id:4)" in rendered.splitlines()[0]


def test_rollover_window_preserves_stable_prefix_across_consecutive_turns(monkeypatch):
    buffer = ContextBuffer(max_chats=2, messages_per_chat=50, ttl_seconds=60)
    monkeypatch.setattr(context_manager, "_context_buffer", buffer)
    chat = UnifiedChat(1, "Group", "GROUP")
    user = UnifiedUser(10, "alex", "Alex", False)

    for message_id in range(1, 52):
        context_manager.add_message_to_context(
            UnifiedMessage("telegram", message_id, chat, user, text=f"Short message {message_id}"),
            coordination_scope="test",
        )

    first, _ = context_manager.get_recent_context("telegram", 1, 999, coordination_scope="test")
    first_lines = first.splitlines()
    # After rollover at message 51, stride-aligned anchor drops the oldest stride once.
    assert len(first_lines) == 35

    context_manager.add_message_to_context(
        UnifiedMessage("telegram", 52, chat, user, text="Short message 52"),
        coordination_scope="test",
    )
    second, _ = context_manager.get_recent_context("telegram", 1, 999, coordination_scope="test")
    assert second.startswith(first + "\n")
    assert len(second.splitlines()) == 36

    # Earlier messages evicted from the anchored window remain searchable while in the buffer.
    trigger = UnifiedMessage("telegram", 999, chat, user, text="find old")
    matches = context_manager.search_chat_history(trigger, "Short message 8", coordination_scope="test")
    assert [m["message_id"] for m in matches] == ["8"]
    assert context_manager.get_chat_history_message(trigger, "8", coordination_scope="test")[0]["text"] == (
        "Short message 8"
    )


def test_over_budget_older_lines_stay_byte_identical_across_turns(monkeypatch):
    buffer = ContextBuffer(max_chats=2, messages_per_chat=50, ttl_seconds=60)
    monkeypatch.setattr(context_manager, "_context_buffer", buffer)
    chat = UnifiedChat(1, "Group", "GROUP")
    user = UnifiedUser(10, "alex", "Alex", False)

    for message_id in range(1, 35):
        context_manager.add_message_to_context(
            UnifiedMessage("telegram", message_id, chat, user, text=f"Msg {message_id}: " + "word " * 120),
            coordination_scope="test",
        )

    first_lines = context_manager.get_recent_context("telegram", 1, 999, coordination_scope="test")[
        0
    ].splitlines()
    context_manager.add_message_to_context(
        UnifiedMessage("telegram", 35, chat, user, text="Msg 35: " + "word " * 120),
        coordination_scope="test",
    )
    second_lines = context_manager.get_recent_context("telegram", 1, 999, coordination_scope="test")[
        0
    ].splitlines()
    # Everything before the 6-message expansion tail stays identical across consecutive turns.
    assert first_lines[:-6] == second_lines[: len(first_lines) - 6]


def test_whatsapp_headers_compact_jids_and_keep_phone_searchable(monkeypatch):
    buffer = ContextBuffer(max_chats=2, messages_per_chat=50, ttl_seconds=60)
    monkeypatch.setattr(context_manager, "_context_buffer", buffer)
    chat = UnifiedChat("120363000@g.us", "Friends", "GROUP")
    nora = UnifiedUser("12025550111@s.whatsapp.net", "12025550111", "Nora", False)
    omar = UnifiedUser("12025550122@s.whatsapp.net", "12025550122", "Omar", False)
    lid_user = UnifiedUser("999888@lid", None, "Sam", False)

    msg1 = UnifiedMessage("whatsapp", "WA1", chat, nora, text="Where are we meeting?")
    msg2 = UnifiedMessage(
        "whatsapp",
        "WA2",
        chat,
        omar,
        text="East gate",
        reply_to_message_id="WA1",
        reply_to_message=msg1,
        entities=[UnifiedMessageEntity("MENTION", 0, 12, nora)],
    )
    msg3 = UnifiedMessage("whatsapp", "WA3", chat, lid_user, text="On my way")
    for item in (msg1, msg2, msg3):
        context_manager.add_message_to_context(item, coordination_scope="wa")

    rendered, _ = context_manager.get_recent_context("whatsapp", chat.id, "WA4", coordination_scope="wa")
    assert "@s.whatsapp.net" not in rendered
    assert "(@12025550111)" not in rendered
    assert "(id:WA2) Omar [u:12025550122] reply:WA1 to Nora [u:12025550111] mentions:12025550111" in rendered
    assert "Sam [u:999888@lid]" in rendered

    trigger = UnifiedMessage("whatsapp", "WA4", chat, nora, text="check")
    matches = context_manager.search_chat_history(
        trigger, "East gate", coordination_scope="wa", sender="12025550122"
    )
    assert [m["message_id"] for m in matches] == ["WA2"]


def test_telegram_username_mentions_extracted_with_utf16_offsets(monkeypatch):
    buffer = ContextBuffer(max_chats=2, messages_per_chat=50, ttl_seconds=60)
    monkeypatch.setattr(context_manager, "_context_buffer", buffer)
    chat = UnifiedChat(1, "Group", "GROUP")
    nora = UnifiedUser(15, "nora", "Nora", False)
    # Leading surrogate-pair emoji takes 2 UTF-16 code units, so "@alex" starts at UTF-16 offset 3.
    text = "🔥 @alex check this"
    msg = UnifiedMessage(
        "telegram",
        10,
        chat,
        nora,
        text=text,
        entities=[UnifiedMessageEntity("MENTION", 3, 5, None)],
    )
    context_manager.add_message_to_context(msg, coordination_scope="tg")
    assert context_manager.mentioned_users(msg) == ["@alex"]

    rendered, _ = context_manager.get_recent_context("telegram", 1, 11, coordination_scope="tg")
    assert "mentions:@alex" in rendered


def test_merge_history_orders_overlapping_numeric_entries_and_preserves_live_content() -> None:
    buffer = ContextBuffer(max_chats=2, messages_per_chat=10, ttl_seconds=60)
    buffer.append(
        "tg_1",
        {"platform": "telegram", "msg_id": 2, "text": "live-2-rich", "timestamp": 100.0},
    )
    buffer.append(
        "tg_1",
        {"platform": "telegram", "msg_id": 4, "text": "live-4", "timestamp": 100.5},
    )

    # Known repro: merging fetched [1, 2, 3] into live [2, 4] must produce [1, 2, 3, 4],
    # not [1, 3, 2, 4], and must keep live content for ID 2.
    added = buffer.merge_history(
        "tg_1",
        [
            {"platform": "telegram", "msg_id": 1, "text": "fetched-1", "timestamp": 200.0},
            {"platform": "telegram", "msg_id": 2, "text": "fetched-2-stale", "timestamp": 200.1},
            {"platform": "telegram", "msg_id": 3, "text": "fetched-3", "timestamp": 200.2},
        ],
    )

    assert added == 2
    snap = buffer.snapshot("tg_1")
    assert [item["msg_id"] for item in snap] == [1, 2, 3, 4]
    assert snap[1]["text"] == "live-2-rich"


def test_merge_history_orders_overlapping_whatsapp_entries_and_preserves_anchors_and_scopes(
    monkeypatch,
) -> None:
    buffer = ContextBuffer(max_chats=4, messages_per_chat=6, ttl_seconds=60)
    monkeypatch.setattr(context_manager, "_context_buffer", buffer)

    # WhatsApp opaque IDs merge by timestamp and overlap position without losing live entries.
    buffer.append("wa_a", {"platform": "whatsapp", "msg_id": "WA2", "text": "live-2", "timestamp": 20.0})
    buffer.append("wa_a", {"platform": "whatsapp", "msg_id": "WA4", "text": "live-4", "timestamp": 40.0})
    added = buffer.merge_history(
        "wa_a",
        [
            {"platform": "whatsapp", "msg_id": "WA1", "text": "sync-1", "timestamp": 10.0},
            {"platform": "whatsapp", "msg_id": "WA2", "text": "sync-2-stale", "timestamp": 20.0},
            {"platform": "whatsapp", "msg_id": "WA3", "text": "sync-3", "timestamp": 30.0},
        ],
    )
    assert added == 2
    assert [(item["msg_id"], item["text"]) for item in buffer.snapshot("wa_a")] == [
        ("WA1", "sync-1"),
        ("WA2", "live-2"),
        ("WA3", "sync-3"),
        ("WA4", "live-4"),
    ]

    # Duplicate live append updates in place without creating duplicate IDs or disturbing anchor.
    buffer.set_render_anchor("wa_a", 2)
    buffer.append(
        "wa_a", {"platform": "whatsapp", "msg_id": "WA2", "text": "live-2-edited", "timestamp": 20.0}
    )
    assert [item["msg_id"] for item in buffer.snapshot("wa_a")] == ["WA1", "WA2", "WA3", "WA4"]
    assert buffer.snapshot("wa_a")[1]["text"] == "live-2-edited"
    _, anchor = buffer.snapshot_for_render("wa_a")
    assert anchor == 2

    # Merging an older entry preserves the anchor message (WA3) and enforces messages_per_chat.
    buffer.merge_history(
        "wa_a",
        [{"platform": "whatsapp", "msg_id": "WA0", "text": "sync-0", "timestamp": 5.0}],
    )
    sequenced, new_anchor = buffer.snapshot_for_render("wa_a")
    assert [item["msg_id"] for _, item in sequenced] == ["WA0", "WA1", "WA2", "WA3", "WA4"]
    assert sequenced[new_anchor][1]["msg_id"] == "WA3"

    # Separate credential scopes remain isolated.
    chat = UnifiedChat(1, "Group", "GROUP")
    user = UnifiedUser(10, "alex", "Alex", False)
    context_manager.add_message_to_context(
        UnifiedMessage("telegram", 1, chat, user, text="scope A"), coordination_scope="telegram:aaa"
    )
    context_manager.add_message_to_context(
        UnifiedMessage("telegram", 1, chat, user, text="scope B"), coordination_scope="telegram:bbb"
    )
    assert (
        context_manager.buffered_chat_messages("telegram", 1, coordination_scope="telegram:aaa")[0]["text"]
        == "scope A"
    )
    assert (
        context_manager.buffered_chat_messages("telegram", 1, coordination_scope="telegram:bbb")[0]["text"]
        == "scope B"
    )
