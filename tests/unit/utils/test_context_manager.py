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
