import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from shin_ai.coordination import SQLiteCoordinationStore
from shin_ai.platforms.models import UnifiedChat, UnifiedMessage, UnifiedUser
from shin_ai.services import replies
from shin_ai.utils import context_manager


def run(coro):
    return asyncio.run(coro)


def test_shutdown_flushes_and_releases_process_caches(monkeypatch) -> None:
    async def scenario() -> None:
        flushed: list[bool] = []

        async def fake_flush() -> None:
            flushed.append(True)

        async def wait_forever() -> None:
            await asyncio.Event().wait()

        monkeypatch.setattr(replies, "_flush_to_disk", fake_flush)
        replies._replies_cache = {"telegram_1": ["2"]}
        replies._replies_dirty = True
        replies._replies_revision = 1
        replies._next_message_watch["telegram_1"] = True
        replies._flush_task = asyncio.create_task(wait_forever())

        await replies.shutdown_replies_service()

        assert flushed == [True]
        assert replies._flush_task is None
        assert replies._replies_cache is None
        assert replies._replies_dirty is False
        assert replies._replies_revision == 0
        assert replies._next_message_watch == {}

    run(scenario())


def test_reply_chain_follows_ten_buffered_links_with_no_platform_fetch(monkeypatch):
    context_manager.reset_context_buffer()
    chat = UnifiedChat(20, "Test", "GROUP")
    sender = UnifiedUser(2, "alex", "Alex", False)
    platform = SimpleNamespace(coordination_scope="test", get_message=AsyncMock(return_value=None))
    for number in range(1, 11):
        context_manager.add_message_to_context(
            UnifiedMessage(
                "telegram",
                number,
                chat,
                sender,
                text=f"Start {number} " + "filler " * 150 + f" end {number}",
                reply_to_message_id=number - 1 if number > 1 else None,
            ),
            coordination_scope="test",
        )
    trigger = UnifiedMessage(
        "telegram", 11, chat, sender, text="What about the original?", reply_to_message_id=10
    )

    result = run(replies.resolve_reply_chain(trigger, platform))
    assert len(result.ancestors) == 10
    assert result.ancestors[0]["msg_id"] == 10
    assert result.ancestors[0]["text"].endswith("end 10")
    assert result.ancestors[-1]["msg_id"] == 1
    assert result.ancestors[-1]["text"].endswith("end 1")
    assert result.unavailable_ids == set()
    assert result.remote_lookups == 0
    platform.get_message.assert_not_awaited()

    # A quoted payload can contain text without retaining the quoted message's own link.
    trigger.reply_to_message = UnifiedMessage("telegram", 10, chat, sender, text="Quoted text")
    result = run(replies.resolve_reply_chain(trigger, platform))
    assert len(result.ancestors) == 10
    assert result.ancestors[-1]["text"].endswith("end 1")
    platform.get_message.assert_not_awaited()


def test_reply_chain_caps_uncached_fetches_and_marks_unavailable_tail(monkeypatch):
    context_manager.reset_context_buffer()
    chat = UnifiedChat(20, "Test", "GROUP")
    sender = UnifiedUser(2, "alex", "Alex", False)

    async def fetch(_chat_id, message_id):
        return UnifiedMessage(
            "telegram",
            message_id,
            chat,
            sender,
            text=f"Reply {message_id}",
            reply_to_message_id=message_id - 1,
        )

    platform = SimpleNamespace(coordination_scope="test", get_message=AsyncMock(side_effect=fetch))
    trigger = UnifiedMessage("telegram", 11, chat, sender, reply_to_message_id=10)
    result = run(replies.resolve_reply_chain(trigger, platform))
    assert [anc["msg_id"] for anc in result.ancestors] == [10, 9, 8, 7]
    assert result.remote_lookups == 4
    assert result.unavailable_ids == {"6"}
    assert platform.get_message.await_count == 4


def test_reply_state_is_shared_only_with_matching_credentials(
    monkeypatch,
    tmp_path,
) -> None:
    async def scenario() -> None:
        database_path = tmp_path / "coordination.sqlite3"
        sending_instance = SQLiteCoordinationStore(database_path, "shared")
        receiving_instance = SQLiteCoordinationStore(database_path, "shared")
        monkeypatch.setattr(replies, "_ensure_flush_task", lambda: None)

        try:
            await replies.save_reply(
                chat_id=20,
                message_id=99,
                platform="telegram",
                coordination_scope="telegram:same-credential",
                store=sending_instance,
            )

            incoming = UnifiedMessage(
                platform="telegram",
                id=100,
                chat=UnifiedChat(id=20, title="Test", type="GROUP"),
                from_user=UnifiedUser(
                    id=30,
                    username="user",
                    first_name="User",
                    is_self=False,
                ),
                text="reply",
                reply_to_message_id=99,
            )
            assert not await replies.check_reply_chain(
                incoming,
                coordination_scope="telegram:different-credential",
                store=receiving_instance,
            )

            # Simulate another process: its fast local caches do not contain the send.
            replies._replies_cache = {}
            replies._next_message_watch.clear()
            assert await replies.check_reply_chain(
                incoming,
                coordination_scope="telegram:same-credential",
                store=receiving_instance,
            )
            assert not await replies.check_reply_chain(
                incoming,
                coordination_scope="telegram:different-credential",
                store=receiving_instance,
            )
            assert await replies.check_and_clear_next_message_watch(
                "telegram",
                20,
                coordination_scope="telegram:same-credential",
                store=receiving_instance,
            )
            assert not await replies.check_and_clear_next_message_watch(
                "telegram",
                20,
                coordination_scope="telegram:same-credential",
                store=sending_instance,
            )
        finally:
            await sending_instance.close()
            await receiving_instance.close()

        replies._replies_cache = None
        replies._replies_dirty = False
        replies._replies_revision = 0

    run(scenario())


def test_format_reply_summary_collapses_multiline_and_bounds_body() -> None:
    summary = replies.format_reply_summary(
        [{"msg_id": 42, "user_name": "Alice", "text": "Line 1\nLine 2\t" + "x" * 500}],
        max_chars=40,
    )
    assert "\n" not in summary
    assert summary.startswith("Replying to #42 Alice: Line 1 Line 2 ")
    assert "…" in summary
    assert len(summary.removeprefix("Replying to #42 Alice: ")) == 40
    assert replies.format_reply_summary([]) == ""
