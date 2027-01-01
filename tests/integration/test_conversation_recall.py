import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from shin_ai.core.action_executor import save_interaction_memory
from shin_ai.core.chat_tools import dispatch_tool
from shin_ai.platforms.models import UnifiedChat, UnifiedMessage, UnifiedUser
from shin_ai.utils import memory, memory_lookup
from shin_ai.utils.db import Memory
from shin_ai.utils.memory_lookup import memory_lookup_tool


@pytest.mark.integration
@pytest.mark.asyncio
async def test_memory_lookup_uses_delivered_exchanges_and_respects_chat_scope(tmp_path, monkeypatch):
    chat = UnifiedChat(20, "Tuesday Club", "GROUP")
    sam = UnifiedUser(3, "SamWriter", "Sam Rivera", False)
    earlier = UnifiedMessage("telegram", 1, chat, sam, text="I organize our weekly watch parties.")
    await save_interaction_memory("telegram", earlier, ["I always enjoy those."], [], earlier.text, "")
    await memory.save_memory(
        "telegram", 9, "SamWriter", "Public group note", "ok", chat_id=77, chat_type="GROUP"
    )
    await memory.save_memory(
        "telegram", 9, "SamWriter", "Private exchange", "ok", chat_id=99, chat_type="PRIVATE"
    )
    await memory.save_memory("telegram", 9, "SamWriter", "Legacy untyped", "ok", chat_id=88)
    await memory.save_memory(
        "telegram", 8, None, "I bring snacks.", "Good plan", chat_id=20, chat_type="GROUP", display_name="Pat"
    )
    other_chat = UnifiedChat(55, "Other club", "GROUP")

    # Current-chat lookup stays focused on the current chat and ignores spoofed scope args.
    raw_result, _ = await dispatch_tool(
        "test",
        "memory_lookup_tool",
        {"usernames": ["samwriter"], "chat_scope": ("bad", 0)},
        (object(), earlier),
    )
    assert json.loads(raw_result)["count"] == 1
    assert "Private exchange" not in raw_result

    # Empty/@-only or non-list chat_titles through dispatch_tool must not drop scoping or leak platform-wide.
    blank_title_result, _ = await dispatch_tool(
        "test",
        "memory_lookup_tool",
        {"chat_titles": ["@", " "], "platform": "telegram"},
        (object(), UnifiedMessage("telegram", 4, other_chat, sam, text="hi")),
    )
    assert "error" in json.loads(blank_title_result)

    non_list_title_result, _ = await dispatch_tool(
        "test",
        "memory_lookup_tool",
        {"chat_titles": 123, "platform": "telegram"},
        (object(), UnifiedMessage("telegram", 4, other_chat, sam, text="hi")),
    )
    assert "error" in json.loads(non_list_title_result)

    # Explicit all_chats=True retrieves across all chats (groups, DMs, and legacy untyped records)
    # and includes chat_type so the LLM can judge discretion.
    all_chats_result, _ = await dispatch_tool(
        "test", "memory_lookup_tool", {"usernames": ["samwriter"], "all_chats": True}, (object(), earlier)
    )
    parsed_all = json.loads(all_chats_result)
    assert parsed_all["count"] == 4
    assert "Public group note" in all_chats_result
    assert "Private exchange" in all_chats_result
    assert "Legacy untyped" in all_chats_result
    chat_types = {row["chat_type"] for row in parsed_all["results"]}
    assert {"GROUP", "PRIVATE", "Unknown"} <= chat_types

    # Lookup from another chat falls back across all chats when the current chat has no match.
    other_msg = UnifiedMessage("telegram", 5, other_chat, sam, text="check pat")
    fallback_result, _ = await dispatch_tool(
        "test", "memory_lookup_tool", {"usernames": ["Pat"]}, (object(), other_msg)
    )
    assert json.loads(fallback_result)["count"] == 1
    assert "I bring snacks" in fallback_result

    lookup = json.loads(await memory_lookup_tool(usernames=["SAMWRITER"], chat_titles=["tuesday club"]))
    assert lookup["count"] == 1
    assert "weekly watch parties" in lookup["results"][0]["text"]
    assert "surrounding_interactions" not in lookup["results"][0]

    # Telegram first_name + last_name matches both full name and first name.
    split_user = UnifiedUser(44, "mira_dev", "Mira", False, last_name="Haddad")
    split_msg = UnifiedMessage("telegram", 6, chat, split_user, text="I maintain the deploy scripts.")
    await save_interaction_memory("telegram", split_msg, ["Good to know."], [], split_msg.text, "")
    full_lookup = json.loads(await memory_lookup_tool(usernames=["Mira Haddad"], chat_scope=("telegram", 20)))
    first_lookup = json.loads(await memory_lookup_tool(usernames=["Mira"], chat_scope=("telegram", 20)))
    assert "deploy scripts" in full_lookup["results"][0]["text"]
    assert "deploy scripts" in first_lookup["results"][0]["text"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_memory_recency_returns_newest_records_under_load(memory_archive):
    import time

    base_ts = int(time.time()) - 3_600
    for i in range(60):
        memory_archive.insert(
            [
                Memory(
                    f"rec-{i:03d}",
                    f"Exchange #{i} from active group.",
                    {
                        "platform": "telegram",
                        "chat_id": "20",
                        "chat_title": "Busy Group",
                        "chat_title_normalized": "busy group",
                        "chat_type": "GROUP",
                        "user_id": "7",
                        "username": "active_user",
                        "username_normalized": "active_user",
                        "timestamp": base_ts + i * 10,
                        "date_string": f"2026-12-03 10:{i:02d}:00 UTC",
                    },
                    "passage",
                )
            ]
        )

    lookup = json.loads(await memory_lookup_tool(usernames=["active_user"], chat_scope=("telegram", 20)))
    assert lookup["count"] == 4
    texts = [entry["text"] for entry in lookup["results"]]
    assert "Exchange #59" in texts[0]
    assert "Exchange #56" in texts[3]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_keyword_memory_lookup_encodes_once_per_query(memory_archive, monkeypatch):
    index = SimpleNamespace(
        available=True,
        ensure_search_collection=AsyncMock(),
        search=AsyncMock(return_value=[("old-memory", 1.0)]),
    )
    monkeypatch.setattr(memory_lookup, "get_index", lambda: index)
    encoded: list[str] = []

    class Embedder:
        async def encode_query(self, text):
            encoded.append(text)
            return np.array([1.0, 0.0])

    monkeypatch.setattr(memory_lookup, "get_embedding_service", Embedder)
    memory_archive.insert(
        [
            Memory(
                "old-memory",
                "User (Sam) said: Watch that sci-fi movie.\nBot replied: Added to the list.",
                {"platform": "telegram", "chat_id": "20", "timestamp": 1000000},
                "passage",
                np.array([1, 0], dtype="<f4").tobytes(),
            ),
            Memory(
                "adjacent", "seen after", {"platform": "telegram", "chat_id": "20", "timestamp": 1000001}, ""
            ),
        ]
    )
    lookup = json.loads(
        await memory_lookup_tool(
            keywords="sci-fi movie", chat_scope=("telegram", 20), include_surrounding=True
        )
    )

    assert lookup["count"] == 1
    assert "sci-fi movie" in lookup["results"][0]["text"]
    assert lookup["results"][0]["surrounding_interactions"][0]["text"] == "seen after"
    assert encoded == ["sci-fi movie"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_surrounding_matches_exact_exchange_in_busy_chat(memory_archive):
    def entry(key, timestamp, chat="20", platform="telegram"):
        meta = {"platform": platform, "chat_id": chat, "timestamp": timestamp, "username": key}
        return Memory(key, key, meta, "passage")

    memory_archive.insert(
        [
            entry("previous", 1000000),
            entry("unrelated", 1000000, chat="50"),
            entry("target", 1000000),
            entry("elsewhere", 1000000, platform="discord"),
            entry("following", 1000000),
            *(entry(f"later-{i}", 1000001 + i) for i in range(501)),
            entry("isolated", 1200000),
        ]
    )
    for name, expected in (("target", ["previous", "following"]), ("isolated", [])):
        response = await memory_lookup_tool(
            usernames=[name], chat_scope=("telegram", 20), include_surrounding=True
        )
        (result,) = json.loads(response)["results"]
        assert [row["text"] for row in result["surrounding_interactions"]] == expected
        assert "rowid" not in result and "timestamp_epoch" not in result


@pytest.mark.integration
@pytest.mark.asyncio
async def test_save_memory_embeds_bounded_reply_context_and_preserves_plain_exchanges(memory_archive):
    from shin_ai.services.replies import format_reply_summary

    chat = UnifiedChat(20, "Dev Team", "GROUP")
    bob = UnifiedUser(5, "bob", "Bob", False)
    reply_summary = format_reply_summary(
        [
            {
                "msg_id": 91,
                "user_name": "Alice",
                "text": "Let's migrate the Postgres cluster on Friday\nwith zero downtime.",
            }
        ]
    )
    reply_msg = UnifiedMessage("telegram", 92, chat, bob, text="Count me in!")
    await save_interaction_memory(
        "telegram", reply_msg, ["See you Friday."], [], reply_msg.text, reply_summary
    )

    plain_msg = UnifiedMessage("telegram", 93, chat, bob, text="Good morning")
    await save_interaction_memory("telegram", plain_msg, ["Morning!"], [], plain_msg.text, "   ")

    oversized_context = "Replying to #94 Alice: " + ("notes\n" * 120) + "tail-marker"
    await memory.save_memory(
        "telegram",
        5,
        "bob",
        "Agreed",
        "Done",
        context=oversized_context,
        chat_id=20,
        chat_title="Dev Team",
        display_name="Bob",
    )

    records = memory_archive.pending(10)
    assert len(records) == 3

    replied, plain, bounded = records
    assert replied.passage == (
        "User (Bob) said: Count me in!\n"
        "Bot replied: See you Friday.\n"
        "Context: Replying to #91 Alice: Let's migrate the Postgres cluster on Friday with zero downtime."
    )
    assert "Context: Replying to #91 Alice:" in replied.document

    assert plain.passage == "User (Bob) said: Good morning\nBot replied: Morning!"
    assert "\nContext:" not in plain.document

    context_line = bounded.passage.splitlines()[-1]
    assert context_line.startswith("Context: Replying to #94 Alice: ")
    assert context_line.endswith("tail-marker")
    assert len(context_line.removeprefix("Context: ")) <= memory._MAX_SEARCHABLE_CONTEXT_CHARS
