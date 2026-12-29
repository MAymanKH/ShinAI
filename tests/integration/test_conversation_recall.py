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
        "telegram",
        9,
        "SamWriter",
        "Public book club exchange",
        "Sounds fun",
        chat_id=77,
        chat_title="Book Club",
        chat_type="GROUP",
    )
    await memory.save_memory(
        "telegram",
        9,
        "SamWriter",
        "Private DM secret",
        "ok",
        chat_id=99,
        chat_title="Private Chat",
        chat_type="PRIVATE",
    )
    await memory.save_memory(
        "telegram",
        9,
        "SamWriter",
        "Legacy untyped exchange",
        "ok",
        chat_id=88,
        chat_title="Old Chat",
    )
    await memory.save_memory(
        "telegram",
        8,
        None,
        "I bring snacks.",
        "Good plan",
        chat_id=20,
        chat_title="Tuesday Club",
        chat_type="GROUP",
        display_name="Pat",
    )
    await memory.save_memory(
        "telegram",
        8,
        None,
        "Private Pat DM",
        "Got it",
        chat_id=101,
        chat_title="Private Chat",
        chat_type="PRIVATE",
        display_name="Pat",
    )
    other_chat = UnifiedChat(55, "Other club", "GROUP")

    # Current-chat lookup stays focused on the current chat and ignores spoofed scope args.
    raw_result, _ = await dispatch_tool(
        "test",
        "memory_lookup_tool",
        {
            "usernames": ["samwriter"],
            "chat_scope": ("bad", 0),
            "viewer_scope": ("telegram", 99),
            "unexpected": 1,
        },
        (object(), earlier),
    )
    assert json.loads(raw_result)["count"] == 1
    assert "weekly watch parties" in raw_result
    assert "Private DM secret" not in raw_result
    assert "Legacy untyped exchange" not in raw_result

    # Explicit all_chats=True retrieves current chat and known public groups, never private or legacy chats.
    all_chats_result, _ = await dispatch_tool(
        "test",
        "memory_lookup_tool",
        {"usernames": ["samwriter"], "all_chats": True, "viewer_scope": ("telegram", 99)},
        (object(), earlier),
    )
    assert json.loads(all_chats_result)["count"] == 2
    assert "weekly watch parties" in all_chats_result
    assert "Public book club exchange" in all_chats_result
    assert "Private DM secret" not in all_chats_result
    assert "Legacy untyped exchange" not in all_chats_result

    # Explicit chat_titles works for public groups but cannot reach another chat's private DM.
    book_club_result, _ = await dispatch_tool(
        "test", "memory_lookup_tool", {"chat_titles": ["Book Club"]}, (object(), earlier)
    )
    assert json.loads(book_club_result)["count"] == 1
    assert "Public book club exchange" in book_club_result

    private_title_result, _ = await dispatch_tool(
        "test", "memory_lookup_tool", {"chat_titles": ["Private Chat"]}, (object(), earlier)
    )
    assert json.loads(private_title_result)["results"] == []

    # Cross-chat fallback from another chat returns public group hits and hides private DMs.
    other_msg = UnifiedMessage("telegram", 5, other_chat, sam, text="check pat")
    fallback_result, _ = await dispatch_tool(
        "test", "memory_lookup_tool", {"usernames": ["Pat"]}, (object(), other_msg)
    )
    assert json.loads(fallback_result)["count"] == 1
    assert "I bring snacks" in fallback_result
    assert "Private Pat DM" not in fallback_result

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
async def test_private_chat_recalls_own_history_and_blocks_other_private_and_legacy_chats(memory_archive):
    memory_archive.insert(
        [
            Memory(
                "own-dm-1",
                "My DM note about travel",
                {
                    "platform": "telegram",
                    "chat_id": "99",
                    "chat_title": "Private Chat",
                    "chat_type": "PRIVATE",
                    "username": "sam",
                    "timestamp": 1000,
                },
                "passage",
            ),
            Memory(
                "own-dm-legacy",
                "My legacy DM neighbor",
                {
                    "platform": "telegram",
                    "chat_id": "99",
                    "timestamp": 1001,
                },
                "passage",
            ),
            Memory(
                "other-tg-dm",
                "Someone else TG DM",
                {
                    "platform": "telegram",
                    "chat_id": "101",
                    "chat_title": "Private Chat",
                    "chat_type": "PRIVATE",
                    "username": "sam",
                    "timestamp": 1002,
                },
                "passage",
            ),
            Memory(
                "same-id-discord-dm",
                "Discord DM with same chat_id",
                {
                    "platform": "discord",
                    "chat_id": "99",
                    "chat_title": "Private Chat",
                    "chat_type": "PRIVATE",
                    "username": "sam",
                    "timestamp": 1003,
                },
                "passage",
            ),
            Memory(
                "discord-group",
                "Discord public channel",
                {
                    "platform": "discord",
                    "chat_id": "500",
                    "chat_title": "General",
                    "chat_type": "GROUP",
                    "username": "sam",
                    "timestamp": 1004,
                },
                "passage",
            ),
            Memory(
                "tg-supergroup",
                "Telegram supergroup chat",
                {
                    "platform": "telegram",
                    "chat_id": "-1001",
                    "chat_title": "Devs",
                    "chat_type": "SUPERGROUP",
                    "username": "sam",
                    "timestamp": 1005,
                },
                "passage",
            ),
            Memory(
                "other-legacy",
                "Other legacy untyped chat",
                {
                    "platform": "discord",
                    "chat_id": "501",
                    "username": "sam",
                    "timestamp": 1006,
                },
                "passage",
            ),
        ]
    )

    own_dm = UnifiedMessage(
        "telegram",
        10,
        UnifiedChat(99, "Private Chat", "PRIVATE"),
        UnifiedUser(3, "sam", "Sam", False),
        text="check",
    )

    # Current DM sees its own typed history and legacy neighbor in surrounding_interactions.
    local_raw, _ = await dispatch_tool(
        "test",
        "memory_lookup_tool",
        {"usernames": ["sam"], "include_surrounding": True},
        (object(), own_dm),
    )
    local_payload = json.loads(local_raw)
    assert [row["text"] for row in local_payload["results"]] == ["My DM note about travel"]
    assert [row["text"] for row in local_payload["results"][0]["surrounding_interactions"]] == [
        "My legacy DM neighbor"
    ]

    # all_chats=True sees own DM and known public groups, never other DMs or legacy chats.
    all_raw, _ = await dispatch_tool(
        "test",
        "memory_lookup_tool",
        {"usernames": ["sam"], "all_chats": True, "limit": 8},
        (object(), own_dm),
    )
    all_texts = [row["text"] for row in json.loads(all_raw)["results"]]
    assert set(all_texts) == {
        "My DM note about travel",
        "Discord public channel",
        "Telegram supergroup chat",
    }

    # Explicit cross-platform filter only returns public groups on Discord, not same-chat_id Discord DM.
    discord_raw, _ = await dispatch_tool(
        "test",
        "memory_lookup_tool",
        {"platform": "discord", "usernames": ["sam"]},
        (object(), own_dm),
    )
    assert [row["text"] for row in json.loads(discord_raw)["results"]] == ["Discord public channel"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_semantic_recall_rejects_spoofed_qdrant_hits_and_filters_neighbors(memory_archive, monkeypatch):
    vec = np.array([1.0, 0.0], dtype="<f4").tobytes()
    memory_archive.insert(
        [
            Memory(
                "private-dm",
                "Private DM hit",
                {
                    "platform": "telegram",
                    "chat_id": "99",
                    "chat_type": "PRIVATE",
                    "username": "sam",
                    "timestamp": 2000,
                },
                "passage",
                vec,
            ),
            Memory(
                "legacy-other",
                "Legacy untyped hit",
                {
                    "platform": "telegram",
                    "chat_id": "88",
                    "username": "sam",
                    "timestamp": 2001,
                },
                "passage",
                vec,
            ),
            Memory(
                "group-legacy-neighbor",
                "Legacy untyped neighbor in group",
                {
                    "platform": "telegram",
                    "chat_id": "77",
                    "timestamp": 2001,
                },
                "passage",
                vec,
            ),
            Memory(
                "public-group",
                "Public group hit",
                {
                    "platform": "telegram",
                    "chat_id": "77",
                    "chat_type": "GROUP",
                    "username": "sam",
                    "timestamp": 2002,
                },
                "passage",
                vec,
            ),
            Memory(
                "group-public-neighbor",
                "Public group neighbor",
                {
                    "platform": "telegram",
                    "chat_id": "77",
                    "chat_type": "GROUP",
                    "timestamp": 2003,
                },
                "passage",
                vec,
            ),
        ]
    )
    # Qdrant returns spoofed/stale private and legacy IDs alongside a public group ID.
    index = SimpleNamespace(
        available=True,
        search=AsyncMock(return_value=[("private-dm", 1.0), ("legacy-other", 0.99), ("public-group", 0.95)]),
    )
    monkeypatch.setattr(memory_lookup, "get_index", lambda: index)
    monkeypatch.setattr(
        memory_lookup,
        "get_embedding_service",
        lambda: SimpleNamespace(encode=AsyncMock(return_value=np.array([1.0, 0.0]))),
    )

    # Automatic keyword fallback from empty chat 55 rejects private/legacy hits and legacy neighbors.
    payload = json.loads(
        await memory_lookup_tool(
            keywords="secret topic",
            chat_scope=("telegram", 55),
            viewer_scope=("telegram", 55),
            include_surrounding=True,
        )
    )
    assert [row["text"] for row in payload["results"]] == ["Public group hit"]
    assert [row["text"] for row in payload["results"][0]["surrounding_interactions"]] == [
        "Public group neighbor"
    ]
    # Second Qdrant call (cross-chat fallback) must not require chat_type to exist on legacy points.
    fallback_filter = index.search.await_args_list[1].args[1]
    assert "must_not" in json.dumps(fallback_filter)
    assert "GROUP" not in json.dumps(fallback_filter)

    # When Qdrant is in cooldown, metadata fallback for usernames still blocks private and legacy chats.
    monkeypatch.setattr(memory_lookup, "get_index", lambda: SimpleNamespace(available=False))
    cooldown_payload = json.loads(
        await memory_lookup_tool(
            keywords="secret topic",
            usernames=["sam"],
            all_chats=True,
            viewer_scope=("telegram", 55),
        )
    )
    assert [row["text"] for row in cooldown_payload["results"]] == ["Public group hit"]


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
    index = SimpleNamespace(available=True, search=AsyncMock(return_value=[("old-memory", 1.0)]))
    monkeypatch.setattr(memory_lookup, "get_index", lambda: index)
    encoded: list[str] = []

    class Embedder:
        async def encode(self, text):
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
    assert encoded == ["query: sci-fi movie"]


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
