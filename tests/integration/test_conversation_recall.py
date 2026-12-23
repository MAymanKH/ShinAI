import json

import chromadb
import numpy as np
import pytest

from shin_ai.core.action_executor import save_interaction_memory
from shin_ai.core.chat_tools import dispatch_tool
from shin_ai.platforms.models import UnifiedChat, UnifiedMessage, UnifiedUser
from shin_ai.utils import memory, memory_lookup
from shin_ai.utils.memory_lookup import memory_lookup_tool


@pytest.mark.integration
@pytest.mark.asyncio
async def test_memory_lookup_uses_delivered_exchanges_and_respects_chat_scope(tmp_path, monkeypatch):
    collection = chromadb.PersistentClient(path=str(tmp_path)).get_or_create_collection("chat_memories")
    monkeypatch.setattr(memory, "_memory_collection", collection)

    class Embedder:
        async def encode(self, _text):
            return np.array([1.0, 0.0])

    monkeypatch.setattr(memory, "get_embedding_service", Embedder)
    monkeypatch.setattr(memory_lookup, "get_embedding_service", Embedder)
    chat = UnifiedChat(20, "Tuesday Club", "GROUP")
    sam = UnifiedUser(3, "SamWriter", "Sam Rivera", False)
    earlier = UnifiedMessage("telegram", 1, chat, sam, text="I organize our weekly watch parties.")
    await save_interaction_memory("telegram", earlier, ["I always enjoy those."], [], earlier.text, "")
    await memory.save_memory("telegram", 9, "SamWriter", "Unrelated private exchange", "ok", chat_id=99)
    await memory.save_memory(
        "telegram", 8, None, "I bring snacks.", "Good plan", chat_id=20, display_name="Pat"
    )
    other_chat = UnifiedChat(55, "Other club", "GROUP")

    # Current-chat lookup stays focused on the current chat when a match exists there.
    raw_result, _ = await dispatch_tool(
        "test",
        "memory_lookup_tool",
        {"usernames": ["samwriter"], "chat_scope": ("bad", 0), "unexpected": 1},
        (object(), earlier),
    )
    assert json.loads(raw_result)["count"] == 1
    assert "private exchange" not in raw_result

    # Explicit all_chats=True retrieves across chats on the platform.
    all_chats_result, _ = await dispatch_tool(
        "test", "memory_lookup_tool", {"usernames": ["samwriter"], "all_chats": True}, (object(), earlier)
    )
    assert json.loads(all_chats_result)["count"] == 2
    assert "private exchange" in all_chats_result

    # Lookup from another chat falls back across chats when the current chat has no match.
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
async def test_memory_recency_returns_newest_records_under_load(tmp_path, monkeypatch):
    import time

    collection = chromadb.PersistentClient(path=str(tmp_path)).get_or_create_collection("chat_memories")
    monkeypatch.setattr(memory, "_memory_collection", collection)

    base_ts = int(time.time()) - 3_600
    for i in range(60):
        collection.add(
            ids=[f"rec-{i:03d}"],
            documents=[f"Exchange #{i} from active group."],
            embeddings=[[1.0, 0.0]],
            metadatas=[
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
                }
            ],
        )

    lookup = json.loads(await memory_lookup_tool(usernames=["active_user"], chat_scope=("telegram", 20)))
    assert lookup["count"] == 4
    texts = [entry["text"] for entry in lookup["results"]]
    assert "Exchange #59" in texts[0]
    assert "Exchange #56" in texts[3]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_keyword_memory_lookup_encodes_once_per_query(tmp_path, monkeypatch):
    collection = chromadb.PersistentClient(path=str(tmp_path)).get_or_create_collection("chat_memories")
    monkeypatch.setattr(memory, "_memory_collection", collection)

    encoded: list[str] = []

    class Embedder:
        async def encode(self, text):
            encoded.append(text)
            return np.array([1.0, 0.0])

    monkeypatch.setattr(memory_lookup, "get_embedding_service", Embedder)
    collection.add(
        ids=["old-memory"],
        documents=["User (Sam) said: Watch that sci-fi movie.\nBot replied: Added to the list."],
        embeddings=[[1.0, 0.0]],
        metadatas=[{"platform": "telegram", "chat_id": "20", "timestamp": 1_000_000}],
    )

    lookup = json.loads(
        await memory_lookup_tool(keywords="sci-fi movie", chat_scope=("telegram", 20))
    )

    assert lookup["count"] == 1
    assert "sci-fi movie" in lookup["results"][0]["text"]
    assert encoded == ["query: sci-fi movie"]
