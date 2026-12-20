import json

import chromadb
import numpy as np
import pytest

from shin_ai.core import handler
from shin_ai.core.action_executor import save_interaction_memory
from shin_ai.core.chat_tools import dispatch_tool
from shin_ai.platforms.models import UnifiedChat, UnifiedMessage, UnifiedUser
from shin_ai.utils import memory
from shin_ai.utils.memory_lookup import memory_lookup_tool


@pytest.mark.integration
@pytest.mark.asyncio
async def test_recall_uses_delivered_exchanges_and_respects_chat_scope(tmp_path, monkeypatch):
    collection = chromadb.PersistentClient(path=str(tmp_path)).get_or_create_collection("chat_memories")
    monkeypatch.setattr(memory, "_memory_collection", collection)

    class Embedder:
        async def encode(self, _text):
            return np.array([1.0, 0.0])

    monkeypatch.setattr(memory, "get_embedding_service", Embedder)
    chat = UnifiedChat(20, "Tuesday Club", "GROUP")
    sam = UnifiedUser(3, "SamWriter", "Sam Rivera", False)
    earlier = UnifiedMessage("telegram", 1, chat, sam, text="I organize our weekly watch parties.")
    await save_interaction_memory("telegram", earlier, ["I always enjoy those."], [], earlier.text, "")
    await memory.save_memory("telegram", 9, "SamWriter", "Unrelated private exchange", "ok", chat_id=99)
    await memory.save_memory(
        "telegram", 8, None, "I bring snacks.", "Good plan", chat_id=20, display_name="Pat"
    )

    async def recall(text, sender=sam, current_chat=chat):
        msg = UnifiedMessage("telegram", 2, current_chat, sender, text=text)
        return await handler._get_memory_section(text, msg)

    for text in ("who is @SAMWRITER?", "who is Sam Rivera?", "مين Sam Rivera؟", "do you know me?"):
        evidence = await recall(text)
        assert "weekly watch parties" in evidence
        assert "private exchange" not in evidence
    assert "I bring snacks" in await recall("who is Pat?")
    assert "weekly watch parties" in await recall("how do u like the chat group Tuesday Club?")
    assert "weekly watch parties" in await recall("what do you think of this group?")
    assert await recall("what do you think of Another Club?") == ""
    assert await recall("who is Unknown Person?") == ""
    assert await recall("who is Unknown?") == ""
    collection.add(
        ids=["legacy-missing-username"],
        documents=["An exchange stored with the old username placeholder."],
        embeddings=[[1.0, 0.0]],
        metadatas=[{"platform": "telegram", "chat_id": "20", "user_id": "87", "username": "Unknown"}],
    )
    assert await recall("who is Unknown?") == ""
    other_chat = UnifiedChat(55, "Other club", "GROUP")
    # Cross-chat recall works for named groups (with or without a "group" prefix) and any requester.
    assert "weekly watch parties" in await recall(
        "how do u like the chat group tuesday club?", current_chat=other_chat
    )
    assert "weekly watch parties" in await recall(
        "what do you think of Tuesday Club?",
        sender=UnifiedUser(99, "visitor", "Visitor", False),
        current_chat=other_chat,
    )
    # Cross-chat person recall works when the person has no exchanges in the current chat.
    assert "I bring snacks" in await recall("who is Pat?", current_chat=other_chat)
    # Opinion questions without a group prefix fall back to person familiarity.
    assert "I bring snacks" in await recall("what do you think of Pat?")
    # Conversational trailing fillers in English and Arabic still match cleanly.
    assert "I bring snacks" in await recall("@shin who is Pat in this group?")
    assert "I bring snacks" in await recall("يالبوت مين Pat ده؟")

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
    assert "deploy scripts" in await recall("who is Mira Haddad?")
    assert "deploy scripts" in await recall("who is Mira?")

    # Legacy record missing user_id does not raise KeyError during collision check.
    collection.add(
        ids=["legacy-no-user-id"],
        documents=["Legacy exchange for GhostUser."],
        embeddings=[[1.0, 0.0]],
        metadatas=[{"platform": "telegram", "chat_id": "20", "username": "GhostUser", "timestamp": 10}],
    )
    assert "Legacy exchange for GhostUser." in await recall("who is GhostUser?")

    await memory.save_memory(
        "telegram", 7, "AnotherSam", "Another person", "ok", chat_id=20, display_name="Sam Rivera"
    )
    assert "More than one participant" in await recall("who is Sam Rivera?")

    await memory.save_memory(
        "telegram", 88, "Unknown", "I play guitar.", "Nice.", chat_id=20, display_name="Lina"
    )
    evidence = await recall("who is Unknown?")
    assert "I play guitar." in evidence
    assert "I bring snacks." not in evidence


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

    familiarity = await memory.retrieve_familiarity("telegram", 20, person="active_user")
    assert len(familiarity) == 3
    assert "Exchange #59" in familiarity[0]
    assert "Exchange #58" in familiarity[1]
    assert "Exchange #57" in familiarity[2]

    lookup = json.loads(await memory_lookup_tool(usernames=["active_user"], chat_scope=("telegram", 20)))
    assert lookup["count"] == 4
    texts = [entry["text"] for entry in lookup["results"]]
    assert "Exchange #59" in texts[0]
    assert "Exchange #56" in texts[3]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_semantic_recall_ignores_temporal_words_and_encodes_once(tmp_path, monkeypatch):
    collection = chromadb.PersistentClient(path=str(tmp_path)).get_or_create_collection("chat_memories")
    monkeypatch.setattr(memory, "_memory_collection", collection)

    encoded: list[str] = []

    class Embedder:
        async def encode(self, text):
            encoded.append(text)
            return np.array([1.0, 0.0])

    monkeypatch.setattr(memory, "get_embedding_service", Embedder)
    collection.add(
        ids=["old-memory"],
        documents=["User (Sam) said: Watch that sci-fi movie.\nBot replied: Added to the list."],
        embeddings=[[1.0, 0.0]],
        metadatas=[{"platform": "telegram", "chat_id": "20", "timestamp": 1_000_000}],
    )

    memories = await memory.retrieve_memories(
        "remember that movie? I watched it today", platform="telegram", chat_id=20
    )

    assert len(memories) == 1
    assert "sci-fi movie" in memories[0]
    assert encoded == ["query: remember that movie? I watched it today"]
