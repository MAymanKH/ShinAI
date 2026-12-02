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
    assert "weekly watch parties" in await recall(
        "how do u like the chat group tuesday club?", current_chat=other_chat
    )
    assert (
        await recall(
            "how do u like the chat group tuesday club?",
            sender=UnifiedUser(99, "visitor", "Visitor", False),
            current_chat=other_chat,
        )
        == ""
    )

    raw_result, _ = await dispatch_tool(
        "test", "memory_lookup_tool", {"usernames": ["samwriter"]}, (object(), earlier)
    )
    assert json.loads(raw_result)["count"] == 1
    assert "private exchange" not in raw_result
    lookup = json.loads(await memory_lookup_tool(usernames=["SAMWRITER"], chat_titles=["tuesday club"]))
    assert lookup["count"] == 1
    assert "weekly watch parties" in lookup["results"][0]["text"]
    assert "surrounding_interactions" not in lookup["results"][0]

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
