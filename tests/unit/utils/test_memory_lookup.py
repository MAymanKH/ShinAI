import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from shin_ai.utils import memory_lookup
from shin_ai.utils.db import Memory


@pytest.mark.asyncio
async def test_search_rechecks_scope_and_scores_before_reranking(memory_archive, monkeypatch):
    memory_archive.insert(
        [
            Memory(
                key,
                key,
                {"timestamp": i, "platform": "telegram", "chat_id": chat},
                "",
                np.array([1, 0], dtype="<f4").tobytes(),
            )
            for i, (key, chat) in enumerate([("best", "20"), ("weak", "20"), ("private", "30")])
        ]
    )
    index = SimpleNamespace(
        available=True, search=AsyncMock(return_value=[("private", 1), ("weak", 0.5), ("best", 0.9)])
    )
    monkeypatch.setattr(memory_lookup, "get_index", lambda: index)
    monkeypatch.setattr(
        memory_lookup,
        "get_embedding_service",
        lambda: SimpleNamespace(encode=AsyncMock(return_value=np.array([1.0, 0.0]))),
    )
    result = json.loads(await memory_lookup.memory_lookup_tool(keywords="query", chat_scope=("telegram", 20)))
    assert [row["text"] for row in result["results"]] == ["best"]


@pytest.mark.asyncio
async def test_cooldown_falls_back_to_name_without_embedding(memory_archive, monkeypatch):
    memory_archive.insert([Memory("a", "reply", {"username": "Sam"}, "", bytes(8))])
    monkeypatch.setattr(memory_lookup, "get_index", lambda: SimpleNamespace(available=False))
    monkeypatch.setattr(memory_lookup, "get_embedding_service", lambda: pytest.fail("should skip embedding"))
    result = json.loads(await memory_lookup.memory_lookup_tool(keywords="query", usernames=["Sam"]))
    assert result["results"][0]["text"] == "reply"
    assert "unavailable" in json.loads(await memory_lookup.memory_lookup_tool(keywords="query"))["error"]
