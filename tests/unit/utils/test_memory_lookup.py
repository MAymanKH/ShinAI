import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from shin_ai.utils import memory_lookup
from shin_ai.utils.db import Memory
from shin_ai.utils.memory_lookup_filters import sort_memory_results_by_timestamp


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


def test_sort_memory_results_by_timestamp_handles_mixed_types():
    rows = [
        ("nine", {"timestamp": "9"}, 1),
        ("invalid", {"timestamp": "invalid"}, 2),
        ("eleven", {"timestamp": 11, "date_string": "1970-01-01 00:00:11 UTC"}, 3),
        ("zero", {"timestamp": 0}, 4),
        ("float_ts", {"timestamp": 10.8}, 5),
        ("missing", {}, 6),
        ("twelve", {"timestamp": "12"}, 7),
        ("bool_ts", {"timestamp": True}, 8),
    ]
    sorted_rows = sort_memory_results_by_timestamp(rows)
    assert [row["text"] for row in sorted_rows] == [
        "twelve",
        "eleven",
        "float_ts",
        "nine",
        "zero",
        "invalid",
        "missing",
        "bool_ts",
    ]
    assert [row["timestamp_epoch"] for row in sorted_rows] == [12, 11, 10, 9, 0, 0, 0, 0]
    assert all(type(row["timestamp_epoch"]) is int for row in sorted_rows)
    assert sorted_rows[0]["timestamp"] == "12"
    assert sorted_rows[1]["timestamp"] == "1970-01-01 00:00:11 UTC"
    assert sorted_rows[6]["timestamp"] == "Unknown"


@pytest.mark.asyncio
async def test_memory_lookup_handles_mixed_timestamps_ranges_and_neighbors(memory_archive):
    memory_archive.insert(
        [
            Memory("nine", "nine", {"platform": "telegram", "chat_id": "20", "timestamp": "9"}, ""),
            Memory("ten", "ten", {"platform": "telegram", "chat_id": "20", "timestamp": "10"}, ""),
            Memory("eleven", "eleven", {"platform": "telegram", "chat_id": "20", "timestamp": 11}, ""),
            Memory("bad", "bad", {"platform": "telegram", "chat_id": "20", "timestamp": "invalid"}, ""),
        ]
    )
    payload = json.loads(
        await memory_lookup.memory_lookup_tool(
            chat_scope=("telegram", 20),
            time_start="1970-01-01T00:00:10Z",
            time_end="1970-01-01T00:00:11Z",
            include_surrounding=True,
        )
    )
    assert [row["text"] for row in payload["results"]] == ["eleven", "ten"]
    # Neighbor of ten on the lower side is legacy string "9"; "bad" is never included.
    assert [row["text"] for row in payload["results"][1]["surrounding_interactions"]] == ["nine"]
