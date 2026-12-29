import json
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from shin_ai.utils import memory_lookup
from shin_ai.utils.db import Memory
from shin_ai.utils.memory_lookup_filters import (
    build_memory_where_filter,
    memory_chat_filter,
    sort_memory_results_by_timestamp,
)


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


def test_candidates_work_is_bounded_by_ids_while_rechecking_local_filters(memory_archive, monkeypatch):
    vec = np.array([1.0, 0.0], dtype="<f4").tobytes()
    scoped_rows = [
        Memory(
            f"chat-{i}",
            f"doc-{i}",
            {"platform": "telegram", "chat_id": "20", "username": "alice", "timestamp": 1_000 + i},
            "",
            vec,
        )
        for i in range(2_000)
    ]
    memory_archive.insert(
        [
            *scoped_rows,
            Memory(
                "wrong-chat",
                "private",
                {"platform": "telegram", "chat_id": "30", "username": "alice", "timestamp": 2_500},
                "",
                vec,
            ),
            Memory(
                "wrong-user",
                "other-user",
                {"platform": "telegram", "chat_id": "20", "username": "bob", "timestamp": 2_500},
                "",
                vec,
            ),
            Memory(
                "too-old",
                "old",
                {"platform": "telegram", "chat_id": "20", "username": "alice", "timestamp": 10},
                "",
                vec,
            ),
            Memory(
                "no-vector",
                "unvectorized",
                {"platform": "telegram", "chat_id": "20", "username": "alice", "timestamp": 2_500},
                "",
            ),
        ]
    )

    where = {
        "must": [
            memory_chat_filter("telegram", 20),
            build_memory_where_filter(usernames=["alice"], time_start="1970-01-01T00:16:40Z"),
        ]
    }
    ids = [
        "chat-10",
        "chat-500",
        "chat-1999",
        "wrong-chat",
        "wrong-user",
        "too-old",
        "no-vector",
        "missing-id",
    ]

    ticks = 0
    original_connect = memory_archive.connect

    @contextmanager
    def counted_connect():
        with original_connect() as db:

            def progress():
                nonlocal ticks
                ticks += 1
                return 0

            db.set_progress_handler(progress, 10)
            try:
                yield db
            finally:
                db.set_progress_handler(None, 0)

    monkeypatch.setattr(memory_archive, "connect", counted_connect)
    matched = memory_archive.candidates(ids, where)

    assert set(matched) == {"chat-10", "chat-500", "chat-1999"}
    assert memory_archive.candidates([], where) == {}
    # Driving from json_each performs O(len(ids)) PK probes (~30 callbacks),
    # whereas scanning 2,000 scoped chat rows exceeds 2,000 callbacks.
    assert ticks < 200
