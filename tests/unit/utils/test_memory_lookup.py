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
    sort_memory_rows_by_timestamp,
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


def test_sort_memory_rows_by_timestamp_handles_mixed_types_and_edge_formatting():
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
    sorted_rows = sort_memory_rows_by_timestamp(rows)
    assert [doc for doc, _, _ in sorted_rows] == [
        "twelve",
        "eleven",
        "float_ts",
        "nine",
        "zero",
        "invalid",
        "missing",
        "bool_ts",
    ]
    formatted = [memory_lookup._format_memory_result(doc, meta) for doc, meta, _ in sorted_rows]
    assert formatted[0]["timestamp"] == "12"
    assert formatted[1]["timestamp"] == "1970-01-01 00:00:11 UTC"
    assert formatted[6]["timestamp"] == "Unknown"
    assert all("rowid" not in item and "timestamp_epoch" not in item for item in formatted)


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


@pytest.mark.asyncio
async def test_neighbors_accepts_raw_metadata_and_lookup_preserves_public_shape(memory_archive):
    long_primary = "P" * 750
    long_neighbor = "N" * 560
    memory_archive.insert(
        [
            Memory(
                "third",
                "third-match",
                {"platform": "telegram", "chat_id": "20", "timestamp": 999},
                "",
            ),
            Memory(
                "first",
                long_primary,
                {"platform": "telegram", "chat_id": "20", "timestamp": 1000},
                "",
            ),
            Memory(
                "second",
                "same-second-match",
                {
                    "platform": "telegram",
                    "chat_id": "20",
                    "timestamp": 1000,
                    "date_string": "1970-01-01 00:16:40 UTC",
                    "username": "sam",
                    "user_id": "7",
                    "chat_title": "Club",
                },
                "",
            ),
            Memory(
                "after",
                long_neighbor,
                {"platform": "telegram", "chat_id": "20", "timestamp": 1001},
                "",
            ),
            Memory(
                "title-before",
                "title-prev",
                {"chat_title": "Ops", "timestamp": "2000"},
                "",
            ),
            Memory(
                "title-target",
                "title-mid",
                {"platform": "Unknown", "chat_id": "", "chat_title": "Ops", "timestamp": "2000"},
                "",
            ),
            Memory(
                "title-after",
                "title-next",
                {"chat_title": "Ops", "timestamp": 2001},
                "",
            ),
        ]
    )

    title_rows = memory_archive.newest({"key": "chat_title", "match": {"value": "Ops"}}, 5)
    target_meta, target_rowid = next((meta, rowid) for doc, meta, rowid in title_rows if doc == "title-mid")
    assert [doc for doc, _ in memory_archive.neighbors(target_meta, target_rowid)] == [
        "title-prev",
        "title-next",
    ]
    assert memory_archive.neighbors({"platform": "telegram", "timestamp": 2000}, target_rowid) == []

    payload = json.loads(
        await memory_lookup.memory_lookup_tool(
            chat_scope=("telegram", 20),
            time_end="1970-01-01T00:16:40Z",
            limit=3,
            include_surrounding=True,
        )
    )
    results = payload["results"]
    assert len(results) == 3

    # Same-second rows preserve newest-rowid-first order from archive.newest.
    assert results[0]["text"] == "same-second-match"
    assert results[1]["text"] == long_primary[:700]
    assert results[2]["text"] == "third-match"

    expected_keys = {"timestamp", "platform", "username", "user_id", "chat_title", "chat_id", "text"}
    assert set(results[0]) == expected_keys | {"surrounding_interactions"}
    assert set(results[1]) == expected_keys | {"surrounding_interactions"}
    assert set(results[2]) == expected_keys

    # Missing fields fall back to "Unknown" at the formatting edge.
    assert results[1]["timestamp"] == 1000
    assert results[1]["username"] == "Unknown"
    assert results[1]["user_id"] == "Unknown"
    assert results[1]["chat_title"] == "Unknown"

    # Full untruncated primary doc deduplicates against neighbors of adjacent results.
    assert results[0]["surrounding_interactions"] == [
        {
            "timestamp": "Unknown",
            "username": "Unknown",
            "text": long_neighbor[:500],
            "is_result_interaction": False,
        }
    ]
    assert results[1]["surrounding_interactions"] == []
