import json
from contextlib import nullcontext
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
        available=True,
        ensure_search_collection=AsyncMock(),
        search=AsyncMock(return_value=[("private", 1), ("weak", 0.3), ("best", 0.9)]),
    )
    monkeypatch.setattr(memory_lookup, "get_index", lambda: index)
    monkeypatch.setattr(
        memory_lookup,
        "get_embedding_service",
        lambda: SimpleNamespace(encode_query=AsyncMock(return_value=np.array([1.0, 0.0]))),
    )
    result = json.loads(await memory_lookup.memory_lookup_tool(keywords="query", chat_scope=("telegram", 20)))
    assert index.search.await_args.args[2] == 20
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


def test_candidate_scope_recheck_only_reads_requested_ids(memory_archive, monkeypatch):
    chat = {"platform": "telegram", "chat_id": "20", "timestamp": 1200, "username": "alice"}
    memory_archive.insert(Memory(str(i), "doc", chat, "", bytes(8)) for i in range(2000))
    memory_archive.insert(
        [
            Memory("other", "private", {**chat, "chat_id": "30"}, "", bytes(8)),
            Memory("old", "old", {**chat, "timestamp": 9}, "", bytes(8)),
            Memory("bob", "bob", {**chat, "username": "bob"}, "", bytes(8)),
            Memory("pending", "pending", chat, ""),
        ]
    )
    where = {
        "must": [
            memory_chat_filter("telegram", 20),
            build_memory_where_filter(usernames=["alice"], time_start="1970-01-01T00:16:40Z"),
        ]
    }
    with memory_archive.connect() as db:
        # Abort a full chat scan. A handful of primary-key reads use far fewer VM instructions.
        db.set_progress_handler(lambda: 1, 2000)
        monkeypatch.setattr(memory_archive, "connect", lambda: nullcontext(db))
        rows = memory_archive.candidates(["1", "1999", "other", "pending", "old", "bob", "missing"], where)
    assert set(rows) == {"1", "1999"}


@pytest.mark.asyncio
async def test_formatting_deduplicates_before_truncating_neighbors(memory_archive):
    meta = {"platform": "telegram", "chat_id": "20", "timestamp": 1000, "chat_title": "Club"}
    memory_archive.insert(
        [
            Memory("before", "N" * 560, {**meta, "chat_title": "Old title"}, ""),
            Memory("first", "P" * 750, meta, ""),
            Memory("second", "same-second-match", meta, ""),
            Memory("third", "third-match", {**meta, "timestamp": 999}, ""),
        ]
    )
    payload = await memory_lookup.memory_lookup_tool(
        chat_scope=("telegram", 20), chat_titles=["Club"], limit=3, include_surrounding=True
    )
    second, first, third = json.loads(payload)["results"]
    assert second["text"] == "same-second-match"
    assert second["surrounding_interactions"] == []
    assert first["text"] == "P" * 700
    assert first["username"] == "Unknown"
    assert first["surrounding_interactions"] == [
        {"timestamp": "Unknown", "username": "Unknown", "text": "N" * 500, "is_result_interaction": False}
    ]
    assert "surrounding_interactions" not in third


def test_legacy_neighbors_fall_back_to_title(memory_archive):
    meta = {"chat_title": "Ops", "timestamp": "2000"}
    memory_archive.insert(Memory(key, key, meta, "") for key in ("before", "target", "after"))
    _, target, rowid = memory_archive.newest(build_memory_where_filter(chat_titles=["Ops"]), 3)[1]
    assert [doc for doc, _ in memory_archive.neighbors(target, rowid)] == ["before", "after"]
    assert memory_archive.neighbors({"platform": "telegram", "timestamp": 2000}, rowid) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("recent_score", "expected"), [(0.89, "recent"), (0.85, "older"), (0.5, "older")])
async def test_recency_can_tip_a_close_match_but_never_bypasses_relevance(
    memory_archive, monkeypatch, recent_score, expected
):
    import time

    now = int(time.time())
    hits = [("older", 0.90), ("second", 0.899), ("third", 0.898), ("fourth", 0.897), ("recent", recent_score)]
    for key, score in hits:
        timestamp = now if key == "recent" else now - 365 * 86400
        vector = np.array([score, np.sqrt(1 - score**2)], dtype="<f4").tobytes()
        memory_archive.insert([Memory(key, key, {"timestamp": timestamp}, "", vector)])

    async def search(query, where, limit, *, spec):
        assert limit == 5
        return hits[:limit]

    index = SimpleNamespace(available=True, ensure_search_collection=AsyncMock(), search=search)
    embed = SimpleNamespace(encode_query=AsyncMock(return_value=np.array([1.0, 0.0])))
    monkeypatch.setattr(memory_lookup, "get_index", lambda: index)
    monkeypatch.setattr(memory_lookup, "get_embedding_service", lambda: embed)

    result = json.loads(await memory_lookup.memory_lookup_tool(keywords="meetup", limit=1))
    assert [row["text"] for row in result["results"]] == [expected]


def test_recency_bonus_ignores_unknown_and_future_dates():
    now = 1_800_000_000
    assert memory_lookup._recency_bonus("invalid", now) == 0
    assert memory_lookup._recency_bonus(now + 100, now) == 0
    assert memory_lookup._recency_bonus(str(now - 30 * 86400), now) == pytest.approx(0.01)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("bounds", "field"),
    [
        ({"time_start": "not-a-date"}, "time_start"),
        ({"time_end": "2025-02-29"}, "time_end"),
        ({"time_start": "", "time_end": "2026-01-01"}, "time_start"),
        ({"time_start": "2026-01-01", "time_end": "  "}, "time_end"),
        ({"time_start": "2026-01-01T24:30:00Z"}, "time_start"),
        ({"time_start": "2026-01-01T00:00:01Z", "time_end": "2026-01-01T02:00:00+02:00"}, "time_start"),
    ],
)
async def test_invalid_time_bounds_stop_lookup_before_archive_search(monkeypatch, bounds, field):
    search = AsyncMock(return_value=([], "cross_chat", "metadata_only"))
    monkeypatch.setattr(memory_lookup, "_search_archive", search)
    for keywords in (None, "trip"):
        result = json.loads(
            await memory_lookup.memory_lookup_tool(
                keywords=keywords, usernames=["Sam"], chat_scope=("telegram", 20), **bounds
            )
        )
        assert field in result["error"]
        assert "results" not in result and "query_filters" not in result
    search.assert_not_awaited()


@pytest.mark.asyncio
async def test_equal_time_bounds_accept_offsets_and_include_epoch_zero(memory_archive):
    memory_archive.insert([Memory(str(ts), str(ts), {"timestamp": ts}, "") for ts in (-1, 0, 1)])
    result = json.loads(
        await memory_lookup.memory_lookup_tool(
            time_start=" 1970-01-01T02:00:00+02:00 ", time_end="1970-01-01T00:00:00Z"
        )
    )
    assert [row["text"] for row in result["results"]] == ["0"]
    assert result["query_filters"]["time_start"] == "1970-01-01T02:00:00+02:00"


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_keywords", [0, False, [], {}, 123, ["a"]])
async def test_non_string_keywords_including_falsy_values_are_rejected(bad_keywords):
    result = json.loads(await memory_lookup.memory_lookup_tool(keywords=bad_keywords, platform="telegram"))
    assert result == {"error": "keywords must be text."}


@pytest.mark.asyncio
async def test_empty_or_at_only_names_and_titles_never_allow_platform_wide_fallback(
    memory_archive, monkeypatch
):
    memory_archive.insert(
        [
            Memory(
                "other-chat",
                "other chat telegram note",
                {"platform": "telegram", "chat_id": "30", "username": "bob", "timestamp": 100},
                "",
                bytes(8),
            )
        ]
    )
    monkeypatch.setattr(memory_lookup, "get_index", lambda: SimpleNamespace(available=False))
    monkeypatch.setattr(memory_lookup, "get_embedding_service", lambda: pytest.fail("should skip embedding"))

    # Blank/@-only usernames or chat_titles are rejected instead of falling back platform-wide.
    for kwargs in (
        {"usernames": ["", "  ", "@", "@@@"], "platform": "telegram", "chat_scope": ("telegram", 20)},
        {"usernames": ["@"], "platform": "telegram", "all_chats": True},
        {"usernames": ["@ @"], "platform": "telegram", "chat_scope": ("telegram", 20)},
        {"chat_titles": ["@\u2003@"], "keywords": "topic", "platform": "telegram"},
        {
            "keywords": "topic",
            "usernames": ["@", " "],
            "platform": "telegram",
            "chat_scope": ("telegram", 20),
        },
        {"keywords": "topic", "chat_titles": ["@", ""], "platform": "telegram"},
        {"keywords": "topic", "usernames": ["@"], "time_start": "1970-01-01T00:00:00Z"},
        {"usernames": ["@"], "chat_titles": [" "]},
    ):
        rejected = json.loads(await memory_lookup.memory_lookup_tool(**kwargs))
        assert "error" in rejected and "results" not in rejected

    # Empty lists ([]) remain optional, stay scoped, and never enable platform-wide offline fallback.
    scoped = json.loads(
        await memory_lookup.memory_lookup_tool(
            usernames=[],
            chat_titles=[],
            platform="telegram",
            chat_scope=("telegram", 20),
        )
    )
    assert scoped["results"] == []
    assert "usernames" not in scoped["query_filters"]
    assert "chat_titles" not in scoped["query_filters"]

    offline_empty_lists = json.loads(
        await memory_lookup.memory_lookup_tool(
            keywords="topic",
            usernames=[],
            chat_titles=[],
            platform="telegram",
            chat_scope=("telegram", 20),
        )
    )
    assert "unavailable" in offline_empty_lists["error"]


@pytest.mark.asyncio
async def test_offline_metadata_fallback_omits_warning_when_empty(memory_archive, monkeypatch):
    # Even before any vectors exist (dimension is None), an empty metadata fallback emits no warning.
    unindexed_miss = json.loads(
        await memory_lookup.memory_lookup_tool(
            keywords="topic", usernames=["nobody"], chat_scope=("telegram", 20)
        )
    )
    assert unindexed_miss["results"] == []
    assert "warning" not in unindexed_miss
    assert unindexed_miss["message"] == "No memories matched the given filters."

    memory_archive.insert(
        [
            Memory(
                "sam-msg",
                "sam note",
                {"platform": "telegram", "chat_id": "20", "username": "sam"},
                "",
                bytes(8),
            )
        ]
    )
    monkeypatch.setattr(memory_lookup, "get_index", lambda: SimpleNamespace(available=False))
    monkeypatch.setattr(memory_lookup, "get_embedding_service", lambda: pytest.fail("should skip embedding"))

    miss = json.loads(
        await memory_lookup.memory_lookup_tool(
            keywords="topic", usernames=["nobody"], chat_scope=("telegram", 20)
        )
    )
    assert miss["results"] == []
    assert "warning" not in miss
    assert miss["message"] == "No memories matched the given filters."

    hit = json.loads(
        await memory_lookup.memory_lookup_tool(
            keywords="topic", usernames=["@sam", "@"], chat_scope=("telegram", 20)
        )
    )
    assert [row["text"] for row in hit["results"]] == ["sam note"]
    assert hit["count"] == 1
    assert "metadata only" in hit["warning"]
