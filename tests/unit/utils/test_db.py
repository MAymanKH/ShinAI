import sqlite3
from contextlib import closing

import pytest

from shin_ai.utils.db import Memory, MemoryArchive
from shin_ai.utils.memory_lookup_filters import build_memory_where_filter, exact


def test_archive_is_durable_and_rebuildable(memory_archive):
    row = Memory("legacy", "document", {"platform": "telegram"}, "passage", bytes(8))
    assert memory_archive.insert([row]) == 1
    archive = MemoryArchive(memory_archive.path, memory_archive.model)
    assert archive.insert([row]) == 0
    assert archive.pending(1) == [row]
    archive.acknowledge(["legacy"])
    assert not archive.pending(1)
    archive.requeue()
    assert archive.pending(1) == [row]
    with pytest.raises(ValueError, match="dimension"):
        archive.insert([Memory("bad", "bad", {}, "", bytes(4))])
    assert archive.status()["total"] == 1


def test_filters_are_parameterized_and_match_aliases_and_time(memory_archive):
    memory_archive.insert(
        [
            Memory(
                "one",
                "test",
                {"display_name_normalized": "d'arcy", "timestamp": 100, "platform": "discord"},
                "",
            ),
            Memory("two", "old", {"username": "d'arcy", "timestamp": 1, "platform": "discord"}, ""),
        ]
    )
    where = build_memory_where_filter(
        usernames=["D'Arcy"], platform="Discord", time_start="1970-01-01T00:01:00Z"
    )
    assert [doc for doc, _, _ in memory_archive.newest(where, 5)] == ["test"]
    with pytest.raises(ValueError, match="Invalid memory field"):
        memory_archive.newest({"key": "x') OR 1 --", "match": {"value": "abc"}}, 1)


def test_mixed_vector_dimensions_roll_back_the_whole_batch(memory_archive):
    rows = [Memory("a", "first", {}, "", bytes(8)), Memory("b", "second", {}, "", bytes(4))]
    with pytest.raises(ValueError, match="dimension"):
        memory_archive.insert(rows)
    assert memory_archive.status()["total"] == 0
    assert memory_archive.indexed_dimension() is None

    memory_archive.insert([Memory(row.id, row.document, {}, "") for row in rows])
    with pytest.raises(ValueError, match="dimension"):
        memory_archive.cache_vectors({row.id: row.vector for row in rows})
    assert memory_archive.status()["vectors"] == 0
    assert memory_archive.indexed_dimension() is None


def test_mixed_timestamps_order_filter_neighbors_and_preserve_metadata(memory_archive):
    def item(key, timestamp=..., **extra):
        meta = {"platform": "telegram", "chat_id": "20", **extra}
        if timestamp is not ...:
            meta["timestamp"] = timestamp
        return Memory(key, key, meta, "passage")

    records = [
        item("nine", "9"),
        item("eleven", 11),
        item("twelve", "12"),
        item("ten", 10.9),
        item("tie_str", "100000"),
        item("tie_int", 100000),
        item("after_tie", "100001"),
        item("invalid", "invalid"),
        item("bool_ts", True),
        item("missing"),
    ]
    assert memory_archive.insert(records) == len(records)

    # Re-importing the exact legacy string metadata is idempotent, while changing its type conflicts.
    assert memory_archive.insert([records[0]]) == 0
    with pytest.raises(ValueError, match="different exchange"):
        memory_archive.insert([item("nine", 9)])

    ordered = memory_archive.newest(exact("platform", "telegram"), 20)
    assert [doc for doc, _, _ in ordered] == [
        "after_tie",
        "tie_int",
        "tie_str",
        "twelve",
        "eleven",
        "ten",
        "nine",
        "missing",
        "bool_ts",
        "invalid",
    ]
    rowids = {doc: rowid for doc, _, rowid in ordered}

    window = build_memory_where_filter(
        platform="telegram", time_start="1970-01-01T00:00:10Z", time_end="1970-01-01T00:00:12Z"
    )
    assert [doc for doc, _, _ in memory_archive.newest(window, 10)] == ["twelve", "eleven", "ten"]

    upper = build_memory_where_filter(platform="telegram", time_end="1970-01-01T00:00:10Z")
    assert [doc for doc, _, _ in memory_archive.newest(upper, 10)] == ["ten", "nine"]

    memory_archive.cache_vectors({row.id: bytes(8) for row in records})
    matched_candidates = memory_archive.candidates([row.id for row in records], window)
    assert set(matched_candidates) == {"ten", "eleven", "twelve"}

    chat_result = {"platform": "telegram", "chat_id": "20", "chat_title": "Unknown", "user_id": "Unknown"}
    assert [doc for doc, _ in memory_archive.neighbors(chat_result, 11, rowids["eleven"])] == [
        "ten",
        "twelve",
    ]
    assert [doc for doc, _ in memory_archive.neighbors(chat_result, "9", rowids["nine"])] == ["ten"]
    assert [doc for doc, _ in memory_archive.neighbors(chat_result, 100000, rowids["tie_int"])] == [
        "tie_str",
        "after_tie",
    ]
    assert memory_archive.neighbors(chat_result, "invalid", rowids["invalid"]) == []

    streamed = list(memory_archive.all_metadata(newest_first=True))
    assert [meta.get("timestamp") for meta in streamed] == [
        "100001",
        "100000",
        100000,
        "12",
        11,
        10.9,
        "9",
        "invalid",
        True,
        None,
    ]


def test_legacy_archive_migrates_timestamp_column_and_uses_indexes(tmp_path):
    path = tmp_path / "legacy.sqlite3"
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            CREATE TABLE memories(
                id TEXT PRIMARY KEY,
                document TEXT NOT NULL,
                metadata TEXT NOT NULL,
                passage TEXT NOT NULL,
                indexed INTEGER NOT NULL DEFAULT 0
            );
            CREATE INDEX pending ON memories(indexed) WHERE indexed=0;
            CREATE INDEX recent ON memories(json_extract(metadata, '$.timestamp') DESC);
            CREATE INDEX chat ON memories(
                json_extract(metadata, '$.platform'), json_extract(metadata, '$.chat_id'),
                json_extract(metadata, '$.timestamp') DESC
            );
            CREATE TABLE vectors(id TEXT PRIMARY KEY, vector BLOB NOT NULL);
            CREATE TABLE embedding_spec(model TEXT NOT NULL, dimension INTEGER NOT NULL);
        """)
        db.executemany(
            "INSERT INTO memories(id, document, metadata, passage, indexed) VALUES(?, ?, ?, ?, 0)",
            [
                ("nine", "nine", '{"platform": "telegram", "chat_id": "20", "timestamp": "9"}', "p"),
                ("eleven", "eleven", '{"platform": "telegram", "chat_id": "20", "timestamp": 11}', "p"),
                ("bad", "bad", '{"platform": "telegram", "chat_id": "20", "timestamp": "invalid"}', "p"),
                ("flag", "flag", '{"platform": "telegram", "chat_id": "20", "timestamp": true}', "p"),
            ],
        )
        db.commit()

    archive = MemoryArchive(path, "test-model")
    rows = archive.newest(exact("platform", "telegram"), 10)
    assert [doc for doc, _, _ in rows] == ["eleven", "nine", "flag", "bad"]
    assert rows[1][1]["timestamp"] == "9"

    # Re-import still compares against original metadata verbatim.
    assert (
        archive.insert(
            [Memory("nine", "nine", {"platform": "telegram", "chat_id": "20", "timestamp": "9"}, "p")]
        )
        == 0
    )

    upper = build_memory_where_filter(platform="telegram", time_end="1970-01-01T00:00:10Z")
    assert [doc for doc, _, _ in archive.newest(upper, 10)] == ["nine"]

    rowids = {doc: rowid for doc, _, rowid in rows}
    chat_result = {"platform": "telegram", "chat_id": "20", "chat_title": "Unknown", "user_id": "Unknown"}
    assert [doc for doc, _ in archive.neighbors(chat_result, 11, rowids["eleven"])] == ["nine"]

    with archive.connect() as db:
        report_plan = [
            row[3]
            for row in db.execute(
                "EXPLAIN QUERY PLAN SELECT metadata FROM memories ORDER BY timestamp DESC, rowid ASC"
            )
        ]
        assert any("USING INDEX recent" in step for step in report_plan)
        assert not any("TEMP B-TREE" in step for step in report_plan)

        neighbor_plan = [
            row[3]
            for row in db.execute(
                """EXPLAIN QUERY PLAN SELECT document, metadata FROM memories
                   WHERE (json_extract(metadata, '$.platform') = ? AND json_extract(metadata, '$.chat_id') = ?)
                   AND timestamp BETWEEN ? AND ? AND (timestamp, rowid) < (?, ?)
                   ORDER BY timestamp DESC, rowid DESC LIMIT 1""",
                ("telegram", "20", 0, 11, 11, rowids["eleven"]),
            )
        ]
        assert any("USING INDEX chat" in step for step in neighbor_plan)

    # Opening an already migrated archive stays functional without re-migrating.
    reopened = MemoryArchive(path, "test-model")
    assert [doc for doc, _, _ in reopened.newest(exact("platform", "telegram"), 2)] == ["eleven", "nine"]
