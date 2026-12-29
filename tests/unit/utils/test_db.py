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


def test_mixed_timestamps_order_filter_and_preserve_metadata(memory_archive):
    cases = [
        ("nine", "9"),
        ("ten", 10.9),
        ("eleven", 11),
        ("decimal", "10.5"),
        ("flag", True),
        ("huge", 1 << 62),
    ]
    records = [Memory(k, k, {"platform": "telegram", "timestamp": ts}, "p") for k, ts in cases]
    assert memory_archive.insert(records) == len(records)
    assert memory_archive.insert([records[0]]) == 0
    with pytest.raises(ValueError, match="different exchange"):
        memory_archive.insert([Memory("nine", "nine", {"platform": "telegram", "timestamp": 9}, "p")])
    ordered = memory_archive.newest(exact("platform", "telegram"), 10)
    assert [doc for doc, _, _ in ordered[:3]] == ["eleven", "ten", "nine"]
    assert {doc for doc, _, _ in ordered[3:]} == {"decimal", "flag", "huge"}
    window = build_memory_where_filter(
        platform="telegram", time_start="1970-01-01T00:00:10Z", time_end="1970-01-01T00:00:11Z"
    )
    assert [doc for doc, _, _ in memory_archive.newest(window, 10)] == ["eleven", "ten"]
    assert [m["timestamp"] for m in memory_archive.all_metadata(newest_first=True)][:3] == [11, 10.9, "9"]


def test_legacy_archive_migrates_negative_rowids_and_reads_under_writer(tmp_path):
    path = tmp_path / "legacy.sqlite3"
    with closing(sqlite3.connect(path)) as db:
        db.executescript(
            "CREATE TABLE memories(id TEXT PRIMARY KEY, document TEXT NOT NULL, metadata TEXT NOT NULL,"
            " passage TEXT NOT NULL, indexed INTEGER NOT NULL DEFAULT 0);"
            "CREATE INDEX recent ON memories(json_extract(metadata, '$.timestamp') DESC);"
            "INSERT INTO memories(rowid,id,document,metadata,passage) VALUES"
            " (-5,'nine','nine','{\"platform\":\"telegram\",\"timestamp\":\"9\"}','p'),"
            " (1,'eleven','eleven','{\"platform\":\"telegram\",\"timestamp\":11}','p'),"
            " (2,'flag','flag','{\"platform\":\"telegram\",\"timestamp\":true}','p');"
        )
    archive, tg = MemoryArchive(path, "test-model"), exact("platform", "telegram")
    upper = build_memory_where_filter(platform="telegram", time_end="1970-01-01T00:00:10Z")
    assert [doc for doc, _, _ in archive.newest(tg, 10)] == ["eleven", "nine", "flag"]
    assert [doc for doc, _, _ in archive.newest(upper, 10)] == ["nine"]
    with closing(sqlite3.connect(path, isolation_level=None)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        writer.execute("INSERT INTO memories VALUES('new','new','{}','p',0,20)")
        assert [doc for doc, _, _ in MemoryArchive(path, "test-model").newest(tg, 2)] == ["eleven", "nine"]
        writer.execute("ROLLBACK")
