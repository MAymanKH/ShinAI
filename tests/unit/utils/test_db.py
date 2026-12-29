import pytest

from shin_ai.utils.db import Memory, MemoryArchive
from shin_ai.utils.memory_lookup_filters import build_memory_where_filter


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
