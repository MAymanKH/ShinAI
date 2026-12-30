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


def test_embedding_spec_persists_semantic_fields_and_invalidates_truncation_and_prompt_changes(tmp_path):
    from shin_ai.settings import EmbeddingSpec

    path = tmp_path / "spec.sqlite3"
    vec_two = bytes(8)
    vec_four = bytes(16)

    trunc_spec = EmbeddingSpec(model="google/embeddinggemma-2", truncate_dim=2)
    archive_trunc = MemoryArchive(path, trunc_spec)
    archive_trunc.insert([Memory("m1", "doc1", {}, "p1", vec_two)])

    persisted = archive_trunc.embedding_spec()
    assert persisted is not None
    assert persisted.model == "google/embeddinggemma-2"
    assert persisted.dimension == 2
    assert persisted.spec == trunc_spec
    assert archive_trunc.indexed_dimension() == 2
    assert archive_trunc.needs_reembed() is False

    # Switching truncate_dim from 2 to None must invalidate cached vectors.
    full_spec = EmbeddingSpec(model="google/embeddinggemma-2", truncate_dim=None)
    archive_full = MemoryArchive(path, full_spec)
    with pytest.raises(ValueError, match="truncation"):
        archive_full.indexed_dimension()
    assert archive_full.needs_reembed() is True
    assert archive_full.reset_embeddings() is True
    assert archive_full.status() == {"total": 1, "pending": 1, "vectors": 0}

    archive_full.cache_vectors({"m1": vec_four})
    assert archive_full.indexed_dimension() == 4
    assert archive_full.needs_reembed() is False
    # Resuming an already-aligned archive does not wipe vectors.
    assert archive_full.reset_embeddings() is False

    # Changing a prompt/prefix override on the same model and dimension must invalidate.
    prompt_spec = EmbeddingSpec(model="google/embeddinggemma-2", query_prefix="Q> ")
    archive_prompt = MemoryArchive(path, prompt_spec)
    with pytest.raises(ValueError, match="prompt configuration"):
        archive_prompt.indexed_dimension()
    assert archive_prompt.needs_reembed() is True
    assert archive_prompt.reset_embeddings() is True
    archive_prompt.cache_vectors({"m1": vec_four})
    assert archive_prompt.embedding_spec().spec == prompt_spec


def test_legacy_two_column_schema_rejects_unverifiable_e5_and_gemma_provenance(tmp_path):
    from shin_ai.settings import EmbeddingSpec

    # 1. Legacy two-column E5 1024d archive could have been created under d72ed11 with
    # prompt overrides, so we MUST NOT infer default E5 prompts from (model, dimension).
    e5_path = tmp_path / "legacy_e5.sqlite3"
    e5_vec = bytes(1024 * 4)
    with closing(sqlite3.connect(e5_path)) as db, db:
        db.executescript(
            "CREATE TABLE memories(id TEXT PRIMARY KEY, document TEXT NOT NULL, metadata TEXT NOT NULL,"
            " passage TEXT NOT NULL, indexed INTEGER NOT NULL DEFAULT 0, timestamp INTEGER);"
            "CREATE TABLE vectors(id TEXT PRIMARY KEY, vector BLOB NOT NULL);"
            "CREATE TABLE embedding_spec(model TEXT NOT NULL, dimension INTEGER NOT NULL);"
            'INSERT INTO memories VALUES(\'m1\',\'doc\',\'{"platform":"telegram","username":"sam","timestamp":10}\',\'passage: doc\',1,10);'
            "INSERT INTO embedding_spec VALUES('intfloat/multilingual-e5-large', 1024);"
        )
        db.execute("INSERT INTO vectors VALUES('m1', ?)", (e5_vec,))

    e5_archive = MemoryArchive(e5_path, EmbeddingSpec(model="intfloat/multilingual-e5-large"))
    # Offline SQLite reads and status remain available without vector provenance.
    assert e5_archive.status() == {"total": 1, "pending": 0, "vectors": 1}
    assert [doc for doc, _, _ in e5_archive.newest(exact("platform", "telegram"), 5)] == ["doc"]
    # Migration added nullable spec column without fabricating provenance onto the legacy row.
    assert e5_archive.embedding_spec().spec is None
    with pytest.raises(ValueError, match="legacy model/dimension-only"):
        e5_archive.indexed_dimension()
    with pytest.raises(ValueError, match="legacy model/dimension-only"):
        e5_archive.cache_vectors({"m2": e5_vec})
    assert e5_archive.needs_reembed() is True
    assert e5_archive.reset_embeddings() is True
    assert e5_archive.status() == {"total": 1, "pending": 1, "vectors": 0}
    e5_archive.cache_vectors({"m1": e5_vec})
    assert e5_archive.embedding_spec().spec == EmbeddingSpec(model="intfloat/multilingual-e5-large")

    # 2. Legacy d72ed11 Gemma 2 archive (model/dimension-only) also rejects unverifiable provenance.
    gemma_path = tmp_path / "legacy_gemma.sqlite3"
    with closing(sqlite3.connect(gemma_path)) as db, db:
        db.executescript(
            "CREATE TABLE memories(id TEXT PRIMARY KEY, document TEXT NOT NULL, metadata TEXT NOT NULL,"
            " passage TEXT NOT NULL, indexed INTEGER NOT NULL DEFAULT 0, timestamp INTEGER);"
            "CREATE TABLE vectors(id TEXT PRIMARY KEY, vector BLOB NOT NULL);"
            "CREATE TABLE embedding_spec(model TEXT NOT NULL, dimension INTEGER NOT NULL);"
            "INSERT INTO memories VALUES('g1','doc','{}','doc',1,10);"
            "INSERT INTO embedding_spec VALUES('google/embeddinggemma-2', 512);"
        )
        db.execute("INSERT INTO vectors VALUES('g1', ?)", (bytes(512 * 4),))

    gemma_archive = MemoryArchive(gemma_path, EmbeddingSpec(model="google/embeddinggemma-2"))
    assert gemma_archive.status() == {"total": 1, "pending": 0, "vectors": 1}
    assert gemma_archive.embedding_spec().spec is None
    with pytest.raises(ValueError, match="legacy model/dimension-only"):
        gemma_archive.indexed_dimension()
    assert gemma_archive.needs_reembed() is True
    assert gemma_archive.reset_embeddings() is True
    assert gemma_archive.status() == {"total": 1, "pending": 1, "vectors": 0}


def test_vectors_without_embedding_spec_are_rejected(tmp_path):
    path = tmp_path / "orphan_vectors.sqlite3"
    archive = MemoryArchive(path, "google/embeddinggemma-2")
    archive.insert([Memory("m1", "doc", {}, "p")])
    with archive.connect() as db:
        db.execute("INSERT INTO vectors VALUES('m1', ?)", (bytes(8),))
    with pytest.raises(ValueError, match="without an embedding specification"):
        archive.indexed_dimension()
    with pytest.raises(ValueError, match="without an embedding specification"):
        archive.cache_vectors({"m1": bytes(8)})
