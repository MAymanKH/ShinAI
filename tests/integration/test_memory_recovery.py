import json
import pickle
import sqlite3
import struct
from contextlib import closing
from unittest.mock import AsyncMock

import pytest

from shin_ai.services.chroma_recovery import import_chroma
from shin_ai.services.memory_admin import backup, sync, verify
from shin_ai.utils.db import MemoryArchive

pytestmark = pytest.mark.integration

_SEGMENT = "11111111-2222-4333-8444-555555555555"
_FIRST = struct.pack("<ff", 1, 0)
_SECOND = struct.pack("<ff", 0, 1)


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "chroma"
    segment = root / _SEGMENT
    segment.mkdir(parents=True)
    # Labels deliberately differ from physical slot order. There is no graph file.
    (segment / "header.bin").write_bytes(
        struct.pack("<IQQQQQQiIQQQdQ", 1, 0, 16, 3, 20, 12, 4, 1, 0, 16, 32, 16, 0.36, 100)
    )
    labels = {"first": 3, "removed": 2, "bad": 1}
    (segment / "index_metadata.pickle").write_bytes(
        pickle.dumps(
            {
                "id_to_label": labels,
                "label_to_id": {v: k for k, v in labels.items()},
            }
        )
    )
    (segment / "data_level0.bin").write_bytes(
        b"".join(
            struct.pack("<I8sQ", 0, vec, label) for label, vec in [(2, _SECOND), (3, _FIRST), (1, bytes(8))]
        )
    )
    with closing(sqlite3.connect(root / "chroma.sqlite3")) as db, db:
        db.executescript("""
        CREATE TABLE collections(id,name,dimension);
        INSERT INTO collections VALUES('main','chat_memories',2),('old','style_group',384);
        CREATE TABLE segments(id,scope,collection);
        INSERT INTO segments VALUES('meta','METADATA','main'),('oldmeta','METADATA','old');
        CREATE TABLE max_seq_id(segment_id,seq_id);
        INSERT INTO max_seq_id VALUES('meta',4);
        CREATE TABLE embeddings(id INTEGER PRIMARY KEY,embedding_id,segment_id);
        INSERT INTO embeddings VALUES(1,'first','meta'),(2,'removed','meta'),(3,'bad','meta'),(4,'recent','meta'),(5,'other','oldmeta');
        CREATE TABLE embedding_metadata(id,key,string_value,int_value,float_value,bool_value);
        INSERT INTO embedding_metadata SELECT id,'chroma:document',embedding_id,NULL,NULL,NULL FROM embeddings;
        INSERT INTO embedding_metadata VALUES(1,'timestamp',NULL,10,NULL,NULL),(1,'flag',NULL,NULL,NULL,1);
        CREATE TABLE embeddings_queue(seq_id INTEGER PRIMARY KEY,topic,id,operation,vector,encoding,metadata);
        """)
        db.execute("INSERT INTO segments VALUES(?,'VECTOR','main')", (_SEGMENT,))
        db.execute("INSERT INTO max_seq_id VALUES(?,3)", (_SEGMENT,))
        db.executemany(
            "INSERT INTO embeddings_queue VALUES(?,?,?,?,?,'FLOAT32',?)",
            [
                (3, "persistent://default/default/main", "first", 2, _SECOND, None),
                (4, "persistent://default/default/main", "recent", 0, _SECOND, None),
                (5, "persistent://default/default/main", "removed", 3, None, None),
                (6, "persistent://default/default/main", "first", 1, None, json.dumps({"username": "sam"})),
                (
                    7,
                    "persistent://default/default/main",
                    "tail",
                    2,
                    _FIRST,
                    json.dumps({"chroma:document": "[Date]\nUser said hello\nContext: hidden"}),
                ),
                (8, "persistent://default/default/old", "first", 3, None, None),
            ],
        )
    return root


def test_import_respects_independent_checkpoints_and_preserves_source(source, memory_archive):
    original = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
    report = import_chroma(source, memory_archive, dry_run=True)
    assert report == {"documents": 4, "recovered_vectors": 3, "needs_embedding": 1, "inserted": 0}
    assert not memory_archive.path.exists()
    assert import_chroma(source, memory_archive)["inserted"] == 4
    assert import_chroma(source, memory_archive)["inserted"] == 0
    rows = {row.id: row for row in memory_archive.pending(10)}
    assert set(rows) == {"first", "bad", "recent", "tail"}
    assert rows["first"].vector == _FIRST
    assert rows["first"].metadata == {"timestamp": 10, "flag": True, "username": "sam"}
    assert rows["bad"].vector is None
    assert rows["recent"].vector == _SECOND
    assert rows["tail"].passage == "passage: User said hello"
    assert {p: p.read_bytes() for p in source.rglob("*") if p.is_file()} == original


def test_recovery_rejects_pickle_globals_and_allows_sqlite_only(source, memory_archive):
    (source / _SEGMENT / "index_metadata.pickle").write_bytes(pickle.dumps(str))
    with pytest.raises(pickle.UnpicklingError):
        import_chroma(source, memory_archive)
    assert import_chroma(source, memory_archive, reembed_all=True)["needs_embedding"] == 4
    assert memory_archive.status() == {"total": 4, "vectors": 0, "pending": 4}


def test_recovery_requires_index_metadata_when_vector_checkpoint_exists(source, memory_archive):
    (source / _SEGMENT / "index_metadata.pickle").unlink()
    with pytest.raises(FileNotFoundError):
        import_chroma(source, memory_archive)
    assert import_chroma(source, memory_archive, reembed_all=True)["needs_embedding"] == 4


def test_import_recovers_unflushed_vector_from_queue(tmp_path, memory_archive):
    root = tmp_path / "unflushed_vector"
    segment = root / _SEGMENT
    segment.mkdir(parents=True)
    # Match Chroma 1.5.x before first HNSW flush: no vector checkpoint and no index_metadata.pickle.
    (segment / "header.bin").write_bytes(
        struct.pack("<IQQQQQQiIQQQdQ", 1, 0, 16, 0, 20, 12, 4, 1, 0, 16, 32, 16, 0.36, 100)
    )
    (segment / "data_level0.bin").write_bytes(b"")
    with closing(sqlite3.connect(root / "chroma.sqlite3")) as db, db:
        db.executescript("""
        CREATE TABLE collections(id,name,dimension);
        INSERT INTO collections VALUES('main','chat_memories',2);
        CREATE TABLE segments(id,scope,collection);
        INSERT INTO segments VALUES('meta','METADATA','main');
        CREATE TABLE max_seq_id(segment_id,seq_id);
        INSERT INTO max_seq_id VALUES('meta',1);
        CREATE TABLE embeddings(id INTEGER PRIMARY KEY,embedding_id,segment_id);
        INSERT INTO embeddings VALUES(1,'one','meta');
        CREATE TABLE embedding_metadata(id,key,string_value,int_value,float_value,bool_value);
        INSERT INTO embedding_metadata VALUES
            (1,'chroma:document','[Date]\nHello\nContext: hidden',NULL,NULL,NULL),
            (1,'timestamp',NULL,10,NULL,NULL);
        CREATE TABLE embeddings_queue(seq_id INTEGER PRIMARY KEY,topic,id,operation,vector,encoding,metadata);
        """)
        db.execute("INSERT INTO segments VALUES(?,'VECTOR','main')", (_SEGMENT,))
        db.executemany(
            "INSERT INTO embeddings_queue VALUES(?,?,?,?,?,'FLOAT32',?)",
            [
                (
                    1,
                    "persistent://default/default/main",
                    "one",
                    0,
                    _FIRST,
                    json.dumps({"chroma:document": "stale", "timestamp": 1}),
                ),
                (2, "persistent://default/default/main", "one", 1, None, json.dumps({"username": "sam"})),
            ],
        )

    report = import_chroma(root, memory_archive)
    assert report == {"documents": 1, "recovered_vectors": 1, "needs_embedding": 0, "inserted": 1}
    row = memory_archive.pending(10)[0]
    assert row.id == "one"
    assert row.document == "[Date]\nHello\nContext: hidden"
    assert row.passage == "passage: Hello"
    assert row.metadata == {"timestamp": 10, "username": "sam"}
    assert row.vector == _FIRST

    reembed_archive = MemoryArchive(tmp_path / "reembed.sqlite3", memory_archive.model)
    assert import_chroma(root, reembed_archive, reembed_all=True) == {
        "documents": 1,
        "recovered_vectors": 0,
        "needs_embedding": 1,
        "inserted": 1,
    }
    assert reembed_archive.pending(10)[0].vector is None


def test_import_recovers_when_neither_segment_has_checkpoint(tmp_path, memory_archive):
    root = tmp_path / "unflushed_both"
    root.mkdir()
    with closing(sqlite3.connect(root / "chroma.sqlite3")) as db, db:
        db.executescript("""
        CREATE TABLE collections(id,name,dimension);
        INSERT INTO collections VALUES('main','chat_memories',2);
        CREATE TABLE segments(id,scope,collection);
        INSERT INTO segments VALUES('meta','METADATA','main');
        CREATE TABLE max_seq_id(segment_id,seq_id);
        CREATE TABLE embeddings(id INTEGER PRIMARY KEY,embedding_id,segment_id);
        CREATE TABLE embedding_metadata(id,key,string_value,int_value,float_value,bool_value);
        CREATE TABLE embeddings_queue(seq_id INTEGER PRIMARY KEY,topic,id,operation,vector,encoding,metadata);
        """)
        db.execute("INSERT INTO segments VALUES(?,'VECTOR','main')", (_SEGMENT,))
        db.executemany(
            "INSERT INTO embeddings_queue VALUES(?,?,?,?,?,'FLOAT32',?)",
            [
                (
                    1,
                    "persistent://default/default/main",
                    "queued",
                    0,
                    _SECOND,
                    json.dumps({"chroma:document": "queued only", "timestamp": 20}),
                ),
                (
                    2,
                    "persistent://default/default/main",
                    "deleted",
                    0,
                    _FIRST,
                    json.dumps({"chroma:document": "gone"}),
                ),
                (3, "persistent://default/default/main", "deleted", 3, None, None),
            ],
        )

    assert import_chroma(root, memory_archive) == {
        "documents": 1,
        "recovered_vectors": 1,
        "needs_embedding": 0,
        "inserted": 1,
    }
    row = memory_archive.pending(10)[0]
    assert row.id == "queued"
    assert row.document == "queued only"
    assert row.metadata == {"timestamp": 20}
    assert row.vector == _SECOND

    reembed_archive = MemoryArchive(tmp_path / "reembed_both.sqlite3", memory_archive.model)
    assert import_chroma(root, reembed_archive, reembed_all=True) == {
        "documents": 1,
        "recovered_vectors": 0,
        "needs_embedding": 1,
        "inserted": 1,
    }
    assert reembed_archive.pending(10)[0].vector is None


def test_import_refuses_conflicting_ids(source, memory_archive):
    import_chroma(source, memory_archive)
    with closing(sqlite3.connect(source / "chroma.sqlite3")) as db, db:
        db.execute(
            "UPDATE embedding_metadata SET string_value='changed' WHERE id=1 AND key='chroma:document'"
        )
    with pytest.raises(ValueError, match="different exchange"):
        import_chroma(source, memory_archive)
    assert memory_archive.pending(1)[0].document == "first"


@pytest.mark.asyncio
async def test_backup_and_rebuild_from_cached_vectors(source, memory_archive, tmp_path):
    import_chroma(source, memory_archive)
    memory_archive.cache_vectors({"bad": _FIRST})
    index = AsyncMock()
    with pytest.raises(ValueError, match="Pending"):
        await verify(memory_archive, index)
    assert (await sync(memory_archive, index))["pending"] == 0
    destination = tmp_path / "backup.sqlite3"
    backup(memory_archive, destination)
    with pytest.raises(FileExistsError):
        backup(memory_archive, destination)
    restored = MemoryArchive(destination, memory_archive.model)
    assert (await sync(restored, index, rebuild=True))["pending"] == 0
    assert index.upsert.await_count == 2
    assert index.upsert.await_args_list[0] == index.upsert.await_args_list[1]
    assert (await verify(restored, index))["verified"] == 4
    assert set(index.verify_ids.await_args.args[0]) == {"first", "bad", "recent", "tail"}
