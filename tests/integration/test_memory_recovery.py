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


@pytest.mark.parametrize("metadata_flushed", [True, False])
def test_unflushed_segments_replay_the_queue(source, memory_archive, metadata_flushed):
    (source / _SEGMENT / "index_metadata.pickle").unlink()
    with closing(sqlite3.connect(source / "chroma.sqlite3")) as db, db:
        db.execute("DELETE FROM max_seq_id WHERE segment_id=?", (_SEGMENT,))
        # Keep the queued add for 'recent' and the later upsert for 'tail'.
        db.execute("DELETE FROM embeddings_queue WHERE seq_id NOT IN (4,7)")
        db.execute("DELETE FROM embeddings WHERE embedding_id != 'recent'")
        db.execute(
            "UPDATE embeddings_queue SET metadata=? WHERE seq_id=4",
            (json.dumps({"chroma:document": "from queue"}),),
        )
        if not metadata_flushed:
            db.execute("DELETE FROM max_seq_id")
            db.execute("DELETE FROM embeddings")

    preview = import_chroma(source, memory_archive, reembed_all=True, dry_run=True)
    assert preview["needs_embedding"] == 2
    assert import_chroma(source, memory_archive)["recovered_vectors"] == 2
    rows = {row.id: row for row in memory_archive.pending(10)}
    assert rows["recent"].document == ("recent" if metadata_flushed else "from queue")
    assert rows["recent"].vector == _SECOND
    assert rows["tail"].vector == _FIRST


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


@pytest.mark.asyncio
async def test_reembed_switches_model_preserves_learned_memories_and_resumes(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    from shin_ai.services import memory_index
    from shin_ai.utils.db import Memory

    db_path = tmp_path / "memories.sqlite3"
    old_archive = MemoryArchive(db_path, "intfloat/multilingual-e5-large")
    old_archive.insert(
        [
            Memory("m1", "doc1", {"timestamp": 1}, "passage: User (Ali) said: hi", _FIRST),
            Memory("m2", "doc2", {"timestamp": 2}, "User (Sam) said: hello", _SECOND),
        ]
    )
    old_archive.acknowledge(["m1", "m2"])
    with old_archive.connect() as db:
        db.execute(
            """INSERT INTO learned_memories
               (platform,scope_type,scope_id,chat_scope,note_key,importance,value,
                source_chat_id,source_message_id,source_user_id,created_at,updated_at)
               VALUES('telegram','user','42','','preferred_name',3,'Ali','-1','m1','42',1,1)"""
        )

    new_archive = MemoryArchive(db_path, "google/embeddinggemma-2")
    with pytest.raises(ValueError, match="Embedding model differs"):
        new_archive.indexed_dimension()

    encode_calls: list[object] = []

    async def fake_encode_document(texts):
        encode_calls.append(texts)
        count = 1 if isinstance(texts, str) else len(texts)
        return np.tile(np.array([1.0, 0.0, 0.0], dtype="<f4"), (count, 1))

    monkeypatch.setattr(
        memory_index,
        "get_embedding_service",
        lambda: SimpleNamespace(encode_document=fake_encode_document),
    )
    index = AsyncMock()

    status = await sync(new_archive, index, reembed=True)
    assert status == {"total": 2, "pending": 0, "vectors": 2}
    assert new_archive.indexed_dimension() == 3
    assert len(encode_calls) == 1

    # Rerunning reembed when already on the target model/dimension does not wipe vectors.
    status_again = await sync(new_archive, index, reembed=True)
    assert status_again == {"total": 2, "pending": 0, "vectors": 2}
    assert len(encode_calls) == 1

    # Force re-embeds even on the same model/dimension.
    await sync(new_archive, index, reembed=True, force=True)
    assert len(encode_calls) == 2

    # Learned memories are completely untouched.
    with new_archive.connect() as db:
        row = db.execute("SELECT value FROM learned_memories WHERE scope_id='42'").fetchone()
    assert row == ("Ali",)
