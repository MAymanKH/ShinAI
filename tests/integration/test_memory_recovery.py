import json
import pickle
import sqlite3
import struct
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import numpy as np
import pytest

from shin_ai.services import memory_index
from shin_ai.services.chroma_recovery import import_chroma
from shin_ai.services.memory_admin import backup, sync, verify
from shin_ai.services.memory_index import QdrantIndex
from shin_ai.settings import EmbeddingSpec, MemorySettings
from shin_ai.utils.db import Memory, MemoryArchive

pytestmark = pytest.mark.integration

_SEGMENT = "11111111-2222-4333-8444-555555555555"
_FIRST = struct.pack("<ff", 1, 0)
_SECOND = struct.pack("<ff", 0, 1)


def _make_chroma_source(root, *, dim: int = 2, vec_a: bytes = _FIRST, vec_b: bytes = _SECOND):
    segment = root / _SEGMENT
    segment.mkdir(parents=True)
    vec_size = dim * 4
    data_offset = 4
    label_offset = data_offset + vec_size
    slot_size = label_offset + 8
    # Labels deliberately differ from physical slot order. There is no graph file.
    (segment / "header.bin").write_bytes(
        struct.pack(
            "<IQQQQQQiIQQQdQ", 1, 0, 16, 3, slot_size, label_offset, data_offset, 1, 0, 16, 32, 16, 0.36, 100
        )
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
            struct.pack(f"<I{vec_size}sQ", 0, vec, label)
            for label, vec in [(2, vec_b), (3, vec_a), (1, bytes(vec_size))]
        )
    )
    with closing(sqlite3.connect(root / "chroma.sqlite3")) as db, db:
        db.executescript(f"""
        CREATE TABLE collections(id,name,dimension);
        INSERT INTO collections VALUES('main','chat_memories',{dim}),('old','style_group',384);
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
                (3, "persistent://default/default/main", "first", 2, vec_b, None),
                (4, "persistent://default/default/main", "recent", 0, vec_b, None),
                (5, "persistent://default/default/main", "removed", 3, None, None),
                (6, "persistent://default/default/main", "first", 1, None, json.dumps({"username": "sam"})),
                (
                    7,
                    "persistent://default/default/main",
                    "tail",
                    2,
                    vec_a,
                    json.dumps({"chroma:document": "[Date]\nUser said hello\nContext: hidden"}),
                ),
                (8, "persistent://default/default/old", "first", 3, None, None),
            ],
        )
    return root


def _unit_vector_bytes(dim: int, index: int) -> bytes:
    vec = np.zeros(dim, dtype="<f4")
    vec[index] = 1.0
    return vec.tobytes()


class _FakeQdrantServer:
    """Minimal in-memory Qdrant 1.21.0 HTTP responder for QdrantIndex tests."""

    def __init__(
        self,
        *,
        size: int | None = None,
        distance: str = "Cosine",
        metadata: dict | None = None,
    ) -> None:
        self.size = size
        self.distance = distance
        self.metadata = metadata
        self.payload_schema: dict[str, str] = {}
        self.points: dict[str, dict] = {}
        self.requests: list[tuple[str, str]] = []
        self.fail_next_query = False

    async def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.split("/collections/", 1)[1]
        subpath = path.partition("/")[2]
        self.requests.append((request.method, subpath))
        if request.method == "GET" and subpath == "":
            if self.size is None:
                return httpx.Response(404, json={"status": {"error": "Not found"}})
            config: dict[str, object] = {
                "params": {"vectors": {"size": self.size, "distance": self.distance}}
            }
            if self.metadata is not None:
                config["metadata"] = self.metadata
            return httpx.Response(
                200,
                json={
                    "result": {
                        "points_count": len(self.points),
                        "config": config,
                        "payload_schema": self.payload_schema,
                    }
                },
            )
        if request.method == "PUT" and subpath == "":
            payload = json.loads(request.content)
            body = payload["vectors"]
            self.size = body["size"]
            self.distance = body["distance"]
            if "metadata" in payload:
                self.metadata = payload["metadata"]
            return httpx.Response(200, json={"result": True})
        if request.method == "PUT" and subpath == "index":
            body = json.loads(request.content)
            self.payload_schema[body["field_name"]] = body["field_schema"]
            return httpx.Response(200, json={"result": {"status": "completed"}})
        if request.method == "PUT" and subpath == "points":
            for point in json.loads(request.content)["points"]:
                self.points[point["id"]] = point
            return httpx.Response(200, json={"result": {"status": "completed"}})
        if request.method == "POST" and subpath == "points/count":
            return httpx.Response(200, json={"result": {"count": len(self.points)}})
        if request.method == "POST" and subpath == "points":
            ids = json.loads(request.content)["ids"]
            found = [
                {"id": pid, "payload": {"memory_id": self.points[pid]["payload"]["memory_id"]}}
                for pid in ids
                if pid in self.points
            ]
            return httpx.Response(200, json={"result": found})
        if request.method == "POST" and subpath == "points/query":
            if self.fail_next_query:
                self.fail_next_query = False
                return httpx.Response(503, json={"status": {"error": "unavailable"}})
            limit = json.loads(request.content).get("limit", 10)
            hits = [
                {"id": pid, "score": 1.0, "payload": {"memory_id": point["payload"]["memory_id"]}}
                for pid, point in list(self.points.items())[:limit]
            ]
            return httpx.Response(200, json={"result": {"points": hits}})
        raise AssertionError(f"Unhandled Qdrant request: {request.method} {request.url}")


def _make_legacy_archive(
    path,
    *,
    model: str,
    dim: int,
    memory_id: str = "m1",
    passage: str = "doc1",
):
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript(
            "CREATE TABLE memories(id TEXT PRIMARY KEY, document TEXT NOT NULL, metadata TEXT NOT NULL,"
            " passage TEXT NOT NULL, indexed INTEGER NOT NULL DEFAULT 0, timestamp INTEGER);"
            "CREATE TABLE vectors(id TEXT PRIMARY KEY, vector BLOB NOT NULL);"
            "CREATE TABLE embedding_spec(model TEXT NOT NULL, dimension INTEGER NOT NULL);"
        )
        db.execute(
            "INSERT INTO memories VALUES(?, 'doc1', '{}', ?, 1, 10)",
            (memory_id, passage),
        )
        db.execute("INSERT INTO embedding_spec VALUES(?, ?)", (model, dim))
        db.execute("INSERT INTO vectors VALUES(?, ?)", (memory_id, _unit_vector_bytes(dim, 0)))
    return path


@pytest.fixture
def source(tmp_path):
    return _make_chroma_source(tmp_path / "chroma")


@pytest.fixture
def archive_2d(tmp_path):
    return MemoryArchive(tmp_path / "memories_2d.sqlite3", "test/embedder-2d")


def test_import_refuses_unprovenanced_vectors_for_default_gemma_and_allows_e5_path(tmp_path):
    e5_source = _make_chroma_source(
        tmp_path / "chroma_e5",
        dim=1024,
        vec_a=_unit_vector_bytes(1024, 0),
        vec_b=_unit_vector_bytes(1024, 1),
    )

    # Default Gemma 2 config MUST NOT mislabel old Chroma vectors (neither live nor dry-run).
    gemma_archive = MemoryArchive(tmp_path / "gemma.sqlite3", "google/embeddinggemma-2")
    with pytest.raises(ValueError, match="--reembed-all"):
        import_chroma(e5_source, gemma_archive, dry_run=True)
    with pytest.raises(ValueError, match="--reembed-all"):
        import_chroma(e5_source, gemma_archive)
    assert not gemma_archive.path.exists()

    # --reembed-all works cleanly with Gemma 2 and leaves embedding_spec empty until sync.
    reembed_report = import_chroma(e5_source, gemma_archive, reembed_all=True)
    assert reembed_report == {"documents": 4, "recovered_vectors": 0, "needs_embedding": 4, "inserted": 4}
    assert gemma_archive.embedding_spec() is None
    assert gemma_archive.indexed_dimension() is None

    # Original E5 1024d path works without extra flags (preserving kit flags).
    e5_archive = MemoryArchive(tmp_path / "e5.sqlite3", "intfloat/multilingual-e5-large")
    report = import_chroma(e5_source, e5_archive)
    assert report == {"documents": 4, "recovered_vectors": 3, "needs_embedding": 1, "inserted": 4}
    assert e5_archive.indexed_dimension() == 1024
    assert e5_archive.embedding_spec().spec == EmbeddingSpec(model="intfloat/multilingual-e5-large")

    # E5 config with non-1024 Chroma dim or custom prompt overrides is rejected without --reembed-all.
    wrong_dim_source = _make_chroma_source(
        tmp_path / "chroma_768",
        dim=768,
        vec_a=_unit_vector_bytes(768, 0),
        vec_b=_unit_vector_bytes(768, 1),
    )
    with pytest.raises(ValueError, match="--reembed-all"):
        import_chroma(
            wrong_dim_source, MemoryArchive(tmp_path / "e5_bad.sqlite3", "intfloat/multilingual-e5-large")
        )

    custom_e5 = MemoryArchive(
        tmp_path / "e5_custom.sqlite3",
        EmbeddingSpec(model="intfloat/multilingual-e5-large", query_prefix="custom: "),
    )
    with pytest.raises(ValueError, match="--reembed-all"):
        import_chroma(e5_source, custom_e5)

    # Explicit source_model must match active model and cannot be combined with reembed_all.
    with pytest.raises(ValueError, match="differs from active embedding model"):
        import_chroma(e5_source, gemma_archive, source_model="intfloat/multilingual-e5-large")
    with pytest.raises(ValueError, match="Do not combine"):
        import_chroma(e5_source, gemma_archive, reembed_all=True, source_model="google/embeddinggemma-2")


def test_import_dry_run_preserves_legacy_destination_bytes_and_defers_destination_check(tmp_path):
    e5_source = _make_chroma_source(
        tmp_path / "chroma_e5",
        dim=1024,
        vec_a=_unit_vector_bytes(1024, 0),
        vec_b=_unit_vector_bytes(1024, 1),
    )
    legacy_path = _make_legacy_archive(
        tmp_path / "legacy_dest.sqlite3",
        model="intfloat/multilingual-e5-large",
        dim=1024,
        memory_id="e1",
        passage="passage: doc1",
    )
    before = legacy_path.read_bytes()
    e5_archive = MemoryArchive(legacy_path, "intfloat/multilingual-e5-large")

    # Dry-run validates the Chroma source without opening or mutating the legacy destination.
    report = import_chroma(e5_source, e5_archive, dry_run=True)
    assert report == {"documents": 4, "recovered_vectors": 3, "needs_embedding": 1, "inserted": 0}
    assert legacy_path.read_bytes() == before
    assert not (tmp_path / "legacy_dest.sqlite3-wal").exists()
    assert not (tmp_path / "legacy_dest.sqlite3-shm").exists()

    # Dry-run still runs source provenance checks while keeping destination byte-unchanged.
    gemma_on_legacy = MemoryArchive(legacy_path, "google/embeddinggemma-2")
    with pytest.raises(ValueError, match="--reembed-all"):
        import_chroma(e5_source, gemma_on_legacy, dry_run=True)
    assert legacy_path.read_bytes() == before

    # Actual import runs the deferred destination check and rejects the legacy archive.
    with pytest.raises(ValueError, match="legacy model/dimension-only"):
        import_chroma(e5_source, e5_archive)

    # Modern destination with mismatched dimension is untouched by dry-run and rejected on import.
    modern_path = tmp_path / "modern_dest.sqlite3"
    custom_archive = MemoryArchive(modern_path, "custom/embedder")
    custom_archive.insert([Memory("existing", "doc", {"timestamp": 1}, "p", _unit_vector_bytes(512, 0))])
    before_modern = modern_path.read_bytes()
    dry_custom = import_chroma(
        e5_source,
        MemoryArchive(modern_path, "custom/embedder"),
        dry_run=True,
        source_model="custom/embedder",
    )
    assert dry_custom == {"documents": 4, "recovered_vectors": 3, "needs_embedding": 1, "inserted": 0}
    assert modern_path.read_bytes() == before_modern
    with pytest.raises(ValueError, match="differs from existing archive dimension"):
        import_chroma(e5_source, custom_archive, source_model="custom/embedder")


@pytest.mark.parametrize(
    ("spec", "chroma_dim", "match"),
    [
        (EmbeddingSpec(model="google/embeddinggemma-2"), 1024, "native dimension 768"),
        (EmbeddingSpec(model="google/embeddinggemma-2"), 512, "native dimension 768"),
        (EmbeddingSpec(model="google/embeddinggemma-2", truncate_dim=1024), 1024, "exceeds native dimension"),
        (
            EmbeddingSpec(model="google/embeddinggemma-2", truncate_dim=512),
            768,
            "differs from configured truncate_dim",
        ),
        (EmbeddingSpec(model="intfloat/multilingual-e5-large"), 768, "native dimension 1024"),
        (
            EmbeddingSpec(model="intfloat/multilingual-e5-large", truncate_dim=2048),
            2048,
            "exceeds native dimension",
        ),
    ],
)
def test_explicit_source_model_rejects_impossible_known_model_dimensions(
    tmp_path, monkeypatch, spec, chroma_dim, match
):
    monkeypatch.setattr(
        memory_index,
        "get_embedding_service",
        lambda: pytest.fail("import_chroma must not load the embedding model"),
    )
    chroma_dir = _make_chroma_source(
        tmp_path / f"chroma_{chroma_dim}",
        dim=chroma_dim,
        vec_a=_unit_vector_bytes(chroma_dim, 0),
        vec_b=_unit_vector_bytes(chroma_dim, 1),
    )
    archive = MemoryArchive(tmp_path / "dest.sqlite3", spec)
    with pytest.raises(ValueError, match=match):
        import_chroma(chroma_dir, archive, dry_run=True, source_model=spec.model)
    with pytest.raises(ValueError, match=match):
        import_chroma(chroma_dir, archive, source_model=spec.model)
    assert not archive.path.exists()


@pytest.mark.parametrize(
    ("spec", "chroma_dim"),
    [
        (EmbeddingSpec(model="google/embeddinggemma-2"), 768),
        (EmbeddingSpec(model="google/embeddinggemma-2", truncate_dim=512), 512),
        (EmbeddingSpec(model="intfloat/multilingual-e5-large"), 1024),
        (EmbeddingSpec(model="intfloat/multilingual-e5-large", truncate_dim=512), 512),
        (EmbeddingSpec(model="custom/unknown-embedder"), 1024),
    ],
)
def test_explicit_source_model_allows_compatible_known_truncated_and_unknown_models(
    tmp_path, monkeypatch, spec, chroma_dim
):
    monkeypatch.setattr(
        memory_index,
        "get_embedding_service",
        lambda: pytest.fail("import_chroma must not load the embedding model"),
    )
    chroma_dir = _make_chroma_source(
        tmp_path / f"chroma_{chroma_dim}",
        dim=chroma_dim,
        vec_a=_unit_vector_bytes(chroma_dim, 0),
        vec_b=_unit_vector_bytes(chroma_dim, 1),
    )
    archive = MemoryArchive(tmp_path / "dest.sqlite3", spec)
    report = import_chroma(chroma_dir, archive, source_model=spec.model)
    assert report == {"documents": 4, "recovered_vectors": 3, "needs_embedding": 1, "inserted": 4}
    assert archive.indexed_dimension() == chroma_dim
    assert archive.embedding_spec().spec == spec


def test_import_respects_independent_checkpoints_and_preserves_source(source, archive_2d):
    original = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
    report = import_chroma(source, archive_2d, dry_run=True, source_model=archive_2d.model)
    assert report == {"documents": 4, "recovered_vectors": 3, "needs_embedding": 1, "inserted": 0}
    assert not archive_2d.path.exists()
    assert import_chroma(source, archive_2d, source_model=archive_2d.model)["inserted"] == 4
    assert import_chroma(source, archive_2d, source_model=archive_2d.model)["inserted"] == 0
    rows = {row.id: row for row in archive_2d.pending(10)}
    assert set(rows) == {"first", "bad", "recent", "tail"}
    assert rows["first"].vector == _FIRST
    assert rows["first"].metadata == {"timestamp": 10, "flag": True, "username": "sam"}
    assert rows["bad"].vector is None
    assert rows["recent"].vector == _SECOND
    assert rows["tail"].passage == "passage: User said hello"
    assert {p: p.read_bytes() for p in source.rglob("*") if p.is_file()} == original


def test_recovery_rejects_pickle_globals_and_allows_sqlite_only(source, archive_2d):
    (source / _SEGMENT / "index_metadata.pickle").write_bytes(pickle.dumps(str))
    with pytest.raises(pickle.UnpicklingError):
        import_chroma(source, archive_2d, source_model=archive_2d.model)
    assert import_chroma(source, archive_2d, reembed_all=True)["needs_embedding"] == 4
    assert archive_2d.status() == {"total": 4, "vectors": 0, "pending": 4}


def test_recovery_requires_index_metadata_when_vector_checkpoint_exists(source, archive_2d):
    (source / _SEGMENT / "index_metadata.pickle").unlink()
    with pytest.raises(FileNotFoundError):
        import_chroma(source, archive_2d, source_model=archive_2d.model)
    assert import_chroma(source, archive_2d, reembed_all=True)["needs_embedding"] == 4


@pytest.mark.parametrize("metadata_flushed", [True, False])
def test_unflushed_segments_replay_the_queue(source, archive_2d, metadata_flushed):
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

    preview = import_chroma(source, archive_2d, reembed_all=True, dry_run=True)
    assert preview["needs_embedding"] == 2
    assert import_chroma(source, archive_2d, source_model=archive_2d.model)["recovered_vectors"] == 2
    rows = {row.id: row for row in archive_2d.pending(10)}
    assert rows["recent"].document == ("recent" if metadata_flushed else "from queue")
    assert rows["recent"].vector == _SECOND
    assert rows["tail"].vector == _FIRST


def test_import_refuses_conflicting_ids(source, archive_2d):
    import_chroma(source, archive_2d, source_model=archive_2d.model)
    with closing(sqlite3.connect(source / "chroma.sqlite3")) as db, db:
        db.execute(
            "UPDATE embedding_metadata SET string_value='changed' WHERE id=1 AND key='chroma:document'"
        )
    with pytest.raises(ValueError, match="different exchange"):
        import_chroma(source, archive_2d, source_model=archive_2d.model)
    assert archive_2d.pending(1)[0].document == "first"


@pytest.mark.asyncio
async def test_backup_and_rebuild_from_cached_vectors(source, archive_2d, tmp_path):
    import_chroma(source, archive_2d, source_model=archive_2d.model)
    archive_2d.cache_vectors({"bad": _FIRST})
    index = AsyncMock()
    with pytest.raises(ValueError, match="Pending"):
        await verify(archive_2d, index)
    assert (await sync(archive_2d, index))["pending"] == 0
    destination = tmp_path / "backup.sqlite3"
    backup(archive_2d, destination)
    with pytest.raises(FileExistsError):
        backup(archive_2d, destination)
    restored = MemoryArchive(destination, archive_2d.spec)
    assert (await sync(restored, index, rebuild=True))["pending"] == 0
    assert index.upsert.await_count == 2
    assert index.upsert.await_args_list[0] == index.upsert.await_args_list[1]
    assert (await verify(restored, index))["verified"] == 4
    index.verify_collection.assert_awaited_once_with(2, 4, spec=restored.spec)
    assert set(index.verify_ids.await_args.args[0]) == {"first", "bad", "recent", "tail"}


@pytest.mark.asyncio
async def test_reembed_switches_model_truncation_prompts_guards_collection_and_resumes(tmp_path, monkeypatch):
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

    # 1. Refuses non-empty Qdrant collection BEFORE clearing SQLite vectors.
    stale_qdrant = _FakeQdrantServer(size=2)
    stale_qdrant.points["old-point"] = {"id": "old-point", "payload": {"memory_id": "m1"}}
    stale_index = QdrantIndex(
        MemorySettings(db_path, "http://test", "old_col", 1),
        transport=httpx.MockTransport(stale_qdrant.handle),
    )
    trunc_archive = MemoryArchive(db_path, EmbeddingSpec(model="google/embeddinggemma-2", truncate_dim=3))
    async with stale_index.client:
        with pytest.raises(ValueError, match="already contains points"):
            await sync(trunc_archive, stale_index, reembed=True)
    # SQLite vectors were NOT wiped because Qdrant check failed first.
    assert old_archive.status() == {"total": 2, "pending": 0, "vectors": 2}
    assert old_archive.indexed_dimension() == 2

    # 2. Fresh collection succeeds and persists full EmbeddingSpec (truncate_dim=3).
    encode_calls: list[object] = []
    output_dim = 3

    async def fake_encode_document(texts):
        encode_calls.append(texts)
        count = 1 if isinstance(texts, str) else len(texts)
        row = np.zeros(output_dim, dtype="<f4")
        row[0] = 1.0
        return np.tile(row, (count, 1))

    monkeypatch.setattr(
        memory_index,
        "get_embedding_service",
        lambda: SimpleNamespace(encode_document=fake_encode_document),
    )

    qdrant_trunc = _FakeQdrantServer()
    index_trunc = QdrantIndex(
        MemorySettings(db_path, "http://test", "gemma_3d", 1),
        transport=httpx.MockTransport(qdrant_trunc.handle),
    )
    async with index_trunc.client:
        status = await sync(trunc_archive, index_trunc, reembed=True)
        assert status == {"total": 2, "pending": 0, "vectors": 2}
        assert trunc_archive.indexed_dimension() == 3
        assert len(encode_calls) == 1
        assert (await verify(trunc_archive, index_trunc))["verified"] == 2

        # Rerunning reembed when already aligned does not wipe vectors or fail fresh-collection check.
        assert await sync(trunc_archive, index_trunc, reembed=True) == {
            "total": 2,
            "pending": 0,
            "vectors": 2,
        }
        assert len(encode_calls) == 1

    # 3. Switching from truncate_dim=3 to truncate_dim=None MUST invalidate and reembed!
    output_dim = 4
    full_archive = MemoryArchive(db_path, EmbeddingSpec(model="google/embeddinggemma-2", truncate_dim=None))
    qdrant_full = _FakeQdrantServer()
    index_full = QdrantIndex(
        MemorySettings(db_path, "http://test", "gemma_4d", 1),
        transport=httpx.MockTransport(qdrant_full.handle),
    )
    async with index_full.client:
        with pytest.raises(ValueError, match="truncation"):
            await verify(full_archive, index_trunc)
        status_full = await sync(full_archive, index_full, reembed=True)
        assert status_full == {"total": 2, "pending": 0, "vectors": 2}
        assert full_archive.indexed_dimension() == 4
        assert len(encode_calls) == 2
        assert (await verify(full_archive, index_full))["verified"] == 2

    # 4. Same-model, same-dim prompt override change MUST invalidate and reembed!
    prompt_archive = MemoryArchive(
        db_path, EmbeddingSpec(model="google/embeddinggemma-2", query_prefix="CustomQ: ")
    )
    qdrant_prompt = _FakeQdrantServer()
    index_prompt = QdrantIndex(
        MemorySettings(db_path, "http://test", "gemma_prompt", 1),
        transport=httpx.MockTransport(qdrant_prompt.handle),
    )
    async with index_prompt.client:
        with pytest.raises(ValueError, match="prompt configuration"):
            await verify(prompt_archive, index_full)
        await sync(prompt_archive, index_prompt, reembed=True)
        assert len(encode_calls) == 3
        assert (await verify(prompt_archive, index_prompt))["verified"] == 2

    # 5. Force re-embeds into a fresh collection even on the same spec.
    qdrant_forced = _FakeQdrantServer()
    index_forced = QdrantIndex(
        MemorySettings(db_path, "http://test", "gemma_forced", 1),
        transport=httpx.MockTransport(qdrant_forced.handle),
    )
    async with index_forced.client:
        await sync(prompt_archive, index_forced, reembed=True, force=True)
        assert len(encode_calls) == 4

    # Learned memories are completely untouched.
    with prompt_archive.connect() as db:
        row = db.execute("SELECT value FROM learned_memories WHERE scope_id='42'").fetchone()
    assert row == ("Ali",)


@pytest.mark.asyncio
async def test_reembed_resumes_after_partial_batch_without_recomputing_first_batch(tmp_path, monkeypatch):
    db_path = tmp_path / "resume.sqlite3"
    old_archive = MemoryArchive(db_path, "intfloat/multilingual-e5-large")
    old_archive.insert(
        [
            Memory("m1", "doc1", {"timestamp": 1}, "p1", _FIRST),
            Memory("m2", "doc2", {"timestamp": 2}, "p2", _SECOND),
        ]
    )
    old_archive.acknowledge(["m1", "m2"])

    new_archive = MemoryArchive(db_path, EmbeddingSpec(model="google/embeddinggemma-2"))
    encoded_batches: list[object] = []

    async def fake_encode_document(texts):
        encoded_batches.append(texts)
        count = 1 if isinstance(texts, str) else len(texts)
        return np.tile(np.array([1.0, 0.0, 0.0], dtype="<f4"), (count, 1))

    monkeypatch.setattr(
        memory_index,
        "get_embedding_service",
        lambda: SimpleNamespace(encode_document=fake_encode_document),
    )
    # Process one row per batch and interrupt after the first batch succeeds.
    real_index_batch = memory_index.index_batch
    calls = 0

    async def interrupting_batch(archive, index, limit=128):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("interrupted mid-reembed")
        return await real_index_batch(archive, index, limit=1)

    monkeypatch.setattr("shin_ai.services.memory_admin.index_batch", interrupting_batch)

    qdrant = _FakeQdrantServer()
    index = QdrantIndex(
        MemorySettings(db_path, "http://test", "gemma_resume", 1),
        transport=httpx.MockTransport(qdrant.handle),
    )
    async with index.client:
        with pytest.raises(RuntimeError, match="interrupted mid-reembed"):
            await sync(new_archive, index, reembed=True)
        assert new_archive.status() == {"total": 2, "pending": 1, "vectors": 1}
        assert len(qdrant.points) == 1

        # Resume with reembed=True: preserves batch 1 and finishes batch 2.
        status = await sync(new_archive, index, reembed=True)
        assert status == {"total": 2, "pending": 0, "vectors": 2}
        assert len(encoded_batches) == 2
        assert (await verify(new_archive, index))["verified"] == 2


@pytest.mark.asyncio
async def test_verify_rejects_qdrant_dimension_distance_count_and_legacy_d72ed11_mismatches(
    tmp_path, monkeypatch
):
    # Ensure verify NEVER loads the embedding model.
    monkeypatch.setattr(
        memory_index,
        "get_embedding_service",
        lambda: pytest.fail("verify must not load the embedding model"),
    )

    # 1. Legacy d72ed11 Gemma 2 archive supports backup, fails verify, and upgrades via reembed.
    legacy_path = tmp_path / "d72ed11.sqlite3"
    with closing(sqlite3.connect(legacy_path)) as db, db:
        db.executescript(
            "CREATE TABLE memories(id TEXT PRIMARY KEY, document TEXT NOT NULL, metadata TEXT NOT NULL,"
            " passage TEXT NOT NULL, indexed INTEGER NOT NULL DEFAULT 0, timestamp INTEGER);"
            "CREATE TABLE vectors(id TEXT PRIMARY KEY, vector BLOB NOT NULL);"
            "CREATE TABLE embedding_spec(model TEXT NOT NULL, dimension INTEGER NOT NULL);"
            "INSERT INTO memories VALUES('m1','doc1','{}','doc1',1,10);"
            "INSERT INTO embedding_spec VALUES('google/embeddinggemma-2', 512);"
        )
        db.execute("INSERT INTO vectors VALUES('m1', ?)", (_unit_vector_bytes(512, 0),))

    legacy_archive = MemoryArchive(legacy_path, EmbeddingSpec(model="google/embeddinggemma-2"))
    backup(legacy_archive, tmp_path / "d72ed11_backup.sqlite3")
    qdrant_512 = _FakeQdrantServer(size=512)
    qdrant_512.points[memory_index.point_id("m1")] = {
        "id": memory_index.point_id("m1"),
        "payload": {"memory_id": "m1"},
    }
    index_512 = QdrantIndex(
        MemorySettings(legacy_path, "http://test", "gemma_512", 1),
        transport=httpx.MockTransport(qdrant_512.handle),
    )
    async with index_512.client:
        with pytest.raises(ValueError, match="legacy model/dimension-only"):
            await verify(legacy_archive, index_512)

    # 2. Modern archive with Qdrant mismatches (missing collection, wrong dim, wrong distance, extra point).
    modern_path = tmp_path / "modern.sqlite3"
    archive = MemoryArchive(modern_path, EmbeddingSpec(model="google/embeddinggemma-2"))
    archive.insert([Memory("m1", "doc1", {"timestamp": 1}, "p1", _unit_vector_bytes(3, 0))])
    archive.acknowledge(["m1"])

    empty_qdrant = _FakeQdrantServer()
    empty_index = QdrantIndex(
        MemorySettings(modern_path, "http://test", "missing_col", 1),
        transport=httpx.MockTransport(empty_qdrant.handle),
    )
    async with empty_index.client:
        with pytest.raises(ValueError, match="does not exist"):
            await verify(archive, empty_index)

    wrong_dim_qdrant = _FakeQdrantServer(size=1024, metadata={"embedding_spec": archive.spec.to_dict()})
    wrong_dim_qdrant.points[memory_index.point_id("m1")] = {
        "id": memory_index.point_id("m1"),
        "payload": {"memory_id": "m1"},
    }
    wrong_dim_index = QdrantIndex(
        MemorySettings(modern_path, "http://test", "wrong_dim", 1),
        transport=httpx.MockTransport(wrong_dim_qdrant.handle),
    )
    async with wrong_dim_index.client:
        with pytest.raises(ValueError, match="archive dimension"):
            await verify(archive, wrong_dim_index)

    wrong_dist_qdrant = _FakeQdrantServer(
        size=3, distance="Dot", metadata={"embedding_spec": archive.spec.to_dict()}
    )
    wrong_dist_qdrant.points[memory_index.point_id("m1")] = {
        "id": memory_index.point_id("m1"),
        "payload": {"memory_id": "m1"},
    }
    wrong_dist_index = QdrantIndex(
        MemorySettings(modern_path, "http://test", "wrong_dist", 1),
        transport=httpx.MockTransport(wrong_dist_qdrant.handle),
    )
    async with wrong_dist_index.client:
        with pytest.raises(ValueError, match="Cosine"):
            await verify(archive, wrong_dist_index)

    extra_point_qdrant = _FakeQdrantServer(size=3, metadata={"embedding_spec": archive.spec.to_dict()})
    extra_point_qdrant.points[memory_index.point_id("m1")] = {
        "id": memory_index.point_id("m1"),
        "payload": {"memory_id": "m1"},
    }
    extra_point_qdrant.points[memory_index.point_id("stale")] = {
        "id": memory_index.point_id("stale"),
        "payload": {"memory_id": "stale"},
    }
    extra_point_index = QdrantIndex(
        MemorySettings(modern_path, "http://test", "extra_pts", 1),
        transport=httpx.MockTransport(extra_point_qdrant.handle),
    )
    async with extra_point_index.client:
        with pytest.raises(ValueError, match="point count differs"):
            await verify(archive, extra_point_index)

    # 3. Legacy two-column E5 1024d archive is ALSO rejected until reembedded (could have
    # d72ed11 prompt overrides), while backup and status still work.
    e5_path = tmp_path / "e5_verify.sqlite3"
    with closing(sqlite3.connect(e5_path)) as db, db:
        db.executescript(
            "CREATE TABLE memories(id TEXT PRIMARY KEY, document TEXT NOT NULL, metadata TEXT NOT NULL,"
            " passage TEXT NOT NULL, indexed INTEGER NOT NULL DEFAULT 0, timestamp INTEGER);"
            "CREATE TABLE vectors(id TEXT PRIMARY KEY, vector BLOB NOT NULL);"
            "CREATE TABLE embedding_spec(model TEXT NOT NULL, dimension INTEGER NOT NULL);"
            "INSERT INTO memories VALUES('e1','doc1','{}','passage: doc1',1,10);"
            "INSERT INTO embedding_spec VALUES('intfloat/multilingual-e5-large', 1024);"
        )
        db.execute("INSERT INTO vectors VALUES('e1', ?)", (_unit_vector_bytes(1024, 0),))

    e5_archive = MemoryArchive(e5_path, EmbeddingSpec(model="intfloat/multilingual-e5-large"))
    backup(e5_archive, tmp_path / "e5_legacy_backup.sqlite3")
    assert e5_archive.status() == {"total": 1, "pending": 0, "vectors": 1}
    e5_qdrant = _FakeQdrantServer(size=1024, metadata={"embedding_spec": e5_archive.spec.to_dict()})
    e5_qdrant.points[memory_index.point_id("e1")] = {
        "id": memory_index.point_id("e1"),
        "payload": {"memory_id": "e1"},
    }
    e5_index = QdrantIndex(
        MemorySettings(e5_path, "http://test", "e5_col", 1),
        transport=httpx.MockTransport(e5_qdrant.handle),
    )
    async with e5_index.client:
        with pytest.raises(ValueError, match="legacy model/dimension-only"):
            await verify(e5_archive, e5_index)
        with pytest.raises(ValueError, match="legacy model/dimension-only"):
            await sync(e5_archive, e5_index)
        with pytest.raises(ValueError, match="legacy model/dimension-only"):
            await sync(e5_archive, e5_index, rebuild=True)

    # Reembed into a fresh collection succeeds and writes full spec to SQLite and Qdrant.
    monkeypatch.setattr(
        memory_index,
        "get_embedding_service",
        lambda: SimpleNamespace(
            encode_document=AsyncMock(return_value=np.array([[1.0, *([0.0] * 1023)]], dtype="<f4"))
        ),
    )
    fresh_e5_qdrant = _FakeQdrantServer()
    fresh_e5_index = QdrantIndex(
        MemorySettings(e5_path, "http://test", "e5_fresh", 1),
        transport=httpx.MockTransport(fresh_e5_qdrant.handle),
    )
    async with fresh_e5_index.client:
        assert (await sync(e5_archive, fresh_e5_index, reembed=True))["pending"] == 0
        assert e5_archive.embedding_spec().spec == e5_archive.spec
        assert fresh_e5_qdrant.metadata == {"embedding_spec": e5_archive.spec.to_dict()}
        assert (await verify(e5_archive, fresh_e5_index))["verified"] == 1


def test_memory_admin_cli_import_chroma_flags(source, archive_2d, monkeypatch, capsys):
    from shin_ai.services import memory_admin

    monkeypatch.setattr(memory_admin, "get_archive", lambda: archive_2d)
    monkeypatch.setattr(
        "sys.argv",
        ["memory_admin", "import-chroma", str(source), "--dry-run", "--source-model", archive_2d.model],
    )
    memory_admin.main()
    out = json.loads(capsys.readouterr().out)
    assert out == {"documents": 4, "recovered_vectors": 3, "needs_embedding": 1, "inserted": 0}

    monkeypatch.setattr(
        "sys.argv",
        ["memory_admin", "import-chroma", str(source), "--reembed-all"],
    )
    memory_admin.main()
    out = json.loads(capsys.readouterr().out)
    assert out == {"documents": 4, "recovered_vectors": 0, "needs_embedding": 4, "inserted": 4}


@pytest.mark.asyncio
async def test_same_dimension_prompt_change_rejects_old_qdrant_on_verify_write_and_search(
    tmp_path, monkeypatch
):
    from shin_ai.utils import memory_lookup

    db_path = tmp_path / "same_dim_prompt.sqlite3"
    v1_spec = EmbeddingSpec(model="google/embeddinggemma-2")
    v2_spec = EmbeddingSpec(model="google/embeddinggemma-2", query_prefix="CustomQ: ")

    archive_v1 = MemoryArchive(db_path, v1_spec)
    archive_v1.insert(
        [
            Memory(
                "m1",
                "User (Sam) said: alpha",
                {"platform": "telegram", "chat_id": "20", "username": "sam", "timestamp": 10},
                "alpha",
                _unit_vector_bytes(4, 0),
            ),
            Memory(
                "m2",
                "User (Sam) said: beta",
                {"platform": "telegram", "chat_id": "20", "username": "sam", "timestamp": 20},
                "beta",
                _unit_vector_bytes(4, 1),
            ),
        ]
    )
    qdrant_v1 = _FakeQdrantServer()
    index_v1 = QdrantIndex(
        MemorySettings(db_path, "http://test", "gemma_v1", 1),
        transport=httpx.MockTransport(qdrant_v1.handle),
    )
    async with index_v1.client:
        assert (await sync(archive_v1, index_v1))["pending"] == 0
        assert (await verify(archive_v1, index_v1))["verified"] == 2
        assert qdrant_v1.metadata == {"embedding_spec": v1_spec.to_dict()}

    # Re-embed with same model & same 4d dimension, but different query_prefix into a fresh collection.
    async def fake_encode_v2(texts):
        count = 1 if isinstance(texts, str) else len(texts)
        row = np.array([0.0, 0.0, 1.0, 0.0], dtype="<f4")
        return np.tile(row, (count, 1))

    monkeypatch.setattr(
        memory_index,
        "get_embedding_service",
        lambda: SimpleNamespace(encode_document=fake_encode_v2),
    )
    archive_v2 = MemoryArchive(db_path, v2_spec)
    qdrant_v2 = _FakeQdrantServer()
    index_v2 = QdrantIndex(
        MemorySettings(db_path, "http://test", "gemma_v2", 1),
        transport=httpx.MockTransport(qdrant_v2.handle),
    )
    async with index_v2.client:
        assert (await sync(archive_v2, index_v2, reembed=True))["pending"] == 0
        assert (await verify(archive_v2, index_v2))["verified"] == 2

    # Now point archive_v2 at the ORIGINAL Qdrant collection (identical IDs, count=2, dim=4, Cosine!).
    stale_v1_index = QdrantIndex(
        MemorySettings(db_path, "http://test", "gemma_v1", 1),
        transport=httpx.MockTransport(qdrant_v1.handle),
    )
    qdrant_v1.requests.clear()
    async with stale_v1_index.client:
        # 1. verify MUST reject the mismatched same-dim collection.
        with pytest.raises(ValueError, match="embedding_spec differs"):
            await verify(archive_v2, stale_v1_index)

        # 2. Index write MUST reject before upserting any points.
        archive_v2.insert(
            [
                Memory(
                    "m3",
                    "User (Sam) said: gamma",
                    {"platform": "telegram", "chat_id": "20", "username": "sam", "timestamp": 30},
                    "gamma",
                    _unit_vector_bytes(4, 2),
                )
            ]
        )
        with pytest.raises(ValueError, match="embedding_spec differs"):
            await memory_index.index_batch(archive_v2, stale_v1_index)
        assert memory_index.point_id("m3") not in qdrant_v1.points

        # 3. Direct semantic search MUST reject and never send points/query.
        qdrant_v1.requests.clear()
        with pytest.raises(ValueError, match="embedding_spec differs"):
            await stale_v1_index.search([0.0, 0.0, 1.0, 0.0], None, 4, spec=v2_spec)
        assert ("POST", "points/query") not in qdrant_v1.requests

        # 4. memory_lookup_tool MUST reject semantic search before encoding, preserve metadata
        # fallback, and keep offline SQLite metadata reads working.
        monkeypatch.setattr(memory_lookup, "get_archive", lambda: archive_v2)
        monkeypatch.setattr(memory_lookup, "get_index", lambda: stale_v1_index)
        monkeypatch.setattr(
            memory_lookup,
            "get_embedding_service",
            lambda: pytest.fail("mismatched Qdrant must fail before encoding query"),
        )
        pure_semantic = json.loads(await memory_lookup.memory_lookup_tool(keywords="alpha"))
        assert "unavailable" in pure_semantic["error"]
        with_fallback = json.loads(
            await memory_lookup.memory_lookup_tool(keywords="alpha", usernames=["sam"])
        )
        assert with_fallback["count"] == 3
        offline_meta = json.loads(await memory_lookup.memory_lookup_tool(usernames=["sam"]))
        assert offline_meta["count"] == 3
        assert ("POST", "points/query") not in qdrant_v1.requests


@pytest.mark.asyncio
async def test_qdrant_spec_validation_caches_repeated_reads_and_revalidates_after_error(
    tmp_path, monkeypatch
):
    from shin_ai.utils import memory_lookup

    db_path = tmp_path / "cache.sqlite3"
    spec = EmbeddingSpec(model="google/embeddinggemma-2")
    archive = MemoryArchive(db_path, spec)
    archive.insert(
        [
            Memory(
                "m1",
                "User (Sam) said: hello",
                {"platform": "telegram", "chat_id": "20", "username": "sam", "timestamp": 10},
                "hello",
                _unit_vector_bytes(4, 0),
            )
        ]
    )

    qdrant = _FakeQdrantServer()
    writer_index = QdrantIndex(
        MemorySettings(db_path, "http://test", "gemma_cache", 1),
        transport=httpx.MockTransport(qdrant.handle),
    )
    async with writer_index.client:
        assert (await sync(archive, writer_index))["pending"] == 0
        # After write validation, first search on the same index does ZERO extra GET requests.
        qdrant.requests.clear()
        hits = await writer_index.search([1.0, 0.0, 0.0, 0.0], None, 4, spec=spec)
        assert hits == [("m1", 1.0)]
        assert qdrant.requests == [("POST", "points/query")]

    # Fresh reader index validates ONCE on first search, then issues zero GETs on repeated reads.
    reader_index = QdrantIndex(
        MemorySettings(db_path, "http://test", "gemma_cache", 1),
        transport=httpx.MockTransport(qdrant.handle),
    )
    monkeypatch.setattr(memory_lookup, "get_archive", lambda: archive)
    monkeypatch.setattr(memory_lookup, "get_index", lambda: reader_index)
    monkeypatch.setattr(
        memory_lookup,
        "get_embedding_service",
        lambda: SimpleNamespace(encode_query=AsyncMock(return_value=np.array([1.0, 0.0, 0.0, 0.0]))),
    )
    qdrant.requests.clear()
    async with reader_index.client:
        first = json.loads(
            await memory_lookup.memory_lookup_tool(keywords="hello", chat_scope=("telegram", 20))
        )
        assert first["count"] == 1
        assert qdrant.requests == [("GET", ""), ("POST", "points/query")]

        qdrant.requests.clear()
        for _ in range(3):
            repeated = json.loads(
                await memory_lookup.memory_lookup_tool(keywords="hello", chat_scope=("telegram", 20))
            )
            assert repeated["count"] == 1
        assert qdrant.requests == [("POST", "points/query")] * 3

        # After a Qdrant error clears validation cache, recovery re-validates once with GET "".
        qdrant.fail_next_query = True
        qdrant.requests.clear()
        with pytest.raises(httpx.HTTPStatusError):
            await reader_index.search([1.0, 0.0, 0.0, 0.0], None, 4, spec=spec)
        assert not reader_index.available
        reader_index.retry_at = 0.0

        qdrant.requests.clear()
        hits = await reader_index.search([1.0, 0.0, 0.0, 0.0], None, 4, spec=spec)
        assert hits == [("m1", 1.0)]
        assert qdrant.requests == [("GET", ""), ("POST", "points/query")]


@pytest.mark.asyncio
async def test_legacy_populated_qdrant_without_metadata_is_rejected_and_rebuilt_from_verified_sqlite(
    tmp_path, monkeypatch
):
    db_path = tmp_path / "verified_sqlite.sqlite3"
    spec = EmbeddingSpec(model="google/embeddinggemma-2")
    archive = MemoryArchive(db_path, spec)
    archive.insert(
        [
            Memory("m1", "doc1", {"timestamp": 1}, "p1", _unit_vector_bytes(4, 0)),
            Memory("m2", "doc2", {"timestamp": 2}, "p2", _unit_vector_bytes(4, 1)),
        ]
    )
    archive.acknowledge(["m1", "m2"])

    # Legacy populated Qdrant collection: matching dim/Cosine/IDs/count, NO config.metadata.
    legacy_qdrant = _FakeQdrantServer(size=4, distance="Cosine", metadata=None)
    for key in ("m1", "m2"):
        legacy_qdrant.points[memory_index.point_id(key)] = {
            "id": memory_index.point_id(key),
            "payload": {"memory_id": key},
        }
    legacy_index = QdrantIndex(
        MemorySettings(db_path, "http://test", "legacy_col", 1),
        transport=httpx.MockTransport(legacy_qdrant.handle),
    )

    monkeypatch.setattr(
        memory_index,
        "get_embedding_service",
        lambda: pytest.fail("legacy Qdrant rebuild from verified SQLite must not load the model"),
    )

    async with legacy_index.client:
        with pytest.raises(ValueError, match="lacks persisted embedding_spec metadata"):
            await verify(archive, legacy_index)
        with pytest.raises(ValueError, match="lacks persisted embedding_spec metadata"):
            await legacy_index.search([1.0, 0.0, 0.0, 0.0], None, 4, spec=spec)
        assert ("POST", "points/query") not in legacy_qdrant.requests
        with pytest.raises(ValueError, match="lacks persisted embedding_spec metadata"):
            await sync(archive, legacy_index, rebuild=True)

    # Empty legacy collection without metadata is also rejected by reembed before wiping SQLite.
    empty_legacy_qdrant = _FakeQdrantServer(size=4, distance="Cosine", metadata=None)
    empty_legacy_index = QdrantIndex(
        MemorySettings(db_path, "http://test", "empty_legacy", 1),
        transport=httpx.MockTransport(empty_legacy_qdrant.handle),
    )
    async with empty_legacy_index.client:
        with pytest.raises(ValueError, match="lacks persisted embedding_spec metadata"):
            await sync(archive, empty_legacy_index, reembed=True, force=True)
    assert archive.status()["vectors"] == 2

    # Rebuilding into a fresh collection reuses cached SQLite vectors without re-embedding.
    fresh_qdrant = _FakeQdrantServer()
    fresh_index = QdrantIndex(
        MemorySettings(db_path, "http://test", "fresh_col", 1),
        transport=httpx.MockTransport(fresh_qdrant.handle),
    )
    async with fresh_index.client:
        assert (await sync(archive, fresh_index, rebuild=True)) == {"total": 2, "pending": 0, "vectors": 2}
        assert fresh_qdrant.metadata == {"embedding_spec": spec.to_dict()}
        assert (await verify(archive, fresh_index))["verified"] == 2
        assert len(await fresh_index.search([1.0, 0.0, 0.0, 0.0], None, 4, spec=spec)) == 2


@pytest.mark.asyncio
async def test_direct_chroma_e5_migration_writes_full_spec_to_sqlite_and_qdrant(tmp_path, monkeypatch):
    e5_source = _make_chroma_source(
        tmp_path / "chroma_e5_full",
        dim=1024,
        vec_a=_unit_vector_bytes(1024, 0),
        vec_b=_unit_vector_bytes(1024, 1),
    )
    e5_spec = EmbeddingSpec(model="intfloat/multilingual-e5-large")
    archive = MemoryArchive(tmp_path / "e5_migrated.sqlite3", e5_spec)

    # Default E5 1024d Chroma import works without extra flags and persists full spec in SQLite.
    report = import_chroma(e5_source, archive)
    assert report == {"documents": 4, "recovered_vectors": 3, "needs_embedding": 1, "inserted": 4}
    assert archive.embedding_spec().spec == e5_spec

    # Fill the single invalid vector so sync/verify exercise the full Chroma -> SQLite -> Qdrant path.
    monkeypatch.setattr(
        memory_index,
        "get_embedding_service",
        lambda: SimpleNamespace(
            encode_document=AsyncMock(return_value=np.array([[1.0, *([0.0] * 1023)]], dtype="<f4"))
        ),
    )
    qdrant = _FakeQdrantServer()
    index = QdrantIndex(
        MemorySettings(archive.path, "http://test", "e5_migrated", 1),
        transport=httpx.MockTransport(qdrant.handle),
    )
    async with index.client:
        assert (await sync(archive, index)) == {"total": 4, "pending": 0, "vectors": 4}
        assert qdrant.metadata == {"embedding_spec": e5_spec.to_dict()}
        monkeypatch.setattr(
            memory_index,
            "get_embedding_service",
            lambda: pytest.fail("verify must not load the embedding model"),
        )
        assert (await verify(archive, index))["verified"] == 4
