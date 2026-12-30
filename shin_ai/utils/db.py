"""Durable conversation archive and transactional queue for the search index."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Generator, Iterable
from contextlib import closing, contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import orjson

from shin_ai.settings import (
    LEGACY_CHROMA_EMBEDDING_DIM,
    LEGACY_CHROMA_EMBEDDING_MODEL,
    EmbeddingSettings,
    EmbeddingSpec,
    get_settings,
)
from shin_ai.utils.memory_lookup_filters import exact, parse_timestamp_epoch, sql_filter


@dataclass(frozen=True, slots=True)
class Memory:
    id: str
    document: str
    metadata: dict
    passage: str
    vector: bytes | None = None


@dataclass(frozen=True, slots=True)
class ArchiveEmbeddingSpec:
    """Persisted archive vector identity. ``spec`` is None for legacy (model, dimension)-only rows."""

    model: str
    dimension: int
    spec: EmbeddingSpec | None = None


_TABLES = (
    """CREATE TABLE IF NOT EXISTS memories(
        id TEXT PRIMARY KEY,
        document TEXT NOT NULL,
        metadata TEXT NOT NULL,
        passage TEXT NOT NULL,
        indexed INTEGER NOT NULL DEFAULT 0,
        timestamp INTEGER
    )""",
    "CREATE TABLE IF NOT EXISTS vectors(id TEXT PRIMARY KEY, vector BLOB NOT NULL)",
    "CREATE TABLE IF NOT EXISTS embedding_spec(model TEXT NOT NULL, dimension INTEGER NOT NULL, spec TEXT)",
    """CREATE TABLE IF NOT EXISTS learned_memories(
        platform TEXT NOT NULL,
        scope_type TEXT NOT NULL,
        scope_id TEXT NOT NULL,
        chat_scope TEXT NOT NULL,
        note_key TEXT NOT NULL,
        importance INTEGER NOT NULL,
        value TEXT NOT NULL,
        source_chat_id TEXT NOT NULL,
        source_message_id TEXT NOT NULL,
        source_user_id TEXT NOT NULL,
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL,
        PRIMARY KEY (platform, scope_type, scope_id, chat_scope, note_key)
    )""",
)
_INDEXES = (
    "CREATE INDEX IF NOT EXISTS pending ON memories(indexed) WHERE indexed=0",
    "CREATE INDEX IF NOT EXISTS recent ON memories(timestamp DESC)",
    """CREATE INDEX IF NOT EXISTS chat ON memories(
        json_extract(metadata, '$.platform'), json_extract(metadata, '$.chat_id'),
        timestamp DESC
    )""",
    """CREATE INDEX IF NOT EXISTS learned_memories_rank ON learned_memories(
        platform, scope_type, scope_id, chat_scope, importance DESC, updated_at DESC, note_key ASC
    )""",
)

_LEGACY_E5_SPEC = EmbeddingSpec(model=LEGACY_CHROMA_EMBEDDING_MODEL)


class MemoryArchive:
    def __init__(self, path: Path, embedding: str | EmbeddingSpec | EmbeddingSettings):
        self.path = path
        if isinstance(embedding, EmbeddingSettings):
            self.spec = embedding.spec
        elif isinstance(embedding, EmbeddingSpec):
            self.spec = embedding
        elif isinstance(embedding, str):
            self.spec = EmbeddingSpec(model=embedding)
        else:
            raise TypeError("embedding must be a model name, EmbeddingSpec, or EmbeddingSettings")
        self._ready = False
        self._lock = threading.Lock()

    @property
    def model(self) -> str:
        return self.spec.model

    @staticmethod
    def _has_timestamp_column(db: sqlite3.Connection) -> bool:
        return any(row[1] == "timestamp" for row in db.execute("PRAGMA table_info(memories)"))

    @staticmethod
    def _has_spec_column(db: sqlite3.Connection) -> bool:
        return any(row[1] == "spec" for row in db.execute("PRAGMA table_info(embedding_spec)"))

    @classmethod
    def _initialize(cls, db: sqlite3.Connection) -> None:
        db.execute("PRAGMA journal_mode=WAL")
        for statement in _TABLES:
            db.execute(statement)
        with db:
            needs_timestamp = not cls._has_timestamp_column(db)
            needs_spec = not cls._has_spec_column(db)
            if needs_timestamp or needs_spec:
                db.execute("BEGIN IMMEDIATE")
                # Another process may have upgraded the archive while we waited.
                if not cls._has_timestamp_column(db):
                    db.create_function(
                        "_timestamp_epoch",
                        1,
                        lambda raw: parse_timestamp_epoch(orjson.loads(raw).get("timestamp")),
                    )
                    db.execute("ALTER TABLE memories ADD COLUMN timestamp INTEGER")
                    db.execute("UPDATE memories SET timestamp = _timestamp_epoch(metadata)")
                    db.execute("DROP INDEX IF EXISTS recent")
                    db.execute("DROP INDEX IF EXISTS chat")
                if not cls._has_spec_column(db):
                    # Leave existing legacy rows with spec=NULL rather than inferring provenance.
                    db.execute("ALTER TABLE embedding_spec ADD COLUMN spec TEXT")
            for statement in _INDEXES:
                db.execute(statement)

    @contextmanager
    def connect(self):
        if not self._ready:
            with self._lock:
                if not self._ready:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    with closing(sqlite3.connect(self.path)) as db:
                        self._initialize(db)
                    self._ready = True
        with closing(sqlite3.connect(self.path, timeout=2)) as db, db:
            yield db

    @staticmethod
    def _read_spec(db: sqlite3.Connection) -> ArchiveEmbeddingSpec | None:
        rows = db.execute("SELECT model, dimension, spec FROM embedding_spec").fetchall()
        if not rows:
            return None
        if len(rows) != 1:
            raise ValueError("Corrupt archive embedding_spec table")
        model, dimension, raw_spec = rows[0]
        if (
            not isinstance(model, str)
            or not model.strip()
            or isinstance(dimension, bool)
            or not isinstance(dimension, int)
            or dimension <= 0
        ):
            raise ValueError("Invalid persisted embedding specification")
        if raw_spec is None:
            return ArchiveEmbeddingSpec(model=model, dimension=dimension, spec=None)
        if not isinstance(raw_spec, str):
            raise ValueError("Invalid persisted embedding specification")
        parsed = EmbeddingSpec.from_json(raw_spec)
        if parsed.model != model:
            raise ValueError("Inconsistent archive embedding specification")
        return ArchiveEmbeddingSpec(model=model, dimension=dimension, spec=parsed)

    def _is_fully_aligned(self, stored: ArchiveEmbeddingSpec | None) -> bool:
        return (
            stored is not None
            and stored.spec is not None
            and stored.spec == self.spec
            and (self.spec.truncate_dim is None or stored.dimension == self.spec.truncate_dim)
        )

    def _validate_stored_spec(self, stored: ArchiveEmbeddingSpec) -> int:
        if stored.spec is not None:
            if stored.model != self.spec.model:
                raise ValueError("Embedding model differs from the archive")
            if stored.spec.truncate_dim != self.spec.truncate_dim or (
                self.spec.truncate_dim is not None and stored.dimension != self.spec.truncate_dim
            ):
                raise ValueError("Embedding dimension or truncation differs from the archive")
            if stored.spec != self.spec:
                raise ValueError("Embedding prompt configuration differs from the archive")
            return stored.dimension

        # Legacy (model, dimension)-only schema (pre-spec / d72ed11).
        if stored.model != self.spec.model:
            raise ValueError("Embedding model differs from the archive")
        if (
            stored.model == LEGACY_CHROMA_EMBEDDING_MODEL
            and stored.dimension == LEGACY_CHROMA_EMBEDDING_DIM
            and self.spec == _LEGACY_E5_SPEC
        ):
            return stored.dimension
        raise ValueError(
            "Archive uses legacy model/dimension-only embedding metadata without verified "
            "truncation or prompt provenance; run reembed to rebuild vectors"
        )

    def _check_vectors(self, db: sqlite3.Connection, vectors: dict[str, bytes]) -> None:
        dimension = len(next(iter(vectors.values()))) // 4
        if not dimension or any(len(v) != dimension * 4 for v in vectors.values()):
            raise ValueError("Inconsistent vector dimensions")
        if self.spec.truncate_dim is not None and dimension != self.spec.truncate_dim:
            raise ValueError("Embedding dimension differs from configured truncate_dim")
        stored = self._read_spec(db)
        if stored is None:
            if db.execute("SELECT 1 FROM vectors LIMIT 1").fetchone() is not None:
                raise ValueError("Archive has cached vectors without an embedding specification")
            db.execute(
                "INSERT INTO embedding_spec(model, dimension, spec) VALUES (?,?,?)",
                (self.spec.model, dimension, self.spec.to_json()),
            )
            return
        expected_dimension = self._validate_stored_spec(stored)
        if dimension != expected_dimension:
            raise ValueError("Embedding model or dimension differs from the archive")

    def insert(self, records: Iterable[Memory]) -> int:
        """Insert once, preserving the original record on repeated imports."""
        with self.connect() as db:
            count = 0
            vectors = {}
            for record in records:
                inserted = db.execute(
                    """INSERT INTO memories(id,document,metadata,passage,timestamp)
                       VALUES(?,?,?,?,?) ON CONFLICT(id) DO NOTHING""",
                    (
                        record.id,
                        record.document,
                        json.dumps(record.metadata, ensure_ascii=False),
                        record.passage,
                        parse_timestamp_epoch(record.metadata.get("timestamp")),
                    ),
                ).rowcount
                if not inserted:
                    document, metadata = db.execute(
                        "SELECT document,metadata FROM memories WHERE id=?", (record.id,)
                    ).fetchone()
                    if document != record.document or json.loads(metadata) != record.metadata:
                        raise ValueError("Memory ID already belongs to a different exchange")
                count += inserted
                if inserted and record.vector is not None:
                    vectors[record.id] = record.vector
            if vectors:
                self._check_vectors(db, vectors)
                db.executemany("INSERT INTO vectors VALUES(?,?)", vectors.items())
            return count

    def pending(self, limit: int) -> list[Memory]:
        with self.connect() as db:
            rows = db.execute(
                """SELECT m.id, document, metadata, passage, vector
                   FROM memories m LEFT JOIN vectors v ON v.id=m.id
                   WHERE indexed=0 ORDER BY m.rowid LIMIT ?""",
                (limit,),
            )
            return [Memory(key, doc, json.loads(meta), passage, vec) for key, doc, meta, passage, vec in rows]

    def cache_vectors(self, vectors: dict[str, bytes]) -> None:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self._check_vectors(db, vectors)
            db.executemany("INSERT OR IGNORE INTO vectors VALUES(?,?)", vectors.items())

    def acknowledge(self, ids: list[str]) -> None:
        with self.connect() as db:
            db.executemany("UPDATE memories SET indexed=1 WHERE id=?", ((key,) for key in ids))

    def requeue(self) -> None:
        with self.connect() as db:
            db.execute("UPDATE memories SET indexed=0 WHERE indexed=1")

    def embedding_spec(self) -> ArchiveEmbeddingSpec | None:
        """Return the persisted archive embedding spec without modifying the archive."""
        with self.connect() as db:
            return self._read_spec(db)

    def needs_reembed(self, *, force: bool = False) -> bool:
        """Return True when cached vectors must be cleared and recomputed for the active spec."""
        if force:
            return True
        with self.connect() as db:
            return not self._is_fully_aligned(self._read_spec(db))

    def reset_embeddings(self, *, force: bool = False) -> bool:
        """Drop cached vectors and requeue memories when switching models, truncation, or prompts.

        Preserves all archived conversations and learned memories. Returns True if
        existing vectors were cleared, or False when already aligned to the active
        full spec (so an interrupted reembed can resume cleanly without recomputing
        completed batches).
        """
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            stored = self._read_spec(db)
            if not force and self._is_fully_aligned(stored):
                return False
            db.execute("DELETE FROM vectors")
            db.execute("DELETE FROM embedding_spec")
            db.execute("UPDATE memories SET indexed=0 WHERE indexed=1")
            return True

    def status(self) -> dict:
        with self.connect() as db:
            return {
                "total": db.execute("SELECT count(*) FROM memories").fetchone()[0],
                "pending": db.execute("SELECT count(*) FROM memories WHERE indexed=0").fetchone()[0],
                "vectors": db.execute("SELECT count(*) FROM vectors").fetchone()[0],
            }

    def indexed_dimension(self) -> int | None:
        with self.connect() as db:
            stored = self._read_spec(db)
            if stored is None:
                if db.execute("SELECT 1 FROM vectors LIMIT 1").fetchone() is not None:
                    raise ValueError("Archive has cached vectors without an embedding specification")
                return None
            return self._validate_stored_spec(stored)

    def newest(self, where: dict, limit: int) -> list[tuple[str, dict, int]]:
        predicate, args = sql_filter(where)
        with self.connect() as db:
            rows = db.execute(
                f"""SELECT document,metadata,rowid FROM memories WHERE {predicate}
                    ORDER BY timestamp DESC, rowid DESC LIMIT ?""",
                [*args, limit],
            )
            return [(doc, json.loads(meta), rowid) for doc, meta, rowid in rows]

    def neighbors(
        self, metadata: dict, rowid: int, *, visibility: dict | None = None
    ) -> list[tuple[str, dict]]:
        """Return the closest visible exchanges in this chat, within one day."""
        epoch = parse_timestamp_epoch(metadata.get("timestamp"))
        if not epoch:
            return []
        clauses = []
        platform = metadata.get("platform")
        if platform not in ("Unknown", "", None):
            clauses.append(exact("platform", platform))
        for field in ("chat_id", "chat_title", "user_id"):
            value = metadata.get(field)
            if value and value != "Unknown":
                clauses.append(exact(field, value))
                break
        else:
            return []
        if visibility:
            clauses.append(visibility)
        predicate, args = sql_filter({"must": clauses})
        neighbors = []
        with self.connect() as db:
            for op, direction in (("<", "DESC"), (">", "ASC")):
                lo, hi = (epoch - 86400, epoch) if op == "<" else (epoch, epoch + 86400)
                row = db.execute(
                    f"""SELECT document,metadata FROM memories WHERE {predicate}
                        AND timestamp BETWEEN ? AND ?
                        AND (timestamp,rowid) {op} (?,?)
                        ORDER BY timestamp {direction}, rowid {direction}
                        LIMIT 1""",
                    [*args, lo, hi, epoch, rowid],
                ).fetchone()
                if row:
                    neighbors.append((row[0], json.loads(row[1])))
        return neighbors

    def candidates(self, ids: list[str], where: dict | None) -> dict[str, tuple[str, dict, int, bytes]]:
        if not ids:
            return {}
        predicate, args = sql_filter(where) if where else ("1", [])
        # CROSS JOIN keeps the short list of IDs first, avoiding a scan of the whole chat.
        with self.connect() as db:
            rows = db.execute(
                f"""SELECT m.id, m.document, m.metadata, m.rowid, v.vector
                    FROM json_each(?) j
                    CROSS JOIN memories m ON m.id = j.value
                    JOIN vectors v ON m.id = v.id
                    WHERE {predicate}""",
                [json.dumps(ids), *args],
            )
            return {key: (doc, json.loads(meta), rowid, vec) for key, doc, meta, rowid, vec in rows}

    def all_metadata(self, *, newest_first: bool = False) -> Generator[dict, None, None]:
        query = "SELECT metadata FROM memories"
        if newest_first:
            # The recent index streams equal timestamps in insertion order.
            query += " ORDER BY timestamp DESC, rowid ASC"
        with self.connect() as db:
            for (raw,) in db.execute(query):
                yield orjson.loads(raw)


@lru_cache(maxsize=1)
def _archive(path: Path, spec: EmbeddingSpec) -> MemoryArchive:
    return MemoryArchive(path, spec)


def get_archive() -> MemoryArchive:
    settings = get_settings()
    return _archive(settings.memory.database_path, settings.embedding.spec)
