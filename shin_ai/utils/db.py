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

from shin_ai.settings import get_settings
from shin_ai.utils.memory_lookup_filters import exact, parse_timestamp_epoch, sql_filter


@dataclass(frozen=True, slots=True)
class Memory:
    id: str
    document: str
    metadata: dict
    passage: str
    vector: bytes | None = None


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
    "CREATE TABLE IF NOT EXISTS embedding_spec(model TEXT NOT NULL, dimension INTEGER NOT NULL)",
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


class MemoryArchive:
    def __init__(self, path: Path, model: str):
        self.path = path
        self.model = model
        self._ready = False
        self._lock = threading.Lock()

    @staticmethod
    def _has_timestamp_column(db: sqlite3.Connection) -> bool:
        return any(row[1] == "timestamp" for row in db.execute("PRAGMA table_info(memories)"))

    @classmethod
    def _initialize(cls, db: sqlite3.Connection) -> None:
        db.execute("PRAGMA journal_mode=WAL")
        for statement in _TABLES:
            db.execute(statement)
        with db:
            if not cls._has_timestamp_column(db):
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

    def _check_vectors(self, db, vectors: dict[str, bytes]) -> None:
        dimension = len(next(iter(vectors.values()))) // 4
        if not dimension or any(len(v) != dimension * 4 for v in vectors.values()):
            raise ValueError("Inconsistent vector dimensions")
        spec = db.execute("SELECT model, dimension FROM embedding_spec").fetchone()
        if spec is None:
            db.execute("INSERT INTO embedding_spec VALUES (?,?)", (self.model, dimension))
        elif spec != (self.model, dimension):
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

    def reset_embeddings(self, *, expected_dimension: int | None = None, force: bool = False) -> bool:
        """Drop cached vectors and requeue memories when switching models or dimensions.

        Preserves all archived conversations and learned memories. Returns True if
        existing vectors were cleared, or False when already aligned (so an interrupted
        reembed can resume cleanly without recomputing completed batches).
        """
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            spec = db.execute("SELECT model, dimension FROM embedding_spec").fetchone()
            same_model = spec is not None and spec[0] == self.model
            same_dim = expected_dimension is None or (spec is not None and spec[1] == expected_dimension)
            if not force and spec is not None and same_model and same_dim:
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
            spec = db.execute("SELECT model,dimension FROM embedding_spec").fetchone()
            if spec and spec[0] != self.model:
                raise ValueError("Embedding model differs from the archive")
            return spec[1] if spec else None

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
def _archive(path: Path, model: str) -> MemoryArchive:
    return MemoryArchive(path, model)


def get_archive() -> MemoryArchive:
    settings = get_settings()
    return _archive(settings.memory.database_path, settings.embedding.model)
