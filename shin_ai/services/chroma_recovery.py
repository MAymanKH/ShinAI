"""Offline, read-only recovery of ShinAI's Chroma 1.5.x chat_memories collection."""

from __future__ import annotations

import json
import pickle
import sqlite3
import struct
import uuid
from collections import defaultdict
from contextlib import ExitStack, closing
from itertools import batched, groupby
from pathlib import Path

import numpy as np

from shin_ai.utils.db import Memory, MemoryArchive

_HEADER = struct.Struct("<IQQQQQQiIQQQdQ")
_LABEL = struct.Struct("<Q")
_DOCUMENT = "chroma:document"
_ADD, _UPDATE, _UPSERT, _DELETE = range(4)


class _PlainData(pickle.Unpickler):
    """Chroma's Rust writer stores plain maps. Never load Python globals."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError("Unsupported object in index metadata")


class _LevelZero:
    """Read only vector slots and external labels. Never load graph links."""

    def __init__(self, segment: Path, dimension: int, stack: ExitStack):
        with (segment / "header.bin").open("rb") as f:
            header = _HEADER.unpack(f.read(_HEADER.size))
        version, offset, capacity, count, slot, label, data = header[:7]
        self.size = dimension * 4
        if (
            version != 1
            or offset != 0
            or count > capacity
            or not 4 <= data <= 65536
            or label != data + self.size
            or slot != label + _LABEL.size
        ):
            raise ValueError("Unsupported HNSW layout. Use --reembed-all to recover from SQLite alone.")
        with (segment / "index_metadata.pickle").open("rb") as f:
            meta = _PlainData(f).load()
        forward, reverse = meta["id_to_label"], meta["label_to_id"]
        if len(forward) != len(reverse) or any(reverse.get(v) != k for k, v in forward.items()):
            raise ValueError("Inconsistent HNSW label maps. Use --reembed-all.")
        del meta, forward  # Release the full ID map before building the offset table.
        self.file = stack.enter_context((segment / "data_level0.bin").open("rb"))
        self.offsets = {}
        for i in range(count):
            buf = self.file.read(slot)
            if len(buf) < slot:
                break
            if buf[2] & 1:  # HNSW deletion mark
                continue
            key = reverse.get(_LABEL.unpack_from(buf, label)[0])
            if key is not None:
                # A duplicate label cannot be assigned to either slot safely.
                self.offsets[key] = None if key in self.offsets else i * slot + data

    def get(self, key: str) -> bytes | None:
        pos = self.offsets.get(key)
        if pos is None:
            return None
        self.file.seek(pos)
        return self.file.read(self.size)


def _sequence(value) -> int:
    # Until the first flush, the queue is the only source for this segment.
    if value is None:
        return -1
    return int.from_bytes(value, "big") if isinstance(value, bytes) else int(value)


def _documents(db, segment):
    rows = db.execute(
        """SELECT e.id, e.embedding_id, m.key, m.string_value, m.int_value, m.float_value, m.bool_value
           FROM embeddings e LEFT JOIN embedding_metadata m ON m.id=e.id
           WHERE e.segment_id=? ORDER BY e.id""",
        (segment,),
    )
    for key, group in groupby(rows, key=lambda row: row[1]):
        fields = {}
        for _, _, name, text, integer, real, boolean in group:
            if name is not None:
                fields[name] = next((x for x in (text, integer, real) if x is not None), bool(boolean))
        yield key, fields


def _valid(vector: bytes | None, dimension: int) -> bool:
    if not vector or len(vector) != dimension * 4:
        return False
    values = np.frombuffer(vector, dtype="<f4")
    return bool(np.isfinite(values).all() and abs(float(np.linalg.norm(values)) - 1.0) < 0.01)


def _recover(db, root: Path, reembed_all: bool, stack: ExitStack):
    collections = db.execute("SELECT id,dimension FROM collections WHERE name='chat_memories'").fetchall()
    if len(collections) != 1:
        raise ValueError("Expected exactly one chat_memories collection")
    collection, dim = collections[0]
    if not isinstance(dim, int) or not 0 < dim <= 65536:
        raise ValueError("Invalid collection dimension")
    segments = dict(db.execute("SELECT scope,id FROM segments WHERE collection=?", (collection,)))
    metadata_id = segments["METADATA"]
    checkpoints = dict(db.execute("SELECT segment_id,seq_id FROM max_seq_id"))
    metadata_seq = _sequence(checkpoints.get(metadata_id))
    level = None
    vector_seq = -1
    if not reembed_all:
        vector_id = segments["VECTOR"]
        vector_seq = _sequence(checkpoints.get(vector_id))
        if vector_seq >= 0:
            level = _LevelZero(root / str(uuid.UUID(vector_id)), dim, stack)

    # These checkpoints can differ. A retained boundary entry must not be
    # applied a second time. Keep only sequence numbers in RAM for long logs.
    queue = defaultdict(list)
    for key, seq in db.execute(
        "SELECT id,seq_id FROM embeddings_queue WHERE topic LIKE ? AND seq_id>? ORDER BY seq_id",
        ("%/" + collection, metadata_seq if reembed_all else min(metadata_seq, vector_seq)),
    ):
        queue[key].append(seq)

    def replay(key, fields, sequences):
        vector = level.get(key) if level else None
        for seq in sequences:
            op, blob, encoding, raw = db.execute(
                "SELECT operation,vector,encoding,metadata FROM embeddings_queue WHERE seq_id=?", (seq,)
            ).fetchone()
            if op not in (_ADD, _UPDATE, _UPSERT, _DELETE):
                raise ValueError("Unknown Chroma log operation")
            if seq > metadata_seq:
                if op == _DELETE:
                    fields = None
                else:
                    if (op == _ADD and fields is not None) or (op == _UPDATE and fields is None):
                        continue
                    if fields is None:
                        fields = {}
                    for name, value in json.loads(raw or "{}").items():
                        if value is None:
                            fields.pop(name, None)
                        else:
                            fields[name] = value
            if not reembed_all and seq > vector_seq:
                if op == _DELETE:
                    vector = None
                elif blob is not None and (op != _ADD or vector is None):
                    vector = blob if encoding == "FLOAT32" else None
        if fields is None:
            return None
        document = fields.pop(_DOCUMENT, None)
        if not isinstance(document, str) or not document.strip():
            raise ValueError(f"Missing document for memory {key!r}. Source left unchanged.")
        if not _valid(vector, dim):
            vector = None
        body = document.partition("\n")[2] if document.startswith("[") and "\n" in document else document
        passage = "passage: " + body.partition("\nContext: ")[0]
        return Memory(key, document, fields, passage, vector)

    for key, fields in _documents(db, metadata_id):
        if record := replay(key, fields, queue.pop(key, ())):
            yield record
    for key, sequences in queue.items():
        if record := replay(key, None, sequences):
            yield record


def import_chroma(root: Path, archive: MemoryArchive, *, dry_run=False, reembed_all=False) -> dict:
    root = root.resolve()
    if archive.path.resolve().is_relative_to(root):
        raise ValueError("Keep the memory archive outside the Chroma source directory")
    stats = {"documents": 0, "recovered_vectors": 0, "needs_embedding": 0, "inserted": 0}
    with ExitStack() as stack:
        uri = (root / "chroma.sqlite3").as_uri() + "?mode=ro"
        db = stack.enter_context(closing(sqlite3.connect(uri, uri=True)))
        db.execute("BEGIN")
        if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("Source SQLite quick_check failed")
        for records in batched(_recover(db, root, reembed_all, stack), 512):
            stats["documents"] += len(records)
            recovered = sum(row.vector is not None for row in records)
            stats["recovered_vectors"] += recovered
            stats["needs_embedding"] += len(records) - recovered
            if not dry_run:
                stats["inserted"] += archive.insert(records)
    return stats
