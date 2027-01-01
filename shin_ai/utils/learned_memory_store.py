"""SQLite persistence operations for scoped learned memory notes."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import zip_longest
from typing import Any, NamedTuple

from shin_ai.utils.db import get_archive

IMPORTANCES = {"core": 3, "fact": 2, "impression": 1}
IMPORTANCE_NAMES = {rank: name for name, rank in IMPORTANCES.items()}

# A forget writes an empty value at rank zero, even if the first save is still
# in flight in another chat. Its timestamp prevents an older reply restoring it.
_UPSERT_SQL = """
    INSERT INTO learned_memories AS old (
        platform, scope_type, scope_id, chat_scope, note_key, importance, value,
        source_chat_id, source_chat_type, source_message_id, source_user_id, created_at, updated_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(platform, scope_type, scope_id, chat_scope, note_key) DO UPDATE SET
        importance = excluded.importance,
        value = excluded.value,
        source_chat_id = excluded.source_chat_id,
        source_chat_type = excluded.source_chat_type,
        source_message_id = excluded.source_message_id,
        source_user_id = excluded.source_user_id,
        created_at = CASE WHEN old.importance = 0 THEN excluded.created_at ELSE old.created_at END,
        updated_at = excluded.updated_at
    WHERE excluded.updated_at >= old.updated_at
      AND (old.importance = 0 OR old.source_user_id = excluded.source_user_id)
      AND (excluded.importance = 0 OR excluded.importance >= old.importance)
"""

# Chat forgets only tombstone an active note owned by the caller, so an absent-key
# forget cannot block another user's in-flight create or claim an existing tombstone.
_FORGET_CHAT_SQL = """
    UPDATE learned_memories
    SET importance = 0,
        value = '',
        source_chat_id = ?,
        source_message_id = ?,
        updated_at = ?
    WHERE platform = ?
      AND scope_type = ?
      AND scope_id = ?
      AND chat_scope = ?
      AND note_key = ?
      AND importance > 0
      AND source_user_id = ?
      AND ? >= updated_at
"""


class MemoryBucket(NamedTuple):
    platform: str
    scope_type: str
    scope_id: str
    chat_scope: str


class NoteMeta(NamedTuple):
    rank: int
    owner: str


@dataclass(frozen=True, slots=True)
class StoredNote:
    key: str
    importance: str
    value: str
    source_chat_id: str
    source_chat_type: str | None
    updated_at: int


@dataclass(frozen=True, slots=True)
class NoteWrite:
    bucket: MemoryBucket
    action: str
    key: str
    value: str
    importance: int
    timestamp_ns: int


def query_bucket(
    db: sqlite3.Connection,
    bucket: MemoryBucket | None,
    limit: int,
    query: str | None = None,
) -> tuple[list[StoredNote], bool]:
    """Read up to ``limit`` active notes in one bucket via the ranked index."""
    if bucket is None or not limit:
        return [], False
    filter_sql = ""
    params: list[Any] = list(bucket)
    if query:
        db.create_function("casefold", 1, str.casefold, deterministic=True)
        filter_sql = " AND (instr(note_key, ?) > 0 OR instr(casefold(value), ?) > 0)"
        params.extend([query.casefold()] * 2)
    params.append(limit + 1)
    rows = db.execute(
        "SELECT note_key, importance, value, source_chat_id, source_chat_type, updated_at FROM learned_memories "
        f"WHERE platform=? AND scope_type=? AND scope_id=? AND chat_scope=? AND importance>0{filter_sql} "
        f"ORDER BY importance DESC, updated_at DESC, note_key ASC LIMIT ?",
        params,
    ).fetchall()
    notes = [
        StoredNote(
            key=str(key),
            importance=IMPORTANCE_NAMES.get(int(importance), "fact"),
            value=str(value),
            source_chat_id=chat_id,
            source_chat_type=chat_type,
            updated_at=updated_at,
        )
        for key, importance, value, chat_id, chat_type, updated_at in rows[:limit]
    ]
    return notes, len(rows) > limit


def fetch_ranked_notes(
    user_bucket: MemoryBucket | None,
    chat_bucket: MemoryBucket | None,
    *,
    user_limit: int,
    chat_limit: int,
    query: str | None = None,
) -> tuple[list[tuple[str, StoredNote]], bool]:
    """Load and rank user and chat notes in one bounded SQLite read."""
    with get_archive().connect() as db:
        users, more_users = query_bucket(db, user_bucket, user_limit, query)
        chats, more_chats = query_bucket(db, chat_bucket, chat_limit, query)
    # Interleave before the stable sort so equal-priority notes share the budget.
    ranked: list[tuple[str, StoredNote]] = []
    for user, chat in zip_longest(users, chats):
        if user is not None:
            ranked.append(("user", user))
        if chat is not None:
            ranked.append(("chat", chat))
    ranked.sort(key=lambda pair: IMPORTANCES[pair[1].importance], reverse=True)
    return ranked, more_users or more_chats


def lookup_note_meta(bucket: MemoryBucket, key: str) -> NoteMeta | None:
    """Return active importance rank and author ID for one note key, if present."""
    with get_archive().connect() as db:
        row = db.execute(
            "SELECT importance, source_user_id FROM learned_memories "
            "WHERE platform=? AND scope_type=? AND scope_id=? AND chat_scope=? "
            "AND note_key=? AND importance>0",
            (*bucket, key),
        ).fetchone()
    return NoteMeta(int(row[0]), str(row[1])) if row is not None else None


def commit_note_writes(
    writes: Sequence[NoteWrite],
    *,
    source_chat_id: str,
    source_message_id: str,
    source_user_id: str,
    source_chat_type: str | None = None,
) -> int:
    """Commit validated learned note writes sequentially inside one transaction."""
    if not writes:
        return 0
    applied = 0
    with get_archive().connect() as db:
        db.execute("BEGIN IMMEDIATE")
        for write in writes:
            if write.action == "forget" and write.bucket.scope_type == "chat":
                applied += db.execute(
                    _FORGET_CHAT_SQL,
                    (
                        source_chat_id,
                        source_message_id,
                        write.timestamp_ns,
                        *write.bucket,
                        write.key,
                        source_user_id,
                        write.timestamp_ns,
                    ),
                ).rowcount
                continue
            row = (
                *write.bucket,
                write.key,
                write.importance,
                write.value,
                source_chat_id,
                source_chat_type,
                source_message_id,
                source_user_id,
                write.timestamp_ns,
                write.timestamp_ns,
            )
            applied += db.execute(_UPSERT_SQL, row).rowcount
    return applied
