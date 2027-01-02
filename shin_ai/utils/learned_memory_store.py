"""SQLite persistence operations for scoped learned memory notes."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import zip_longest
from typing import Any, NamedTuple

from shin_ai.utils.db import get_archive
from shin_ai.utils.identity_links import identity_group, resolve_identity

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


def _placeholders(count: int) -> str:
    return ",".join("?" for _ in range(count))


def _latest_user_note_state(
    db: sqlite3.Connection,
    platform: str,
    scope_ids: Sequence[str],
    key: str,
) -> tuple[int, int] | None:
    """Return ``(importance, updated_at)`` of the newest row across linked user IDs (including tombstones)."""
    canonical = scope_ids[0]
    rows = db.execute(
        f"SELECT scope_id, importance, updated_at FROM learned_memories "
        f"WHERE platform=? AND scope_type='user' AND scope_id IN ({_placeholders(len(scope_ids))}) "
        f"AND chat_scope='' AND note_key=?",
        (platform, *scope_ids, key),
    ).fetchall()
    if not rows:
        return None
    winner = max(
        rows,
        key=lambda row: (int(row[2]), int(row[1]), str(row[0]) == canonical),
    )
    return int(winner[1]), int(winner[2])


def query_bucket(
    db: sqlite3.Connection,
    bucket: MemoryBucket | None,
    limit: int,
    query: str | None = None,
    *,
    scope_ids: Sequence[str] | None = None,
) -> tuple[list[StoredNote], bool]:
    """Read up to ``limit`` active notes in one bucket via the ranked index."""
    if bucket is None or not limit:
        return [], False
    effective_ids = tuple(dict.fromkeys(scope_ids)) if scope_ids else (bucket.scope_id,)
    if len(effective_ids) > 1:
        canonical = effective_ids[0]
        rows = db.execute(
            "SELECT scope_id, note_key, importance, value, source_chat_id, source_chat_type, updated_at "
            "FROM learned_memories "
            f"WHERE platform=? AND scope_type=? AND scope_id IN ({_placeholders(len(effective_ids))}) "
            "AND chat_scope=?",
            (bucket.platform, bucket.scope_type, *effective_ids, bucket.chat_scope),
        ).fetchall()
        latest_by_key: dict[str, tuple[tuple[int, int, bool], tuple[Any, ...]]] = {}
        for row in rows:
            scope_id, key, importance, value, chat_id, chat_type, updated_at = row
            note_key = str(key)
            rank_key = (int(updated_at), int(importance), str(scope_id) == canonical)
            existing = latest_by_key.get(note_key)
            if existing is None or rank_key > existing[0]:
                latest_by_key[note_key] = (
                    rank_key,
                    (note_key, int(importance), str(value), chat_id, chat_type, int(updated_at)),
                )
        needle = query.casefold() if query else None
        active = [
            entry
            for _, entry in latest_by_key.values()
            if entry[1] > 0 and (needle is None or needle in entry[0] or needle in entry[2].casefold())
        ]
        active.sort(key=lambda entry: (-entry[1], -entry[5], entry[0]))
        notes = [
            StoredNote(
                key=key,
                importance=IMPORTANCE_NAMES.get(importance, "fact"),
                value=value,
                source_chat_id=chat_id,
                source_chat_type=chat_type,
                updated_at=updated_at,
            )
            for key, importance, value, chat_id, chat_type, updated_at in active[:limit]
        ]
        return notes, len(active) > limit

    filter_sql = ""
    params: list[Any] = [bucket.platform, bucket.scope_type, effective_ids[0], bucket.chat_scope]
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
        if user_bucket is not None:
            canonical_user, user_ids = identity_group(user_bucket.platform, user_bucket.scope_id, db=db)
            effective_user = MemoryBucket(
                user_bucket.platform, user_bucket.scope_type, canonical_user, user_bucket.chat_scope
            )
            users, more_users = query_bucket(db, effective_user, user_limit, query, scope_ids=user_ids)
        else:
            users, more_users = [], False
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


def _lookup_note_meta_in_db(db: sqlite3.Connection, bucket: MemoryBucket, key: str) -> NoteMeta | None:
    if bucket.scope_type == "user":
        canonical, scope_ids = identity_group(bucket.platform, bucket.scope_id, db=db)
        if len(scope_ids) > 1:
            latest = _latest_user_note_state(db, bucket.platform, scope_ids, key)
            if latest is None or latest[0] <= 0:
                return None
            return NoteMeta(latest[0], canonical)
        row = db.execute(
            "SELECT importance, source_user_id FROM learned_memories "
            "WHERE platform=? AND scope_type=? AND scope_id=? AND chat_scope=? "
            "AND note_key=? AND importance>0",
            (bucket.platform, bucket.scope_type, canonical, bucket.chat_scope, key),
        ).fetchone()
        return NoteMeta(int(row[0]), canonical) if row is not None else None

    row = db.execute(
        "SELECT importance, source_user_id FROM learned_memories "
        "WHERE platform=? AND scope_type=? AND scope_id=? AND chat_scope=? "
        "AND note_key=? AND importance>0",
        (*bucket, key),
    ).fetchone()
    if row is None:
        return None
    owner = resolve_identity(bucket.platform, str(row[1]), db=db)
    return NoteMeta(int(row[0]), owner)


def lookup_note_meta(bucket: MemoryBucket, key: str) -> NoteMeta | None:
    """Return active importance rank and canonical author ID for one note key, if present."""
    with get_archive().connect() as db:
        return _lookup_note_meta_in_db(db, bucket, key)


def lookup_note_meta_for_caller(
    bucket: MemoryBucket, key: str, caller_user_id: str
) -> tuple[NoteMeta | None, str]:
    """Resolve both existing note metadata and the caller's canonical ID in one SQLite read."""
    with get_archive().connect() as db:
        meta = _lookup_note_meta_in_db(db, bucket, key)
        canonical_caller = resolve_identity(bucket.platform, caller_user_id, db=db)
    return meta, canonical_caller


def _upsert_sql_for_owners(owner_count: int) -> str:
    if owner_count <= 1:
        return _UPSERT_SQL
    return _UPSERT_SQL.replace(
        "old.source_user_id = excluded.source_user_id",
        f"old.source_user_id IN ({_placeholders(owner_count)})",
    )


def _forget_chat_sql_for_owners(owner_count: int) -> str:
    if owner_count <= 1:
        return _FORGET_CHAT_SQL
    return _FORGET_CHAT_SQL.replace(
        "AND source_user_id = ?",
        f"AND source_user_id IN ({_placeholders(owner_count)})",
    )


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
    caller_groups: dict[str, tuple[str, tuple[str, ...]]] = {}
    with get_archive().connect() as db:
        db.execute("BEGIN IMMEDIATE")
        for write in writes:
            platform = write.bucket.platform
            group = caller_groups.get(platform)
            if group is None:
                group = identity_group(platform, source_user_id, db=db)
                caller_groups[platform] = group
            canonical_caller, caller_ids = group
            effective_caller = canonical_caller or source_user_id
            effective_owner_ids = caller_ids or (effective_caller,)

            if write.action == "forget" and write.bucket.scope_type == "chat":
                sql = _forget_chat_sql_for_owners(len(effective_owner_ids))
                params: tuple[Any, ...] = (
                    source_chat_id,
                    source_message_id,
                    write.timestamp_ns,
                    *write.bucket,
                    write.key,
                    *effective_owner_ids,
                    write.timestamp_ns,
                )
                applied += db.execute(sql, params).rowcount
                continue

            target_bucket = write.bucket
            if write.bucket.scope_type == "user":
                canonical_scope, scope_ids = identity_group(platform, write.bucket.scope_id, db=db)
                if canonical_scope:
                    target_bucket = MemoryBucket(
                        platform, write.bucket.scope_type, canonical_scope, write.bucket.chat_scope
                    )
                if len(scope_ids) > 1:
                    latest = _latest_user_note_state(db, platform, scope_ids, write.key)
                    if latest is not None:
                        latest_rank, latest_updated = latest
                        if write.timestamp_ns < latest_updated:
                            continue
                        if write.importance > 0 and latest_rank > write.importance:
                            continue

            row: tuple[Any, ...] = (
                *target_bucket,
                write.key,
                write.importance,
                write.value,
                source_chat_id,
                source_chat_type,
                source_message_id,
                effective_caller,
                write.timestamp_ns,
                write.timestamp_ns,
            )
            if len(effective_owner_ids) > 1:
                row = (*row, *effective_owner_ids)
            applied += db.execute(_upsert_sql_for_owners(len(effective_owner_ids)), row).rowcount
    return applied
