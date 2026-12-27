"""Bounded, credential-scoped SQLite WAL store and scoped queries for recent chat history."""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any, Literal

from shin_ai.core.request_context import get_interaction_history
from shin_ai.core.transcript import (
    compact_user_id,
    entry_timestamp,
    numeric_msg_id,
    sanitize_display_name,
    sanitize_single_line,
    user_id_local_part,
)
from shin_ai.platforms.models import UnifiedMessage, UnifiedUser
from shin_ai.settings import get_settings
from shin_ai.utils.chat_identity import (
    chat_scope_key,
    normalize_chat_id,
    normalize_thread_id,
)
from shin_ai.utils.logger_config import logger

_SQLITE_TIMEOUT_SECONDS = 5.0
_SQLITE_BUSY_TIMEOUT_MS = 5_000
_GLOBAL_PRUNE_INTERVAL_SECONDS = 60.0
_SQLITE_IN_CHUNK_SIZE = 500

_IMAGE_DOCUMENT_MIME_TYPES = frozenset({"image/jpeg", "image/png", "image/webp"})
_KNOWN_PLATFORMS = frozenset({"telegram", "discord", "whatsapp"})
_LEGACY_TRAILING_USERNAME = re.compile(r"^(?P<name>.+?)\s+\(@(?P<username>[^)\s]+)\)$")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chat_history_chats (
    chat_key TEXT PRIMARY KEY,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chat_history_chats_updated
    ON chat_history_chats(updated_at DESC);

CREATE TABLE IF NOT EXISTS chat_history_messages (
    chat_key TEXT NOT NULL,
    msg_id TEXT NOT NULL,
    numeric_id INTEGER,
    timestamp REAL NOT NULL,
    recorded_at REAL NOT NULL,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (chat_key, msg_id)
);
CREATE INDEX IF NOT EXISTS idx_chat_history_messages_order
    ON chat_history_messages(chat_key, numeric_id DESC, timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_chat_history_messages_recorded
    ON chat_history_messages(recorded_at);
"""


def is_expired_relative(
    msg_timestamp: float,
    reference_timestamp: float | None,
    max_age_seconds: float | None,
) -> bool:
    if (
        reference_timestamp is None
        or reference_timestamp <= 0
        or max_age_seconds is None
        or max_age_seconds <= 0
        or msg_timestamp <= 0
    ):
        return False
    return (reference_timestamp - msg_timestamp) > max_age_seconds


def preserve_reply_hints(
    item: dict[str, Any],
    prev: dict[str, Any] | None,
    *,
    deleted_ids: set[str] | frozenset[str] = frozenset(),
) -> None:
    """Keep saved reply author hints when a fresh ID-only fetch lacks them for the same parent."""
    if (
        prev is None
        or item.get("reply_to_id") is None
        or str(item["reply_to_id"]) in deleted_ids
        or str(prev.get("reply_to_id")) != str(item["reply_to_id"])
    ):
        return
    if item.get("reply_to_user_id") is None and prev.get("reply_to_user_id") is not None:
        item["reply_to_user_id"] = prev["reply_to_user_id"]
    if not item.get("reply_to_is_bot") and prev.get("reply_to_is_bot"):
        item["reply_to_is_bot"] = True
        item.pop("reply_to_user_name", None)
    elif (
        not item.get("reply_to_is_bot")
        and not item.get("reply_to_user_name")
        and prev.get("reply_to_user_name")
    ):
        item["reply_to_user_name"] = sanitize_display_name(str(prev["reply_to_user_name"]), is_bot=False)


def _sanitize_entry(
    entry: dict[str, Any], *, max_text_chars: int | None, fallback_ts: float
) -> dict[str, Any] | None:
    """Keep only JSON-safe metadata fields, never raw platform objects or media bytes."""
    msg_id = entry.get("msg_id")
    if msg_id is None or isinstance(msg_id, bool):
        return None
    safe_msg_id: int | str = msg_id if isinstance(msg_id, (int, str)) else str(msg_id)

    text = entry.get("text")
    if not isinstance(text, str):
        text = ""
    elif max_text_chars is not None and len(text) > max_text_chars:
        text = text[:max_text_chars]

    platform = str(entry.get("platform") or "")
    user_id = entry.get("user_id")
    safe_user_id: int | str = (
        user_id if isinstance(user_id, (int, str)) and not isinstance(user_id, bool) else str(user_id or "")
    )
    reply_to_id = entry.get("reply_to_id")
    safe_reply_to_id: int | str | None = (
        reply_to_id
        if isinstance(reply_to_id, (int, str)) and not isinstance(reply_to_id, bool)
        else (str(reply_to_id) if reply_to_id is not None else None)
    )
    reply_to_user_id = entry.get("reply_to_user_id")
    safe_reply_to_user_id: int | str | None = (
        reply_to_user_id
        if isinstance(reply_to_user_id, (int, str)) and not isinstance(reply_to_user_id, bool)
        else (str(reply_to_user_id) if reply_to_user_id is not None else None)
    )
    reply_to_is_bot = bool(entry.get("reply_to_is_bot"))
    raw_reply_name = entry.get("reply_to_user_name")
    safe_reply_to_user_name = (
        sanitize_display_name(str(raw_reply_name), is_bot=False)
        if raw_reply_name and not reply_to_is_bot
        else None
    )

    display_name = str(entry.get("user_name") or "").strip()
    username = str(entry.get("username") or "").strip().lstrip("@")
    safe_username = sanitize_single_line(username, max_chars=64).lstrip("@") if username else ""

    media_types = [
        str(label) for label in (entry.get("media_types") or ()) if isinstance(label, str) and label
    ]
    mentioned = [
        str(item)
        for item in (entry.get("mentioned_users") or ())
        if isinstance(item, (str, int)) and not isinstance(item, bool) and str(item)
    ]

    ts = entry_timestamp(entry)
    if ts <= 0:
        ts = fallback_ts

    payload: dict[str, Any] = {
        "platform": platform,
        "msg_id": safe_msg_id,
        "user_id": safe_user_id,
        "user_name": sanitize_single_line(display_name, max_chars=80) if display_name else "",
        "text": text,
        "media_types": media_types,
        "reply_to_id": safe_reply_to_id,
        "reply_to_user_id": safe_reply_to_user_id,
        "mentioned_users": mentioned,
        "timestamp": ts,
    }
    if safe_username:
        payload["username"] = safe_username
    if reply_to_is_bot:
        payload["reply_to_is_bot"] = True
    elif safe_reply_to_user_name:
        payload["reply_to_user_name"] = safe_reply_to_user_name
    if entry.get("is_bot"):
        payload["is_bot"] = True
    return payload


def _deserialize_entry(payload_json: str) -> dict[str, Any] | None:
    try:
        data = json.loads(payload_json)
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("msg_id") is None:
        return None
    data["media_types"] = tuple(
        str(item) for item in (data.get("media_types") or ()) if isinstance(item, str)
    )
    data["mentioned_users"] = [
        str(item) for item in (data.get("mentioned_users") or ()) if isinstance(item, (str, int))
    ]
    return data


def _split_legacy_user_name(raw_name: str, explicit_username: str = "") -> tuple[str, str]:
    """Separate display name and username strictly for legacy 78f1c91 SQLite rows."""
    name = (raw_name or "").strip()
    username = (explicit_username or "").strip().lstrip("@")
    if not username and name:
        match = _LEGACY_TRAILING_USERNAME.match(name)
        if match:
            name = match.group("name").strip()
            username = match.group("username").strip()
    return name, username


def _migrate_legacy_storage_key(storage_key: str, payload_platform: str) -> tuple[str | None, str]:
    """Translate 78f1c91 'platform|chat_key' storage keys into canonical scoped chat_key."""
    raw = str(storage_key or "").strip()
    if not raw:
        return None, payload_platform
    if "|" in raw:
        prefix, rest = raw.split("|", 1)
        prefix_clean = prefix.strip().lower()
        rest_clean = rest.strip()
        if rest_clean and (
            prefix_clean in _KNOWN_PLATFORMS or (payload_platform and prefix_clean == payload_platform)
        ):
            if payload_platform and prefix_clean in _KNOWN_PLATFORMS and payload_platform != prefix_clean:
                return None, payload_platform
            return rest_clean, payload_platform or prefix_clean
    return raw, payload_platform


class ChatHistoryStore:
    """Single SQLite WAL (or :memory:) store for bounded recent chat messages."""

    def __init__(
        self,
        database_path: Path | str | None,
        *,
        max_chats: int,
        messages_per_chat: int,
        max_text_chars: int = 4_096,
        retention_seconds: float = 604_800.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.database_path = Path(database_path) if database_path is not None else None
        self.max_chats = max_chats
        self.messages_per_chat = messages_per_chat
        self.max_text_chars = max_text_chars
        self.retention_seconds = retention_seconds
        self._clock = clock
        self._lock = threading.RLock()
        self._executor: ThreadPoolExecutor | None = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="shinai-history-db",
        )
        self._connection: sqlite3.Connection | None = None
        self._closed = False
        self._last_global_prune = 0.0
        self._writes_since_prune = 0

    async def run_async(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Execute a store method on the dedicated single-worker thread off the event loop."""
        executor = self._executor
        if self._closed or executor is None:
            return None
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(executor, partial(fn, *args, **kwargs))

    def _connect_locked(self) -> sqlite3.Connection:
        if self._connection is not None:
            return self._connection
        if self.database_path is not None:
            self.database_path.parent.mkdir(parents=True, exist_ok=True)
            target = str(self.database_path)
        else:
            target = ":memory:"
        conn = sqlite3.connect(
            target,
            timeout=_SQLITE_TIMEOUT_SECONDS,
            isolation_level=None,
            check_same_thread=False,
        )
        try:
            conn.execute(f"PRAGMA busy_timeout={_SQLITE_BUSY_TIMEOUT_MS}")
            if self.database_path is not None:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
            conn.executescript(_SCHEMA)
            legacy_tables = {
                row[0]
                for row in conn.execute(
                    """
                    SELECT name FROM sqlite_master
                    WHERE type='table' AND name IN ('chat_context_chats', 'chat_context_messages')
                    """
                )
            }
            if legacy_tables:
                self._migrate_legacy_tables_locked(conn, legacy_tables)
        except BaseException:
            conn.close()
            raise
        self._connection = conn
        return conn

    def _migrate_legacy_tables_locked(self, conn: sqlite3.Connection, legacy_tables: set[str]) -> None:
        """Atomically migrate 78f1c91 chat_context_* rows into chat_history_* and scrub legacy data."""
        now = self._clock()
        cutoff = now - self.retention_seconds if self.retention_seconds > 0 else 0.0
        migrated_rows = 0
        skipped_expired = 0
        skipped_invalid = 0
        migrated_chats: dict[str, float] = {}

        conn.execute("BEGIN IMMEDIATE")
        try:
            if "chat_context_messages" in legacy_tables:
                rows = conn.execute(
                    """
                    SELECT storage_key, msg_id, numeric_id, timestamp, recorded_at, payload_json
                    FROM chat_context_messages
                    """
                ).fetchall()
                to_insert: list[tuple[Any, ...]] = []
                for storage_key, _msg_id, _numeric_id, _ts, raw_recorded_at, payload_json in rows:
                    try:
                        recorded_at = float(raw_recorded_at)
                    except (TypeError, ValueError):
                        skipped_invalid += 1
                        continue
                    if cutoff > 0 and recorded_at < cutoff:
                        skipped_expired += 1
                        continue
                    entry = _deserialize_entry(payload_json)
                    if entry is None:
                        skipped_invalid += 1
                        continue
                    payload_platform = str(entry.get("platform") or "").strip().lower()
                    chat_key, resolved_platform = _migrate_legacy_storage_key(storage_key, payload_platform)
                    if not chat_key:
                        skipped_invalid += 1
                        continue
                    if resolved_platform and not entry.get("platform"):
                        entry["platform"] = resolved_platform
                    legacy_name, legacy_username = _split_legacy_user_name(
                        str(entry.get("user_name") or ""),
                        str(entry.get("username") or ""),
                    )
                    entry["user_name"] = legacy_name
                    if legacy_username:
                        entry["username"] = legacy_username
                    clean = _sanitize_entry(
                        entry,
                        max_text_chars=self.max_text_chars,
                        fallback_ts=recorded_at,
                    )
                    if clean is None:
                        skipped_invalid += 1
                        continue
                    to_insert.append(
                        (
                            chat_key,
                            str(clean["msg_id"]),
                            numeric_msg_id(clean["platform"], clean["msg_id"]),
                            float(clean["timestamp"]),
                            recorded_at,
                            json.dumps(clean, ensure_ascii=False, separators=(",", ":")),
                        )
                    )
                    prev = migrated_chats.get(chat_key)
                    if prev is None or recorded_at > prev:
                        migrated_chats[chat_key] = recorded_at

                if to_insert:
                    before = conn.total_changes
                    conn.executemany(
                        """
                        INSERT OR IGNORE INTO chat_history_messages (
                            chat_key, msg_id, numeric_id, timestamp, recorded_at, payload_json
                        )
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        to_insert,
                    )
                    migrated_rows = conn.total_changes - before

                if migrated_chats:
                    conn.executemany(
                        """
                        INSERT INTO chat_history_chats (chat_key, updated_at)
                        VALUES (?, ?)
                        ON CONFLICT(chat_key) DO UPDATE SET
                            updated_at = MAX(chat_history_chats.updated_at, excluded.updated_at)
                        """,
                        list(migrated_chats.items()),
                    )
                    for chat_key in migrated_chats:
                        self._prune_chat_locked(conn, chat_key, cutoff=cutoff)

                self._prune_global_locked(conn, cutoff=cutoff)

            conn.execute("DROP INDEX IF EXISTS idx_chat_context_chats_updated")
            conn.execute("DROP INDEX IF EXISTS idx_chat_context_messages_order")
            conn.execute("DROP TABLE IF EXISTS chat_context_messages")
            conn.execute("DROP TABLE IF EXISTS chat_context_chats")
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise

        # Scrub freed legacy pages and WAL frames so no orphan plaintext stays on disk.
        if self.database_path is not None:
            try:
                conn.execute("VACUUM")
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.Error:
                logger.warning(
                    "Post-migration SQLite vacuum/checkpoint skipped",
                    exc_info=True,
                    extra={"event_name": "context_store.vacuum_failed"},
                )

        logger.info(
            "Migrated legacy chat_context_* tables — migrated=%d chats=%d expired=%d invalid=%d",
            migrated_rows,
            len(migrated_chats),
            skipped_expired,
            skipped_invalid,
            extra={
                "event_name": "context_store.migrated",
                "event_fields": {
                    "migrated_rows": migrated_rows,
                    "migrated_chats": len(migrated_chats),
                    "skipped_expired": skipped_expired,
                    "skipped_invalid": skipped_invalid,
                },
            },
        )

    def _prune_chat_locked(self, conn: sqlite3.Connection, chat_key: str, *, cutoff: float) -> None:
        conn.execute(
            """
            DELETE FROM chat_history_messages
            WHERE chat_key = ?
              AND (
                  (? > 0 AND recorded_at < ?)
                  OR msg_id IN (
                      SELECT msg_id FROM chat_history_messages
                      WHERE chat_key = ?
                      ORDER BY
                          CASE WHEN numeric_id IS NOT NULL THEN 0 ELSE 1 END ASC,
                          numeric_id DESC,
                          timestamp DESC,
                          rowid DESC
                      LIMIT -1 OFFSET ?
                  )
              )
            """,
            (chat_key, cutoff, cutoff, chat_key, self.messages_per_chat),
        )

    def _prune_global_locked(self, conn: sqlite3.Connection, *, cutoff: float) -> None:
        if cutoff > 0:
            conn.execute("DELETE FROM chat_history_messages WHERE recorded_at < ?", (cutoff,))
            conn.execute("DELETE FROM chat_history_chats WHERE updated_at < ?", (cutoff,))
        conn.execute(
            """
            DELETE FROM chat_history_chats
            WHERE chat_key NOT IN (SELECT DISTINCT chat_key FROM chat_history_messages)
            """
        )
        conn.execute(
            """
            DELETE FROM chat_history_chats
            WHERE chat_key IN (
                SELECT chat_key FROM chat_history_chats
                ORDER BY updated_at DESC
                LIMIT -1 OFFSET ?
            )
            """,
            (self.max_chats,),
        )
        conn.execute(
            """
            DELETE FROM chat_history_messages
            WHERE chat_key NOT IN (SELECT chat_key FROM chat_history_chats)
            """
        )

    def _maybe_prune_global_locked(self, conn: sqlite3.Connection, *, now: float, cutoff: float) -> None:
        self._writes_since_prune += 1
        if (
            (now - self._last_global_prune) >= _GLOBAL_PRUNE_INTERVAL_SECONDS
            or self._writes_since_prune >= 32
            or conn.execute("SELECT COUNT(*) FROM chat_history_chats").fetchone()[0] > self.max_chats
        ):
            self._prune_global_locked(conn, cutoff=cutoff)
            self._last_global_prune = now
            self._writes_since_prune = 0

    def _fetch_existing_locked(
        self, conn: sqlite3.Connection, chat_key: str, msg_ids: Sequence[str]
    ) -> dict[str, tuple[int | None, float, float, str]]:
        existing: dict[str, tuple[int | None, float, float, str]] = {}
        for start in range(0, len(msg_ids), _SQLITE_IN_CHUNK_SIZE):
            chunk = msg_ids[start : start + _SQLITE_IN_CHUNK_SIZE]
            placeholders = ",".join("?" for _ in chunk)
            rows = conn.execute(
                f"""
                SELECT msg_id, numeric_id, timestamp, recorded_at, payload_json
                FROM chat_history_messages
                WHERE chat_key = ? AND msg_id IN ({placeholders})
                """,
                (chat_key, *chunk),
            ).fetchall()
            for mid, num_id, ts, recorded_at, pjson in rows:
                existing[str(mid)] = (num_id, float(ts), float(recorded_at), pjson)
        return existing

    def _write_locked(
        self,
        conn: sqlite3.Connection,
        chat_key: str,
        entries: Sequence[dict[str, Any]],
        *,
        mode: Literal["overwrite", "insert_missing", "reconcile"],
        delete_ids: Sequence[int | str] = (),
        reference_timestamp: float | None = None,
        now: float,
    ) -> int:
        deduped: dict[str, dict[str, Any]] = {}
        for raw in entries:
            clean = _sanitize_entry(raw, max_text_chars=self.max_text_chars, fallback_ts=now)
            if clean is not None:
                deduped[str(clean["msg_id"])] = clean
        del_id_strs = [str(mid) for mid in delete_ids if mid is not None and not isinstance(mid, bool)]
        del_id_set = frozenset(del_id_strs)
        if not deduped and not del_id_strs:
            return 0

        cutoff = now - self.retention_seconds if self.retention_seconds > 0 else 0.0
        conn.execute("BEGIN IMMEDIATE")
        try:
            before_changes = conn.total_changes
            if del_id_strs:
                conn.executemany(
                    "DELETE FROM chat_history_messages WHERE chat_key = ? AND msg_id = ?",
                    [(chat_key, mid) for mid in del_id_strs],
                )
            if deduped:
                existing_by_id = self._fetch_existing_locked(conn, chat_key, list(deduped))
                rows_to_insert: list[tuple[Any, ...]] = []
                rows_to_update: list[tuple[Any, ...]] = []
                for mid_str, item in deduped.items():
                    new_num_id = numeric_msg_id(item["platform"], item["msg_id"])
                    new_ts = float(item["timestamp"])
                    existing = existing_by_id.get(mid_str)
                    if existing is not None:
                        prev_num_id, prev_ts, prev_recorded_at, prev_payload_json = existing
                        if mode == "insert_missing":
                            continue
                        # Never revive an already-expired local row.
                        if cutoff > 0 and prev_recorded_at < cutoff:
                            continue
                        if mode == "reconcile":
                            preserve_reply_hints(
                                item, _deserialize_entry(prev_payload_json), deleted_ids=del_id_set
                            )
                        new_payload_json = json.dumps(item, ensure_ascii=False, separators=(",", ":"))
                        if (
                            new_num_id == prev_num_id
                            and new_ts == prev_ts
                            and new_payload_json == prev_payload_json
                        ):
                            continue
                        # Preserve original recorded_at so edits/refetches never extend 7-day retention.
                        rows_to_update.append((new_num_id, new_ts, new_payload_json, chat_key, mid_str))
                    else:
                        if mode in {"insert_missing", "reconcile"} and is_expired_relative(
                            new_ts, reference_timestamp, self.retention_seconds
                        ):
                            continue
                        new_payload_json = json.dumps(item, ensure_ascii=False, separators=(",", ":"))
                        rows_to_insert.append((chat_key, mid_str, new_num_id, new_ts, now, new_payload_json))

                if rows_to_insert:
                    conn.executemany(
                        """
                        INSERT OR IGNORE INTO chat_history_messages (
                            chat_key, msg_id, numeric_id, timestamp, recorded_at, payload_json
                        )
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        rows_to_insert,
                    )
                if rows_to_update:
                    conn.executemany(
                        """
                        UPDATE chat_history_messages
                        SET numeric_id = ?, timestamp = ?, payload_json = ?
                        WHERE chat_key = ? AND msg_id = ?
                        """,
                        rows_to_update,
                    )
            changed = conn.total_changes - before_changes

            self._prune_chat_locked(conn, chat_key, cutoff=cutoff)
            max_recorded = conn.execute(
                "SELECT MAX(recorded_at) FROM chat_history_messages WHERE chat_key = ?",
                (chat_key,),
            ).fetchone()[0]
            if max_recorded is None:
                conn.execute("DELETE FROM chat_history_chats WHERE chat_key = ?", (chat_key,))
            else:
                conn.execute(
                    """
                    INSERT INTO chat_history_chats (chat_key, updated_at)
                    VALUES (?, ?)
                    ON CONFLICT(chat_key) DO UPDATE SET updated_at = excluded.updated_at
                    """,
                    (chat_key, float(max_recorded)),
                )
            self._maybe_prune_global_locked(conn, now=now, cutoff=cutoff)
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        return changed

    def _load_locked(
        self,
        conn: sqlite3.Connection,
        chat_key: str,
        *,
        limit: int | None = None,
        reference_timestamp: float | None = None,
        max_age_seconds: float | None = None,
        now: float,
    ) -> list[dict[str, Any]]:
        row_limit = self.messages_per_chat if limit is None else max(0, limit)
        if row_limit == 0:
            return []
        effective_age = self.retention_seconds if max_age_seconds is None else max_age_seconds
        cutoff = now - effective_age if effective_age and effective_age > 0 else 0.0
        rows = conn.execute(
            """
            SELECT payload_json
            FROM chat_history_messages
            WHERE chat_key = ?
              AND (? <= 0 OR recorded_at >= ?)
            ORDER BY
                CASE WHEN numeric_id IS NOT NULL THEN 0 ELSE 1 END ASC,
                numeric_id DESC,
                timestamp DESC,
                rowid DESC
            LIMIT ?
            """,
            (chat_key, cutoff, cutoff, row_limit),
        ).fetchall()
        entries: list[dict[str, Any]] = []
        for (payload_json,) in reversed(rows):
            entry = _deserialize_entry(payload_json)
            if entry is None:
                continue
            if is_expired_relative(entry_timestamp(entry), reference_timestamp, effective_age):
                continue
            entries.append(entry)
        return entries

    def upsert(
        self,
        chat_key: str,
        entries: Sequence[dict[str, Any]],
        *,
        overwrite: bool = True,
        reference_timestamp: float | None = None,
    ) -> int:
        """Insert or update sanitized entries for one scoped chat, enforcing bounds and retention."""
        if not entries:
            return 0
        now = self._clock()
        with self._lock:
            if self._closed:
                return 0
            conn = self._connect_locked()
            return self._write_locked(
                conn,
                chat_key,
                entries,
                mode="overwrite" if overwrite else "insert_missing",
                reference_timestamp=reference_timestamp,
                now=now,
            )

    def reconcile_and_load(
        self,
        chat_key: str,
        entries: Sequence[dict[str, Any]],
        *,
        delete_ids: Sequence[int | str] = (),
        limit: int | None = None,
        reference_timestamp: float | None = None,
    ) -> list[dict[str, Any]]:
        """Reconcile fresh entries + confirmed deletions and return the scoped snapshot in one step."""
        now = self._clock()
        with self._lock:
            if self._closed:
                return []
            conn = self._connect_locked()
            if entries or delete_ids:
                self._write_locked(
                    conn,
                    chat_key,
                    entries,
                    mode="reconcile",
                    delete_ids=delete_ids,
                    reference_timestamp=reference_timestamp,
                    now=now,
                )
            return self._load_locked(conn, chat_key, limit=limit, now=now)

    def load_messages(
        self,
        chat_key: str,
        *,
        limit: int | None = None,
        reference_timestamp: float | None = None,
        max_age_seconds: float | None = None,
    ) -> list[dict[str, Any]]:
        """Return retained non-expired messages for one scoped chat in chronological order."""
        now = self._clock()
        with self._lock:
            if self._closed:
                return []
            conn = self._connect_locked()
            return self._load_locked(
                conn,
                chat_key,
                limit=limit,
                reference_timestamp=reference_timestamp,
                max_age_seconds=max_age_seconds,
                now=now,
            )

    def chat_count(self) -> int:
        with self._lock:
            if self._closed:
                return 0
            conn = self._connect_locked()
            return int(conn.execute("SELECT COUNT(*) FROM chat_history_chats").fetchone()[0])

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            executor = self._executor
            self._executor = None
        if executor is not None:
            executor.shutdown(wait=True)
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None


_store: ChatHistoryStore | None = None
_store_path: Path | None = None
_store_lock = threading.Lock()


def _get_store() -> ChatHistoryStore:
    """Build or reopen the chat history store lazily so importing reads no config."""
    global _store, _store_path
    runtime = get_settings().runtime
    desired_path = runtime.context_database_path.resolve() if runtime.context_database_path else None
    stale: ChatHistoryStore | None = None
    with _store_lock:
        if (
            _store is not None
            and not _store._closed
            and _store_path == desired_path
            and _store.max_chats == runtime.context_max_chats
            and _store.messages_per_chat == runtime.context_messages_per_chat
            and _store.max_text_chars == runtime.context_message_chars
            and _store.retention_seconds == runtime.context_retention_seconds
        ):
            return _store
        stale = _store
        _store = ChatHistoryStore(
            desired_path,
            max_chats=runtime.context_max_chats,
            messages_per_chat=runtime.context_messages_per_chat,
            max_text_chars=runtime.context_message_chars,
            retention_seconds=runtime.context_retention_seconds,
        )
        _store_path = desired_path
        active = _store
    if stale is not None:
        stale.close()
    return active


def reset_context_buffer() -> None:
    """Close and reset the store; used by tests and shutdown."""
    global _store, _store_path
    with _store_lock:
        stale = _store
        _store = None
        _store_path = None
    if stale is not None:
        stale.close()


async def close_chat_context_store() -> None:
    """Close the active chat history store cleanly on shutdown."""
    await asyncio.to_thread(reset_context_buffer)


def _get_chat_key(
    platform: str,
    chat_id: int | str,
    coordination_scope: str | None,
    *,
    thread_id: int | str | None = None,
) -> str:
    return chat_scope_key(coordination_scope or platform, platform, chat_id, thread_id=thread_id)


def _slice_utf16(text: str, offset: int, length: int) -> str:
    if not text or offset < 0 or length <= 0:
        return ""
    encoded = text.encode("utf-16-le")
    chunk = encoded[offset * 2 : (offset + length) * 2]
    return chunk.decode("utf-16-le", errors="ignore")


def mentioned_users(msg: UnifiedMessage) -> list[str]:
    extracted: list[str] = []
    for entities, source in ((msg.entities, msg.text or ""), (msg.caption_entities, msg.caption or "")):
        for entity in entities:
            if entity.type not in {"MENTION", "TEXT_MENTION"}:
                continue
            if entity.user is not None:
                extracted.append(compact_user_id(entity.user.id))
            elif entity.type == "MENTION":
                handle = _slice_utf16(source, entity.offset, entity.length).strip()
                if handle.startswith("@") and len(handle) > 1:
                    extracted.append(handle)
    return list(dict.fromkeys(extracted))


def _matches_chat_scope(
    msg: UnifiedMessage,
    *,
    platform: str,
    chat_id: int | str,
    thread_id: int | str | None,
) -> bool:
    norm_platform = str(platform or "").strip().lower()
    if not norm_platform or str(msg.platform or "").strip().lower() != norm_platform or not msg.chat:
        return False
    if normalize_chat_id(norm_platform, msg.chat.id) != normalize_chat_id(norm_platform, chat_id):
        return False
    return normalize_thread_id(msg.chat.thread_id) == normalize_thread_id(thread_id)


def same_message_scope(candidate: UnifiedMessage, target: UnifiedMessage) -> bool:
    """Return True when `candidate` shares `target`'s normalized platform, chat, and topic/thread."""
    if not target.chat:
        return False
    return _matches_chat_scope(
        candidate,
        platform=target.platform,
        chat_id=target.chat.id,
        thread_id=target.chat.thread_id,
    )


def _declared_reply_id(msg: UnifiedMessage) -> int | str | None:
    raw = msg.reply_to_message_id
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, str) and not raw.strip():
        return None
    return raw


def valid_reply_parent(
    msg: UnifiedMessage,
    *,
    deleted_ids: set[str] | frozenset[str] = frozenset(),
) -> UnifiedMessage | None:
    """Return `msg.reply_to_message` only when scope, declared reply ID (if any), and deletion state match."""
    parent = msg.reply_to_message
    if parent is None or parent.id is None or isinstance(parent.id, bool):
        return None
    declared_id = _declared_reply_id(msg)
    if declared_id is not None and str(parent.id) != str(declared_id):
        return None
    if not same_message_scope(parent, msg):
        return None
    if str(parent.id) in deleted_ids:
        return None
    return parent


def reply_parent_id(msg: UnifiedMessage) -> int | str | None:
    if msg.reply_to_message is not None:
        parent = valid_reply_parent(msg)
        return parent.id if parent is not None else None
    return _declared_reply_id(msg)


def _is_redundant_handle(username: str, user_id: int | str) -> bool:
    if not username:
        return False
    return username in {compact_user_id(user_id), user_id_local_part(user_id)}


def build_message_entry(
    msg: UnifiedMessage,
    *,
    max_text_chars: int | None = None,
    deleted_ids: set[str] | frozenset[str] = frozenset(),
) -> dict[str, Any] | None:
    """Convert a UnifiedMessage into a JSON-safe history entry dict."""
    if not msg.chat or not msg.from_user:
        return None

    user_name = (msg.from_user.full_name or msg.from_user.first_name or "").strip()
    username = (msg.from_user.username or "").strip().lstrip("@")
    if _is_redundant_handle(username, msg.from_user.id):
        username = ""

    is_image_doc = bool(msg.document and (msg.document.mime_type or "").lower() in _IMAGE_DOCUMENT_MIME_TYPES)
    sticker = f"sticker {msg.sticker.emoji or ''}".strip() if msg.sticker else None
    media_types = tuple(
        label
        for label, present in (
            ("photo", msg.photo or is_image_doc),
            (sticker, msg.sticker),
            ("video", msg.video),
            ("animation", msg.animation),
            ("voice", msg.voice),
            ("audio", msg.audio),
            ("document", msg.document and not is_image_doc),
        )
        if present
    )
    parent = valid_reply_parent(msg, deleted_ids=deleted_ids)
    parent_id = reply_parent_id(msg)
    parent_author = parent.from_user if parent is not None else None

    text = msg.text or msg.caption or ""
    if max_text_chars is not None and len(text) > max_text_chars:
        text = text[:max_text_chars]

    entry: dict[str, Any] = {
        "platform": msg.platform,
        "msg_id": msg.id,
        "user_id": msg.from_user.id,
        "user_name": user_name,
        "text": text,
        "media_types": media_types,
        "reply_to_id": parent_id,
        "reply_to_user_id": parent_author.id if parent_author else None,
        "mentioned_users": mentioned_users(msg),
        "timestamp": msg.date if msg.date > 0 else 0.0,
    }
    if username:
        entry["username"] = username
    if parent_author is not None:
        if parent_author.is_self:
            entry["reply_to_is_bot"] = True
        else:
            raw_parent_name = (parent_author.full_name or parent_author.first_name or "").strip()
            if raw_parent_name:
                entry["reply_to_user_name"] = sanitize_display_name(raw_parent_name, is_bot=False)
    if msg.from_user.is_self:
        entry["is_bot"] = True
    return entry


def _build_timestamped_entry(
    msg: UnifiedMessage, *, deleted_ids: set[str] | frozenset[str] = frozenset()
) -> dict[str, Any] | None:
    entry = build_message_entry(msg, deleted_ids=deleted_ids)
    if entry is not None and entry["timestamp"] <= 0:
        entry["timestamp"] = time.time()
    return entry


def _write_entries_sync(
    chat_key: str,
    entries: Sequence[dict[str, Any]],
    *,
    overwrite: bool,
    label: str,
    reference_timestamp: float | None = None,
) -> int:
    try:
        return _get_store().upsert(
            chat_key,
            entries,
            overwrite=overwrite,
            reference_timestamp=reference_timestamp,
        )
    except (OSError, sqlite3.Error):
        logger.warning(
            "Could not persist %s",
            label,
            exc_info=True,
            extra={"event_name": "context_store.write_failed"},
        )
        return 0


async def _write_entries_async(
    chat_key: str,
    entries: Sequence[dict[str, Any]],
    *,
    overwrite: bool,
    label: str,
) -> None:
    store = _get_store()
    try:
        await store.run_async(store.upsert, chat_key, entries, overwrite=overwrite)
    except (OSError, sqlite3.Error):
        logger.warning(
            "Could not persist %s",
            label,
            exc_info=True,
            extra={"event_name": "context_store.write_failed"},
        )


def add_message_to_context(msg: UnifiedMessage, *, coordination_scope: str | None = None) -> None:
    entry = _build_timestamped_entry(msg)
    if entry is None:
        return
    chat_key = _get_chat_key(msg.platform, msg.chat.id, coordination_scope, thread_id=msg.chat.thread_id)
    _write_entries_sync(chat_key, (entry,), overwrite=True, label="incoming chat context")


async def add_message_to_context_async(msg: UnifiedMessage, *, coordination_scope: str | None = None) -> None:
    """Persist an incoming message off the asyncio event loop."""
    entry = _build_timestamped_entry(msg)
    if entry is None:
        return
    chat_key = _get_chat_key(msg.platform, msg.chat.id, coordination_scope, thread_id=msg.chat.thread_id)
    await _write_entries_async(chat_key, (entry,), overwrite=True, label="incoming chat context")


async def add_bot_message_to_context_async(
    *,
    platform: str,
    chat_id: int | str,
    msg_id: int | str,
    text: str | None,
    bot_user: UnifiedUser,
    reply_to_id: int | str | None = None,
    reply_to_user_id: int | str | None = None,
    media_type: str | None = None,
    timestamp: float | None = None,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
) -> None:
    """Persist an outgoing bot message off the asyncio event loop."""
    if not bot_user:
        return
    user_name = (bot_user.full_name or bot_user.first_name or "Bot").strip()
    username = (bot_user.username or "").strip().lstrip("@")
    if _is_redundant_handle(username, bot_user.id):
        username = ""
    entry: dict[str, Any] = {
        "platform": platform,
        "msg_id": msg_id,
        "user_id": bot_user.id,
        "user_name": user_name,
        "text": text or "",
        "media_types": (media_type,) if media_type else (),
        "is_bot": True,
        "reply_to_id": reply_to_id,
        "reply_to_user_id": reply_to_user_id,
        "timestamp": timestamp or time.time(),
    }
    if username:
        entry["username"] = username
    chat_key = _get_chat_key(platform, chat_id, coordination_scope, thread_id=thread_id)
    await _write_entries_async(chat_key, (entry,), overwrite=True, label="outgoing bot context")


def seed_chat_history(
    platform: str,
    chat_id: int | str,
    messages: list[UnifiedMessage],
    *,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
    reference_timestamp: float | None = None,
) -> int:
    """Insert missing backfilled or synced messages without overwriting live entries."""
    entries: list[dict[str, Any]] = []
    for item in messages:
        if not _matches_chat_scope(item, platform=platform, chat_id=chat_id, thread_id=thread_id):
            continue
        entry = _build_timestamped_entry(item)
        if entry is not None:
            entries.append(entry)
    if not entries:
        return 0
    chat_key = _get_chat_key(platform, chat_id, coordination_scope, thread_id=thread_id)
    return _write_entries_sync(
        chat_key,
        entries,
        overwrite=False,
        label="seeded chat history",
        reference_timestamp=reference_timestamp,
    )


async def reconcile_and_load_history_async(
    platform: str,
    chat_id: int | str,
    messages: Sequence[UnifiedMessage],
    *,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
    delete_ids: Sequence[int | str] = (),
    limit: int | None = None,
    reference_timestamp: float | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Reconcile fresh entries + confirmed deletions and load scoped snapshot in one worker call."""
    deleted_set = frozenset(str(mid) for mid in delete_ids if mid is not None and not isinstance(mid, bool))
    entries: list[dict[str, Any]] = []
    for item in messages:
        if not _matches_chat_scope(item, platform=platform, chat_id=chat_id, thread_id=thread_id):
            continue
        entry = _build_timestamped_entry(item, deleted_ids=deleted_set)
        if entry is not None:
            entries.append(entry)
    chat_key = _get_chat_key(platform, chat_id, coordination_scope, thread_id=thread_id)
    store = _get_store()
    try:
        loaded = await store.run_async(
            store.reconcile_and_load,
            chat_key,
            entries,
            delete_ids=delete_ids,
            limit=limit,
            reference_timestamp=reference_timestamp,
        )
        return (list(loaded) if loaded is not None else []), True
    except (OSError, sqlite3.Error):
        logger.warning(
            "Could not reconcile chat history",
            exc_info=True,
            extra={"event_name": "context_store.write_failed"},
        )
        fallback = await load_chat_history_async(
            platform,
            chat_id,
            coordination_scope=coordination_scope,
            thread_id=thread_id,
            limit=limit,
        )
        return fallback, False


async def load_chat_history_async(
    platform: str,
    chat_id: int | str,
    *,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load non-expired scoped messages from SQLite off the asyncio event loop."""
    chat_key = _get_chat_key(platform, chat_id, coordination_scope, thread_id=thread_id)
    store = _get_store()
    try:
        result = await store.run_async(store.load_messages, chat_key, limit=limit)
        return list(result) if result is not None else []
    except (OSError, sqlite3.Error):
        logger.warning(
            "Could not load persisted chat history",
            exc_info=True,
            extra={"event_name": "context_store.read_failed"},
        )
        return []


def buffered_chat_messages(
    platform: str,
    chat_id: int | str,
    *,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
) -> list[dict[str, Any]]:
    chat_key = _get_chat_key(platform, chat_id, coordination_scope, thread_id=thread_id)
    return _get_store().load_messages(chat_key)


def scoped_chat_messages(
    platform: str,
    chat_id: int | str,
    *,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
) -> list[dict[str, Any]]:
    """Return the active interaction's scoped messages if present, else read SQLite."""
    active = get_interaction_history()
    if active is not None and active.matches(
        platform=platform,
        chat_id=chat_id,
        coordination_scope=coordination_scope,
        thread_id=thread_id,
    ):
        return list(active.entries)
    return buffered_chat_messages(
        platform,
        chat_id,
        coordination_scope=coordination_scope,
        thread_id=thread_id,
    )


def _recent_media(
    platform: str,
    chat_id: int | str,
    *,
    allowed: Callable[[str | None], bool],
    max_count: int,
    coordination_scope: str | None,
    thread_id: int | str | None = None,
) -> list[dict[str, Any]]:
    result = []
    for message in reversed(
        scoped_chat_messages(platform, chat_id, coordination_scope=coordination_scope, thread_id=thread_id)
    ):
        media_type = next((label for label in message["media_types"] if allowed(label)), None)
        if media_type:
            result.append(
                {
                    "msg_id": message["msg_id"],
                    "user_name": message["user_name"],
                    "media_type": media_type,
                    "timestamp": message["timestamp"],
                }
            )
            if len(result) >= max_count:
                break
    return result


def get_recent_media_messages(
    platform: str,
    chat_id: int | str,
    max_count: int = 10,
    *,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
) -> list[dict[str, Any]]:
    return _recent_media(
        platform,
        chat_id,
        allowed=lambda media_type: (
            media_type == "photo" or bool(media_type and media_type.startswith("sticker"))
        ),
        max_count=max_count,
        coordination_scope=coordination_scope,
        thread_id=thread_id,
    )


def get_recent_audio_messages(
    platform: str,
    chat_id: int | str,
    max_count: int = 10,
    *,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
) -> list[dict[str, Any]]:
    return _recent_media(
        platform,
        chat_id,
        allowed=lambda media_type: media_type in {"voice", "audio"},
        max_count=max_count,
        coordination_scope=coordination_scope,
        thread_id=thread_id,
    )


def _history_match(entry: dict[str, Any], text: str) -> dict[str, Any]:
    display_name = str(entry.get("user_name") or "").strip()
    username = str(entry.get("username") or "").strip().lstrip("@")
    sender = f"{display_name} (@{username})" if username else display_name
    ts = entry_timestamp(entry)
    ts_str = datetime.fromtimestamp(ts).astimezone().isoformat() if ts > 0 else "unknown"
    return {
        "message_id": str(entry["msg_id"]),
        "sender": sender,
        "timestamp": ts_str,
        "text": text,
        "media_types": list(entry["media_types"]),
    }


def search_chat_history(
    msg: UnifiedMessage,
    query: str = "",
    *,
    coordination_scope: str,
    sender: str | None = None,
    media_type: str | None = None,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Find recent literal matches within the triggering chat (and topic/thread) context."""
    messages = scoped_chat_messages(
        msg.platform,
        msg.chat.id,
        coordination_scope=coordination_scope,
        thread_id=msg.chat.thread_id,
    )
    query = query.casefold()
    sender_filter = sender.casefold() if sender else None
    seen = {str(msg.id)}
    results = []
    for entry in reversed(messages):
        message_id = str(entry["msg_id"])
        if message_id in seen:
            continue
        seen.add(message_id)
        if media_type and not any(label.split(" ", 1)[0] == media_type for label in entry["media_types"]):
            continue
        text = entry["text"]
        position = text.casefold().find(query)
        if position == -1:
            continue
        if sender_filter:
            uname = entry.get("username", "")
            uname_part = f"@{uname} {uname}" if uname else ""
            sender_text = f"{entry['user_name']} {uname_part} {compact_user_id(entry['user_id'])}".casefold()
            if sender_filter.lstrip("@") not in sender_text:
                continue
        snippet_start = max(0, min(position - 80, len(text) - 600))
        results.append(_history_match(entry, text[snippet_start : snippet_start + 600]))
        if len(results) == limit:
            break
    return results


def get_chat_history_message(
    msg: UnifiedMessage, message_id: str, *, coordination_scope: str
) -> list[dict[str, Any]]:
    """Return retained text for one message from this interaction (including injected ancestors)."""
    active = get_interaction_history()
    same_active = active is not None and active.matches(
        platform=msg.platform,
        chat_id=msg.chat.id,
        coordination_scope=coordination_scope,
        thread_id=msg.chat.thread_id,
    )
    if same_active and message_id in active.deleted_ids:
        return []
    messages = (
        list(active.entries)
        if same_active
        else buffered_chat_messages(
            msg.platform,
            msg.chat.id,
            coordination_scope=coordination_scope,
            thread_id=msg.chat.thread_id,
        )
    )
    for entry in reversed(messages):
        if str(entry["msg_id"]) == message_id:
            return [_history_match(entry, entry["text"])]
    if same_active:
        extra = active.extra_entries_by_id.get(message_id)
        if extra is not None:
            return [_history_match(extra, extra["text"])]
    return []
