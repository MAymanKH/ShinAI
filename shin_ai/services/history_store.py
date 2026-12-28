"""Bounded, credential-scoped SQLite WAL history store and legacy 78f1c91 migration."""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

from shin_ai.core.transcript import (
    entry_timestamp,
    numeric_msg_id,
    sanitize_display_name,
    sanitize_single_line,
)
from shin_ai.settings import get_settings
from shin_ai.utils.logger_config import logger

_SQLITE_TIMEOUT_SECONDS = 5.0
_SQLITE_BUSY_TIMEOUT_MS = 5_000
_GLOBAL_PRUNE_INTERVAL_SECONDS = 60.0
_SQLITE_IN_CHUNK_SIZE = 500
MAX_MEDIA_DESCRIPTOR_BYTES = 16_384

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

CREATE TABLE IF NOT EXISTS chat_history_media (
    chat_key TEXT NOT NULL,
    msg_id TEXT NOT NULL,
    recorded_at REAL NOT NULL,
    descriptor BLOB NOT NULL,
    PRIMARY KEY (chat_key, msg_id)
);
CREATE INDEX IF NOT EXISTS idx_chat_history_media_recorded
    ON chat_history_media(recorded_at);
"""


def _enable_wal(conn: sqlite3.Connection) -> None:
    # Simultaneous journal-mode upgrades can return SQLITE_BUSY without
    # invoking SQLite's busy handler. Retry only that transient condition.
    deadline = time.monotonic() + _SQLITE_TIMEOUT_SECONDS
    while True:
        try:
            conn.execute("PRAGMA journal_mode=WAL").fetchone()
            return
        except sqlite3.OperationalError as error:
            if (
                getattr(error, "sqlite_errorcode", None) != sqlite3.SQLITE_BUSY
                or time.monotonic() >= deadline
            ):
                raise
            time.sleep(0.01)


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


def _query_legacy_tables(conn: sqlite3.Connection) -> set[str]:
    return {
        row[0]
        for row in conn.execute(
            """
            SELECT name FROM sqlite_master
            WHERE type='table' AND name IN ('chat_context_chats', 'chat_context_messages')
            """
        )
    }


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
        self._submit_lock = threading.Lock()
        self._closing: Future[None] | None = None
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="shinai-history-db",
        )
        self._connection: sqlite3.Connection | None = None
        self._closed = False
        self._last_global_prune = 0.0
        self._writes_since_prune = 0

    async def run_async(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Execute a store method on the dedicated single-worker thread off the event loop."""
        with self._submit_lock:
            if self._closing is not None:
                return None
            future = self._executor.submit(fn, *args, **kwargs)
        return await asyncio.wrap_future(future)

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
                _enable_wal(conn)
                conn.execute("PRAGMA synchronous=NORMAL")
            conn.executescript(_SCHEMA)
            if _query_legacy_tables(conn):
                self._migrate_legacy_tables_locked(conn)
        except BaseException:
            conn.close()
            raise
        self._connection = conn
        return conn

    def _migrate_legacy_tables_locked(self, conn: sqlite3.Connection) -> None:
        """Atomically migrate 78f1c91 chat_context_* rows into chat_history_* and scrub legacy data."""
        now = self._clock()
        cutoff = now - self.retention_seconds if self.retention_seconds > 0 else 0.0
        migrated_rows = 0
        skipped_expired = 0
        skipped_invalid = 0
        skipped_discord = 0
        migrated_chats: dict[str, float] = {}

        conn.execute("BEGIN IMMEDIATE")
        try:
            # Re-check inside BEGIN IMMEDIATE to avoid TOCTOU races between two instances.
            legacy_tables = _query_legacy_tables(conn)
            if not legacy_tables:
                conn.execute("COMMIT")
                return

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
                    # Discord never persists chat history locally; drop legacy Discord rows cleanly.
                    if resolved_platform == "discord" or str(storage_key or "").strip().lower().startswith(
                        "discord|"
                    ):
                        skipped_discord += 1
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
                            numeric_msg_id(
                                clean["msg_id"],
                                uses_integer_message_ids=(clean["platform"] != "whatsapp"),
                            ),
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
            "Migrated legacy chat_context_* tables — migrated=%d chats=%d expired=%d discord=%d invalid=%d",
            migrated_rows,
            len(migrated_chats),
            skipped_expired,
            skipped_discord,
            skipped_invalid,
            extra={
                "event_name": "context_store.migrated",
                "event_fields": {
                    "migrated_rows": migrated_rows,
                    "migrated_chats": len(migrated_chats),
                    "skipped_expired": skipped_expired,
                    "skipped_discord": skipped_discord,
                    "skipped_invalid": skipped_invalid,
                },
            },
        )

    def _prune_chat_media_locked(self, conn: sqlite3.Connection, chat_key: str, *, cutoff: float) -> None:
        if cutoff > 0:
            conn.execute(
                "DELETE FROM chat_history_media WHERE chat_key = ? AND recorded_at < ?",
                (chat_key, cutoff),
            )
        conn.execute(
            """
            DELETE FROM chat_history_media
            WHERE chat_key = ?
              AND msg_id IN (
                  SELECT msg_id FROM chat_history_media
                  WHERE chat_key = ?
                  ORDER BY recorded_at DESC, rowid DESC
                  LIMIT -1 OFFSET ?
              )
            """,
            (chat_key, chat_key, self.messages_per_chat),
        )

    def _prune_chat_locked(self, conn: sqlite3.Connection, chat_key: str, *, cutoff: float) -> None:
        # Delete expired rows first so expired rows can never push valid rows past the OFFSET cap.
        if cutoff > 0:
            conn.execute(
                "DELETE FROM chat_history_messages WHERE chat_key = ? AND recorded_at < ?",
                (chat_key, cutoff),
            )
        conn.execute(
            """
            DELETE FROM chat_history_messages
            WHERE chat_key = ?
              AND msg_id IN (
                  SELECT msg_id FROM chat_history_messages
                  WHERE chat_key = ?
                  ORDER BY
                      CASE WHEN numeric_id IS NOT NULL THEN 0 ELSE 1 END ASC,
                      numeric_id DESC,
                      timestamp DESC,
                      rowid DESC
                  LIMIT -1 OFFSET ?
              )
            """,
            (chat_key, chat_key, self.messages_per_chat),
        )
        self._prune_chat_media_locked(conn, chat_key, cutoff=cutoff)

    def _prune_global_locked(self, conn: sqlite3.Connection, *, cutoff: float) -> None:
        if cutoff > 0:
            conn.execute("DELETE FROM chat_history_messages WHERE recorded_at < ?", (cutoff,))
            conn.execute("DELETE FROM chat_history_media WHERE recorded_at < ?", (cutoff,))
            conn.execute("DELETE FROM chat_history_chats WHERE updated_at < ?", (cutoff,))
        conn.execute(
            """
            DELETE FROM chat_history_chats
            WHERE chat_key NOT IN (
                SELECT DISTINCT chat_key FROM chat_history_messages
                UNION
                SELECT DISTINCT chat_key FROM chat_history_media
            )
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
        conn.execute(
            """
            DELETE FROM chat_history_media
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
        uses_integer_message_ids: bool = True,
        now: float,
    ) -> int:
        deduped: dict[str, dict[str, Any]] = {}
        for raw in entries:
            clean = _sanitize_entry(raw, max_text_chars=self.max_text_chars, fallback_ts=now)
            if clean is not None:
                deduped[str(clean["msg_id"])] = clean
        del_id_strs = [str(mid) for mid in delete_ids if mid is not None and not isinstance(mid, bool)]
        del_id_set = frozenset(del_id_strs)
        for mid in del_id_set:
            deduped.pop(mid, None)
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
                conn.executemany(
                    "DELETE FROM chat_history_media WHERE chat_key = ? AND msg_id = ?",
                    [(chat_key, mid) for mid in del_id_strs],
                )
            if deduped:
                existing_by_id = self._fetch_existing_locked(conn, chat_key, list(deduped))
                rows_to_insert: list[tuple[Any, ...]] = []
                rows_to_update: list[tuple[Any, ...]] = []
                for mid_str, item in deduped.items():
                    new_num_id = numeric_msg_id(
                        item["msg_id"], uses_integer_message_ids=uses_integer_message_ids
                    )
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
                """
                SELECT MAX(recorded_at) FROM (
                    SELECT MAX(recorded_at) AS recorded_at FROM chat_history_messages WHERE chat_key = ?
                    UNION ALL
                    SELECT MAX(recorded_at) AS recorded_at FROM chat_history_media WHERE chat_key = ?
                )
                """,
                (chat_key, chat_key),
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
        uses_integer_message_ids: bool = True,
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
                uses_integer_message_ids=uses_integer_message_ids,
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
        uses_integer_message_ids: bool = True,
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
                    uses_integer_message_ids=uses_integer_message_ids,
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

    def save_media_descriptors(
        self,
        chat_key: str,
        descriptors: Sequence[tuple[int | str, bytes]],
        *,
        overwrite: bool = True,
        max_descriptor_bytes: int = MAX_MEDIA_DESCRIPTOR_BYTES,
    ) -> int:
        """Persist bounded, opaque media descriptors (never raw media bytes) for one scoped chat."""
        if not descriptors:
            return 0
        deduped: dict[str, bytes] = {}
        for raw_id, blob in descriptors:
            if raw_id is None or isinstance(raw_id, bool):
                continue
            msg_id = str(raw_id).strip()
            if (
                not msg_id
                or not isinstance(blob, (bytes, bytearray))
                or not 0 < len(blob) <= max_descriptor_bytes
            ):
                continue
            deduped[msg_id] = bytes(blob)
        if not deduped:
            return 0

        now = self._clock()
        cutoff = now - self.retention_seconds if self.retention_seconds > 0 else 0.0
        with self._lock:
            if self._closed:
                return 0
            conn = self._connect_locked()
            conn.execute("BEGIN IMMEDIATE")
            try:
                before_changes = conn.total_changes
                existing: dict[str, tuple[float, bytes]] = {}
                msg_ids = list(deduped)
                for start in range(0, len(msg_ids), _SQLITE_IN_CHUNK_SIZE):
                    chunk = msg_ids[start : start + _SQLITE_IN_CHUNK_SIZE]
                    placeholders = ",".join("?" for _ in chunk)
                    rows = conn.execute(
                        f"""
                        SELECT msg_id, recorded_at, descriptor
                        FROM chat_history_media
                        WHERE chat_key = ? AND msg_id IN ({placeholders})
                        """,
                        (chat_key, *chunk),
                    ).fetchall()
                    for mid, rec_at, desc in rows:
                        existing[str(mid)] = (float(rec_at), bytes(desc))

                rows_to_insert: list[tuple[Any, ...]] = []
                rows_to_update: list[tuple[Any, ...]] = []
                for mid, blob in deduped.items():
                    prev = existing.get(mid)
                    if prev is not None:
                        prev_recorded_at, prev_blob = prev
                        if not overwrite:
                            continue
                        if cutoff > 0 and prev_recorded_at < cutoff:
                            continue
                        if prev_blob == blob:
                            continue
                        rows_to_update.append((blob, chat_key, mid))
                    else:
                        rows_to_insert.append((chat_key, mid, now, blob))

                if rows_to_insert:
                    conn.executemany(
                        """
                        INSERT OR IGNORE INTO chat_history_media (
                            chat_key, msg_id, recorded_at, descriptor
                        )
                        VALUES (?, ?, ?, ?)
                        """,
                        rows_to_insert,
                    )
                if rows_to_update:
                    conn.executemany(
                        """
                        UPDATE chat_history_media
                        SET descriptor = ?
                        WHERE chat_key = ? AND msg_id = ?
                        """,
                        rows_to_update,
                    )
                changed = conn.total_changes - before_changes
                self._prune_chat_media_locked(conn, chat_key, cutoff=cutoff)
                max_recorded = conn.execute(
                    """
                    SELECT MAX(recorded_at) FROM (
                        SELECT MAX(recorded_at) AS recorded_at FROM chat_history_messages WHERE chat_key = ?
                        UNION ALL
                        SELECT MAX(recorded_at) AS recorded_at FROM chat_history_media WHERE chat_key = ?
                    )
                    """,
                    (chat_key, chat_key),
                ).fetchone()[0]
                if max_recorded is not None:
                    conn.execute(
                        """
                        INSERT INTO chat_history_chats (chat_key, updated_at)
                        VALUES (?, ?)
                        ON CONFLICT(chat_key) DO UPDATE SET
                            updated_at = MAX(chat_history_chats.updated_at, excluded.updated_at)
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

    def load_media_descriptor(self, chat_key: str, msg_id: int | str) -> bytes | None:
        """Return one non-expired persisted media descriptor for `(chat_key, msg_id)`."""
        if msg_id is None or isinstance(msg_id, bool):
            return None
        key = str(msg_id).strip()
        if not key:
            return None
        now = self._clock()
        cutoff = now - self.retention_seconds if self.retention_seconds > 0 else 0.0
        with self._lock:
            if self._closed:
                return None
            conn = self._connect_locked()
            row = conn.execute(
                """
                SELECT descriptor
                FROM chat_history_media
                WHERE chat_key = ? AND msg_id = ?
                  AND (? <= 0 OR recorded_at >= ?)
                """,
                (chat_key, key, cutoff, cutoff),
            ).fetchone()
            return bytes(row[0]) if row is not None and row[0] is not None else None

    def chat_count(self) -> int:
        with self._lock:
            if self._closed:
                return 0
            conn = self._connect_locked()
            return int(conn.execute("SELECT COUNT(*) FROM chat_history_chats").fetchone()[0])

    def _close_connection(self) -> None:
        with self._lock:
            self._closed = True
            if self._connection is not None:
                self._connection.close()
                self._connection = None

    def start_close(self) -> Future[None]:
        """Stop accepting submissions and close on the worker after all accepted operations."""
        with self._submit_lock:
            if self._closing is None:
                self._closing = self._executor.submit(self._close_connection)
                self._executor.shutdown(wait=False)
            return self._closing

    def close(self) -> None:
        self.start_close().result()


_store: ChatHistoryStore | None = None
_store_path: Path | None = None
_store_lock = threading.Lock()
_pending_closes: set[Future[None]] = set()


def _finish_close(future: Future[None]) -> None:
    with _store_lock:
        _pending_closes.discard(future)
    if error := future.exception():
        logger.error("Could not close replaced chat history store", exc_info=error)


def get_history_store(*, runtime: Any | None = None) -> ChatHistoryStore:
    """Build or reopen the chat history store lazily so importing reads no config."""
    global _store, _store_path
    cfg = runtime if runtime is not None else get_settings().runtime
    desired_path = cfg.context_database_path.resolve() if cfg.context_database_path else None
    closing: Future[None] | None = None
    with _store_lock:
        if (
            _store is not None
            and _store._closing is None
            and _store_path == desired_path
            and _store.max_chats == cfg.context_max_chats
            and _store.messages_per_chat == cfg.context_messages_per_chat
            and _store.max_text_chars == cfg.context_message_chars
            and _store.retention_seconds == cfg.context_retention_seconds
        ):
            return _store
        if _store is not None:
            closing = _store.start_close()
            _pending_closes.add(closing)
        _store = ChatHistoryStore(
            desired_path,
            max_chats=cfg.context_max_chats,
            messages_per_chat=cfg.context_messages_per_chat,
            max_text_chars=cfg.context_message_chars,
            retention_seconds=cfg.context_retention_seconds,
        )
        _store_path = desired_path
        active = _store
    if closing is not None:
        closing.add_done_callback(_finish_close)
    return active


def reset_context_buffer() -> None:
    """Close and reset the store; used by tests and shutdown."""
    global _store, _store_path
    with _store_lock:
        stale = _store
        _store = None
        _store_path = None
        pending = tuple(_pending_closes)
    if stale is not None:
        stale.close()
    for future in pending:
        future.result()


async def close_chat_context_store() -> None:
    """Close the active chat history store cleanly on shutdown."""
    await asyncio.to_thread(reset_context_buffer)
