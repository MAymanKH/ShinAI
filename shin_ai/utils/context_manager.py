"""Bounded, credential-scoped SQLite WAL store and transcript builder for recent chat history."""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any

from shin_ai.core.request_context import get_interaction_history
from shin_ai.platforms.models import UnifiedMessage, UnifiedUser
from shin_ai.settings import get_settings
from shin_ai.utils.chat_identity import (
    chat_scope_key,
    normalize_chat_id,
    normalize_thread_id,
)
from shin_ai.utils.logger_config import logger

RECENT_CONTEXT_MAX_CHARS = 24_000
_LEGACY_HISTORY_MESSAGE_MAX_CHARS = 800
_SQLITE_TIMEOUT_SECONDS = 5.0
_SQLITE_BUSY_TIMEOUT_MS = 5_000
_GLOBAL_PRUNE_INTERVAL_SECONDS = 60.0

_IMAGE_DOCUMENT_MIME_TYPES = frozenset({"image/jpeg", "image/png", "image/webp"})
_KNOWN_PLATFORMS = frozenset({"telegram", "discord", "whatsapp"})

_RESERVED_PROMPT_TAG = re.compile(
    r"<(?=\s*/?\s*(?:conversation|context)\b)",
    re.IGNORECASE,
)
_CONTROL_OR_BREAK_CHARS = re.compile(r"[\x00-\x1f\x7f\u2028\u2029]+")
_SPOOFED_YOU_TAG = re.compile(r"\[\s*you\s*\]", re.IGNORECASE)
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


@dataclass(frozen=True, slots=True)
class RecentContextStats:
    rendered: str
    complete_ids: set[str]
    included_messages: int
    buffered_messages: int
    excerpted_messages: int
    chars: int


@dataclass(frozen=True, slots=True)
class ConversationTranscriptStats:
    rendered: str
    included_ids: set[str]
    included_messages: int
    scoped_messages: int
    ancestors_added: int
    excerpted_messages: int
    trigger_truncated: bool
    trigger_original_chars: int
    chars: int
    participants: tuple[dict[str, Any], ...]


def escape_conversation_tags(text: str) -> str:
    """Keep reserved <conversation> and <context> tags literal without altering mentions or code."""
    return _RESERVED_PROMPT_TAG.sub("&lt;", text)


def sanitize_single_line(text: str, *, max_chars: int = 80) -> str:
    """Collapse control chars, Unicode line separators, and excess whitespace onto one line."""
    cleaned = _CONTROL_OR_BREAK_CHARS.sub(" ", text)
    collapsed = " ".join(cleaned.split())
    if max_chars > 0 and len(collapsed) > max_chars:
        return collapsed[:max_chars].rstrip()
    return collapsed


def split_legacy_user_name(raw_name: str, explicit_username: str = "") -> tuple[str, str]:
    """Separate display name and username, supporting legacy 'Name (@user)' strings."""
    name = (raw_name or "").strip()
    username = (explicit_username or "").strip().lstrip("@")
    if not username and name:
        match = _LEGACY_TRAILING_USERNAME.match(name)
        if match:
            name = match.group("name").strip()
            username = match.group("username").strip()
    return name, username


def sanitize_display_name(raw_name: str, *, is_bot: bool = False, max_chars: int = 80) -> str:
    """Render a safe single-line speaker name that cannot spoof [YOU] or prompt tags."""
    if is_bot:
        return "[YOU]"
    name, _ = split_legacy_user_name(raw_name)
    cleaned = sanitize_single_line(name, max_chars=max_chars)
    cleaned = _SPOOFED_YOU_TAG.sub("(YOU)", cleaned)
    cleaned = escape_conversation_tags(cleaned)
    return cleaned or "User"


def _sanitize_token(raw: Any, *, max_chars: int = 80) -> str:
    cleaned = sanitize_single_line(str(raw or ""), max_chars=max_chars)
    cleaned = cleaned.replace(" ", "_")
    return escape_conversation_tags(cleaned)


def _encode_transcript_text(text: str) -> str:
    """Encode message text as a single JSON-quoted string safe against multiline/tag injection."""
    encoded = json.dumps(text, ensure_ascii=False)
    encoded = encoded.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    return escape_conversation_tags(encoded)


def _numeric_msg_id(platform: str, msg_id: Any) -> int | None:
    if platform == "whatsapp" or isinstance(msg_id, bool) or msg_id is None:
        return None
    if isinstance(msg_id, int):
        return msg_id
    if isinstance(msg_id, str) and msg_id.isdigit():
        return int(msg_id)
    return None


def _entry_timestamp(entry: dict[str, Any]) -> float:
    raw = entry.get("timestamp")
    try:
        return float(raw) if raw is not None else 0.0
    except (TypeError, ValueError):
        return 0.0


def _is_expired_relative(
    entry_timestamp: float,
    reference_timestamp: float | None,
    max_age_seconds: float | None,
) -> bool:
    if (
        reference_timestamp is None
        or reference_timestamp <= 0
        or max_age_seconds is None
        or max_age_seconds <= 0
        or entry_timestamp <= 0
    ):
        return False
    return (reference_timestamp - entry_timestamp) > max_age_seconds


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
    raw_reply_name = entry.get("reply_to_user_name")
    safe_reply_to_user_name = (
        sanitize_single_line(str(raw_reply_name), max_chars=80) if raw_reply_name else None
    )

    display_name, username = split_legacy_user_name(
        str(entry.get("user_name") or ""),
        str(entry.get("username") or ""),
    )
    safe_username = sanitize_single_line(username, max_chars=64).lstrip("@") if username else ""

    media_types = [
        str(label) for label in (entry.get("media_types") or ()) if isinstance(label, str) and label
    ]
    mentioned = [
        str(item)
        for item in (entry.get("mentioned_users") or ())
        if isinstance(item, (str, int)) and not isinstance(item, bool) and str(item)
    ]

    ts = _entry_timestamp(entry)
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
    if safe_reply_to_user_name:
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
        self._hydrated_chats: OrderedDict[str, bool] = OrderedDict()
        self._render_start_ids: OrderedDict[str, str] = OrderedDict()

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
                            _numeric_msg_id(clean["platform"], clean["msg_id"]),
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

    def upsert(
        self,
        chat_key: str,
        entries: Sequence[dict[str, Any]],
        *,
        overwrite: bool = True,
    ) -> int:
        """Insert or update sanitized entries for one scoped chat, enforcing bounds."""
        if not entries:
            return 0
        now = self._clock()
        sanitized: list[dict[str, Any]] = []
        for raw in entries:
            clean = _sanitize_entry(raw, max_text_chars=self.max_text_chars, fallback_ts=now)
            if clean is not None:
                sanitized.append(clean)
        if not sanitized:
            return 0

        with self._lock:
            if self._closed:
                return 0
            conn = self._connect_locked()
            rows = [
                (
                    chat_key,
                    str(item["msg_id"]),
                    _numeric_msg_id(item["platform"], item["msg_id"]),
                    float(item["timestamp"]),
                    now,
                    json.dumps(item, ensure_ascii=False, separators=(",", ":")),
                )
                for item in sanitized
            ]
            sql = (
                """
                INSERT INTO chat_history_messages (chat_key, msg_id, numeric_id, timestamp, recorded_at, payload_json)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(chat_key, msg_id) DO UPDATE SET
                    numeric_id = excluded.numeric_id,
                    timestamp = excluded.timestamp,
                    recorded_at = excluded.recorded_at,
                    payload_json = excluded.payload_json
                """
                if overwrite
                else """
                INSERT INTO chat_history_messages (chat_key, msg_id, numeric_id, timestamp, recorded_at, payload_json)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(chat_key, msg_id) DO NOTHING
                """
            )
            cutoff = now - self.retention_seconds if self.retention_seconds > 0 else 0.0
            conn.execute("BEGIN IMMEDIATE")
            try:
                before_changes = conn.total_changes
                conn.executemany(sql, rows)
                changed = conn.total_changes - before_changes
                conn.execute(
                    """
                    INSERT INTO chat_history_chats (chat_key, updated_at)
                    VALUES (?, ?)
                    ON CONFLICT(chat_key) DO UPDATE SET
                        updated_at = MAX(chat_history_chats.updated_at, excluded.updated_at)
                    """,
                    (chat_key, now),
                )
                self._prune_chat_locked(conn, chat_key, cutoff=cutoff)
                self._maybe_prune_global_locked(conn, now=now, cutoff=cutoff)
                conn.execute("COMMIT")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            return changed

    def reconcile_range(
        self,
        chat_key: str,
        entries: Sequence[dict[str, Any]],
        *,
        delete_ids: Sequence[int | str] = (),
    ) -> int:
        """Atomically overwrite stale duplicates with fresh entries and remove deleted IDs."""
        if not entries and not delete_ids:
            return 0
        now = self._clock()
        sanitized: list[dict[str, Any]] = []
        for raw in entries:
            clean = _sanitize_entry(raw, max_text_chars=self.max_text_chars, fallback_ts=now)
            if clean is not None:
                sanitized.append(clean)
        del_id_strs = [str(mid) for mid in delete_ids if mid is not None and not isinstance(mid, bool)]
        if not sanitized and not del_id_strs:
            return 0

        with self._lock:
            if self._closed:
                return 0
            conn = self._connect_locked()
            cutoff = now - self.retention_seconds if self.retention_seconds > 0 else 0.0
            conn.execute("BEGIN IMMEDIATE")
            try:
                before_changes = conn.total_changes
                if del_id_strs:
                    conn.executemany(
                        "DELETE FROM chat_history_messages WHERE chat_key = ? AND msg_id = ?",
                        [(chat_key, mid) for mid in del_id_strs],
                    )
                if sanitized:
                    # Preserve reply author hints when fresh ID-only fetch lacks them for same parent.
                    existing_by_id: dict[str, dict[str, Any]] = {}
                    placeholders = ",".join("?" for _ in sanitized)
                    existing_rows = conn.execute(
                        f"""
                        SELECT msg_id, payload_json FROM chat_history_messages
                        WHERE chat_key = ? AND msg_id IN ({placeholders})
                        """,
                        (chat_key, *(str(item["msg_id"]) for item in sanitized)),
                    ).fetchall()
                    for mid, pjson in existing_rows:
                        parsed = _deserialize_entry(pjson)
                        if parsed is not None:
                            existing_by_id[str(mid)] = parsed

                    rows = []
                    for item in sanitized:
                        mid_str = str(item["msg_id"])
                        prev = existing_by_id.get(mid_str)
                        if (
                            prev is not None
                            and item.get("reply_to_id") is not None
                            and str(prev.get("reply_to_id")) == str(item["reply_to_id"])
                        ):
                            if (
                                item.get("reply_to_user_id") is None
                                and prev.get("reply_to_user_id") is not None
                            ):
                                item["reply_to_user_id"] = prev["reply_to_user_id"]
                            if not item.get("reply_to_user_name") and prev.get("reply_to_user_name"):
                                item["reply_to_user_name"] = prev["reply_to_user_name"]
                        rows.append(
                            (
                                chat_key,
                                mid_str,
                                _numeric_msg_id(item["platform"], item["msg_id"]),
                                float(item["timestamp"]),
                                now,
                                json.dumps(item, ensure_ascii=False, separators=(",", ":")),
                            )
                        )
                    conn.executemany(
                        """
                        INSERT INTO chat_history_messages (
                            chat_key, msg_id, numeric_id, timestamp, recorded_at, payload_json
                        )
                        VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT(chat_key, msg_id) DO UPDATE SET
                            numeric_id = excluded.numeric_id,
                            timestamp = excluded.timestamp,
                            recorded_at = excluded.recorded_at,
                            payload_json = excluded.payload_json
                        """,
                        rows,
                    )
                    conn.execute(
                        """
                        INSERT INTO chat_history_chats (chat_key, updated_at)
                        VALUES (?, ?)
                        ON CONFLICT(chat_key) DO UPDATE SET
                            updated_at = MAX(chat_history_chats.updated_at, excluded.updated_at)
                        """,
                        (chat_key, now),
                    )
                self._prune_chat_locked(conn, chat_key, cutoff=cutoff)
                remaining = conn.execute(
                    "SELECT 1 FROM chat_history_messages WHERE chat_key = ? LIMIT 1",
                    (chat_key,),
                ).fetchone()
                if remaining is None:
                    conn.execute("DELETE FROM chat_history_chats WHERE chat_key = ?", (chat_key,))
                self._maybe_prune_global_locked(conn, now=now, cutoff=cutoff)
                changed = conn.total_changes - before_changes
                conn.execute("COMMIT")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            return changed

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

    def load_messages(
        self,
        chat_key: str,
        *,
        limit: int | None = None,
        reference_timestamp: float | None = None,
        max_age_seconds: float | None = None,
    ) -> list[dict[str, Any]]:
        """Return retained non-expired messages for one scoped chat in chronological order."""
        row_limit = self.messages_per_chat if limit is None else max(0, limit)
        if row_limit == 0:
            return []
        effective_age = self.retention_seconds if max_age_seconds is None else max_age_seconds
        cutoff = self._clock() - effective_age if effective_age and effective_age > 0 else 0.0
        with self._lock:
            if self._closed:
                return []
            conn = self._connect_locked()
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
            if _is_expired_relative(_entry_timestamp(entry), reference_timestamp, effective_age):
                continue
            entries.append(entry)
        return entries

    def chat_count(self) -> int:
        with self._lock:
            if self._closed:
                return 0
            conn = self._connect_locked()
            return int(conn.execute("SELECT COUNT(*) FROM chat_history_chats").fetchone()[0])

    def is_hydrated(self, chat_key: str) -> bool:
        with self._lock:
            return chat_key in self._hydrated_chats

    def mark_hydrated(self, chat_key: str) -> None:
        with self._lock:
            self._hydrated_chats[chat_key] = True
            self._hydrated_chats.move_to_end(chat_key)
            while len(self._hydrated_chats) > self.max_chats:
                self._hydrated_chats.popitem(last=False)

    def get_render_start_id(self, chat_key: str) -> str | None:
        with self._lock:
            return self._render_start_ids.get(chat_key)

    def set_render_start_id(self, chat_key: str, msg_id: str | None) -> None:
        with self._lock:
            if msg_id is None:
                self._render_start_ids.pop(chat_key, None)
                return
            self._render_start_ids[chat_key] = msg_id
            self._render_start_ids.move_to_end(chat_key)
            while len(self._render_start_ids) > self.max_chats:
                self._render_start_ids.popitem(last=False)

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
            self._hydrated_chats.clear()
            self._render_start_ids.clear()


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


def compact_user_id(user_id: int | str) -> str:
    """Shorten standard WhatsApp JIDs while preserving unique user identity."""
    raw = str(user_id)
    if raw.endswith("@s.whatsapp.net"):
        return raw.removesuffix("@s.whatsapp.net")
    return raw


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


def mentioned_user_labels(msg: UnifiedMessage) -> list[str]:
    """Return human-readable mention labels with speaker names and [u:id]."""
    labels: list[str] = []
    for entities, source in ((msg.entities, msg.text or ""), (msg.caption_entities, msg.caption or "")):
        for entity in entities:
            if entity.type not in {"MENTION", "TEXT_MENTION"}:
                continue
            if entity.user is not None:
                uid = compact_user_id(entity.user.id)
                if entity.user.is_self:
                    labels.append(f"you [u:{uid}]")
                else:
                    name = (entity.user.full_name or entity.user.first_name or "").strip()
                    if name and name != uid and name != str(entity.user.id):
                        labels.append(f"{sanitize_display_name(name)} [u:{uid}]")
                    else:
                        labels.append(f"[u:{uid}]")
            elif entity.type == "MENTION":
                handle = _slice_utf16(source, entity.offset, entity.length).strip()
                if handle.startswith("@") and len(handle) > 1:
                    labels.append(handle)
    return list(dict.fromkeys(labels))


def reply_parent_id(msg: UnifiedMessage) -> int | str | None:
    if msg.reply_to_message_id is not None:
        return msg.reply_to_message_id
    return msg.reply_to_message.id if msg.reply_to_message else None


def build_message_entry(msg: UnifiedMessage, *, max_text_chars: int | None = None) -> dict[str, Any] | None:
    """Convert a UnifiedMessage into a JSON-safe history entry dict."""
    if not msg.chat or not msg.from_user:
        return None

    compact_uid = compact_user_id(msg.from_user.id)
    user_name = (msg.from_user.full_name or msg.from_user.first_name or "").strip()
    username = (msg.from_user.username or "").strip().lstrip("@")
    if username == compact_uid:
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
    parent = msg.reply_to_message
    parent_id = reply_parent_id(msg)
    parent_author = parent.from_user if parent else None
    parent_name: str | None = None
    if parent_author is not None:
        parent_name = (
            "[YOU]"
            if parent_author.is_self
            else (parent_author.full_name or parent_author.first_name or "").strip()
        )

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
    if parent_name:
        entry["reply_to_user_name"] = parent_name
    if msg.from_user.is_self:
        entry["is_bot"] = True
    return entry


def _build_message_entry(msg: UnifiedMessage) -> dict[str, Any] | None:
    entry = build_message_entry(msg)
    if entry is not None and entry["timestamp"] <= 0:
        entry["timestamp"] = time.time()
    return entry


def _matches_chat_scope(
    msg: UnifiedMessage,
    *,
    platform: str,
    chat_id: int | str,
    thread_id: int | str | None,
) -> bool:
    if msg.platform != platform or not msg.chat:
        return False
    if normalize_chat_id(platform, msg.chat.id) != normalize_chat_id(platform, chat_id):
        return False
    return normalize_thread_id(msg.chat.thread_id) == normalize_thread_id(thread_id)


def add_message_to_context(msg: UnifiedMessage, *, coordination_scope: str | None = None) -> None:
    entry = _build_message_entry(msg)
    if entry is None:
        return
    chat_key = _get_chat_key(msg.platform, msg.chat.id, coordination_scope, thread_id=msg.chat.thread_id)
    try:
        _get_store().upsert(chat_key, (entry,), overwrite=True)
    except (OSError, sqlite3.Error):
        logger.warning(
            "Could not persist incoming chat context",
            exc_info=True,
            extra={"event_name": "context_store.write_failed"},
        )


async def add_message_to_context_async(msg: UnifiedMessage, *, coordination_scope: str | None = None) -> None:
    """Persist an incoming message off the asyncio event loop."""
    entry = _build_message_entry(msg)
    if entry is None:
        return
    chat_key = _get_chat_key(msg.platform, msg.chat.id, coordination_scope, thread_id=msg.chat.thread_id)
    store = _get_store()
    try:
        await store.run_async(store.upsert, chat_key, (entry,), overwrite=True)
    except (OSError, sqlite3.Error):
        logger.warning(
            "Could not persist incoming chat context",
            exc_info=True,
            extra={"event_name": "context_store.write_failed"},
        )


def _build_bot_entry(
    *,
    platform: str,
    msg_id: int | str,
    text: str | None,
    bot_user: UnifiedUser,
    reply_to_id: int | str | None = None,
    reply_to_user_id: int | str | None = None,
    media_type: str | None = None,
    timestamp: float | None = None,
) -> dict[str, Any]:
    compact_uid = compact_user_id(bot_user.id)
    user_name = (bot_user.full_name or bot_user.first_name or "Bot").strip()
    username = (bot_user.username or "").strip().lstrip("@")
    if username == compact_uid:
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
    return entry


def add_bot_message_to_context(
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
    if not bot_user:
        return
    chat_key = _get_chat_key(platform, chat_id, coordination_scope, thread_id=thread_id)
    entry = _build_bot_entry(
        platform=platform,
        msg_id=msg_id,
        text=text,
        bot_user=bot_user,
        reply_to_id=reply_to_id,
        reply_to_user_id=reply_to_user_id,
        media_type=media_type,
        timestamp=timestamp,
    )
    try:
        _get_store().upsert(chat_key, (entry,), overwrite=True)
    except (OSError, sqlite3.Error):
        logger.warning(
            "Could not persist outgoing bot context",
            exc_info=True,
            extra={"event_name": "context_store.write_failed"},
        )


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
    chat_key = _get_chat_key(platform, chat_id, coordination_scope, thread_id=thread_id)
    entry = _build_bot_entry(
        platform=platform,
        msg_id=msg_id,
        text=text,
        bot_user=bot_user,
        reply_to_id=reply_to_id,
        reply_to_user_id=reply_to_user_id,
        media_type=media_type,
        timestamp=timestamp,
    )
    store = _get_store()
    try:
        await store.run_async(store.upsert, chat_key, (entry,), overwrite=True)
    except (OSError, sqlite3.Error):
        logger.warning(
            "Could not persist outgoing bot context",
            exc_info=True,
            extra={"event_name": "context_store.write_failed"},
        )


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
    retention_seconds = get_settings().runtime.context_retention_seconds
    entries: list[dict[str, Any]] = []
    for item in messages:
        if not _matches_chat_scope(item, platform=platform, chat_id=chat_id, thread_id=thread_id):
            continue
        entry = _build_message_entry(item)
        if entry is None:
            continue
        if _is_expired_relative(_entry_timestamp(entry), reference_timestamp, retention_seconds):
            continue
        entries.append(entry)
    if not entries:
        return 0
    chat_key = _get_chat_key(platform, chat_id, coordination_scope, thread_id=thread_id)
    try:
        return _get_store().upsert(chat_key, entries, overwrite=False)
    except (OSError, sqlite3.Error):
        logger.warning(
            "Could not persist seeded chat history",
            exc_info=True,
            extra={"event_name": "context_store.write_failed"},
        )
        return 0


async def reconcile_chat_history_async(
    platform: str,
    chat_id: int | str,
    messages: Sequence[UnifiedMessage],
    *,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
    delete_ids: Sequence[int | str] = (),
) -> int:
    """Overwrite stale saved entries with fresh platform data and prune deleted IDs off the loop."""
    entries: list[dict[str, Any]] = []
    for item in messages:
        if not _matches_chat_scope(item, platform=platform, chat_id=chat_id, thread_id=thread_id):
            continue
        entry = _build_message_entry(item)
        if entry is not None:
            entries.append(entry)
    if not entries and not delete_ids:
        return 0
    chat_key = _get_chat_key(platform, chat_id, coordination_scope, thread_id=thread_id)
    store = _get_store()
    try:
        result = await store.run_async(store.reconcile_range, chat_key, entries, delete_ids=delete_ids)
        return int(result or 0)
    except (OSError, sqlite3.Error):
        logger.warning(
            "Could not reconcile chat history",
            exc_info=True,
            extra={"event_name": "context_store.write_failed"},
        )
        return 0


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


def is_chat_history_hydrated(
    platform: str,
    chat_id: int | str,
    *,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
) -> bool:
    return _get_store().is_hydrated(_get_chat_key(platform, chat_id, coordination_scope, thread_id=thread_id))


def mark_chat_history_hydrated(
    platform: str,
    chat_id: int | str,
    *,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
) -> None:
    _get_store().mark_hydrated(_get_chat_key(platform, chat_id, coordination_scope, thread_id=thread_id))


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


def text_excerpt(text: str, limit: int) -> str:
    """Keep the opening and the end, with an explicit gap between them."""
    if len(text) <= limit:
        return text
    if limit <= 1:
        return "…" if limit == 1 else ""
    head = (limit - 1) * 3 // 5
    tail = limit - 1 - head
    return f"{text[:head]}…{text[-tail:]}"


def _chronological_sort_key(entry: dict[str, Any]) -> tuple[int, int, float]:
    num_id = _numeric_msg_id(str(entry.get("platform") or ""), entry.get("msg_id"))
    ts = _entry_timestamp(entry)
    if num_id is not None:
        return (0, num_id, ts)
    return (1, 0, ts)


def _format_local_date_time(ts: float) -> tuple[str | None, str]:
    if ts <= 0:
        return None, "??:??:??"
    try:
        dt = datetime.fromtimestamp(ts).astimezone()
        return dt.strftime("%Y-%m-%d"), dt.strftime("%H:%M:%S")
    except (OSError, OverflowError, TypeError, ValueError):
        return None, "??:??:??"


def _format_transcript_header(
    entry: dict[str, Any],
    *,
    all_by_id: dict[str, dict[str, Any]],
    speaker_names: dict[str, str],
    unavailable_reply_ids: set[str] | frozenset[str],
) -> tuple[str | None, str]:
    date_str, time_str = _format_local_date_time(_entry_timestamp(entry))
    mid = _sanitize_token(entry.get("msg_id"))
    is_bot = bool(entry.get("is_bot"))
    speaker = sanitize_display_name(str(entry.get("user_name") or ""), is_bot=is_bot)
    raw_uid = entry.get("user_id")
    uid = _sanitize_token(compact_user_id(raw_uid)) if raw_uid not in (None, "") else ""
    speaker_part = f"{speaker} [u:{uid}]" if uid else speaker

    parts = [time_str, f"#{mid}", speaker_part]

    reply_id = entry.get("reply_to_id")
    if reply_id is not None:
        pid = _sanitize_token(reply_id)
        parent = all_by_id.get(str(reply_id))
        if parent is not None:
            pname = sanitize_display_name(
                str(parent.get("user_name") or ""),
                is_bot=bool(parent.get("is_bot")),
            )
        elif entry.get("reply_to_user_name"):
            raw_pname = str(entry["reply_to_user_name"])
            pname = "[YOU]" if raw_pname == "[YOU]" else sanitize_display_name(raw_pname)
        elif entry.get("reply_to_user_id") not in (None, ""):
            puid = compact_user_id(entry["reply_to_user_id"])
            pname = speaker_names.get(puid) or f"[u:{_sanitize_token(puid)}]"
        else:
            pname = ""
        suffix = " (unavailable)" if str(reply_id) in unavailable_reply_ids else ""
        parts.append(f"↳ #{pid} {pname}{suffix}" if pname else f"↳ #{pid}{suffix}")

    mentions = entry.get("mentioned_users") or ()
    if mentions:
        clean_mentions = [
            _sanitize_token(compact_user_id(item), max_chars=64) for item in mentions[:8] if str(item).strip()
        ]
        if clean_mentions:
            parts.append(f"mentions:{','.join(clean_mentions)}")

    media = entry.get("media_types") or ()
    if media:
        clean_media = [sanitize_single_line(str(m), max_chars=40) for m in media if str(m).strip()]
        if clean_media:
            parts.append(f"[{', '.join(escape_conversation_tags(m) for m in clean_media)}]")

    return date_str, " ".join(parts)


def _format_transcript_line(header: str, text: str, *, has_media: bool) -> str:
    if text:
        return f"{header}: {_encode_transcript_text(text)}"
    if has_media:
        return header
    return f'{header}: ""'


@dataclass(slots=True)
class _RenderedEntry:
    order: int
    msg_id: str
    date_str: str | None
    header: str
    line: str
    text: str
    has_media: bool
    excerpted: bool
    entry: dict[str, Any]


def _assemble_chronological(items: Sequence[_RenderedEntry]) -> str:
    ordered = sorted(items, key=lambda item: item.order)
    lines: list[str] = []
    last_date: str | None = None
    for item in ordered:
        if item.date_str is not None and item.date_str != last_date:
            lines.append(f"[{item.date_str}]")
            last_date = item.date_str
        lines.append(item.line)
    return "\n".join(lines)


def _fit_excerpt_line(
    item: _RenderedEntry,
    selected: Sequence[_RenderedEntry],
    *,
    max_chars: int,
) -> _RenderedEntry | None:
    """Binary-search the longest excerpt of `item` that keeps the assembled transcript <= max_chars."""
    if not item.text:
        return None
    low, high = 1, len(item.text) - 1
    best: _RenderedEntry | None = None
    while low <= high:
        mid = (low + high) // 2
        candidate_text = text_excerpt(item.text, mid)
        candidate = _RenderedEntry(
            order=item.order,
            msg_id=item.msg_id,
            date_str=item.date_str,
            header=item.header,
            line=_format_transcript_line(item.header, candidate_text, has_media=item.has_media),
            text=candidate_text,
            has_media=item.has_media,
            excerpted=True,
            entry=item.entry,
        )
        if len(_assemble_chronological([*selected, candidate])) <= max_chars:
            best = candidate
            low = mid + 1
        else:
            high = mid - 1
    return best


def _fit_extreme_trigger(item: _RenderedEntry, *, max_chars: int) -> _RenderedEntry:
    """Explicitly truncate an extreme trigger message with an omission marker."""
    total_chars = len(item.text)

    def _make(keep: int) -> _RenderedEntry:
        omitted = max(1, total_chars - keep)
        marker = f" [... truncated {omitted} chars of {total_chars}-char message ...] "
        if keep <= 0:
            body = marker.strip()
        elif keep == 1:
            body = f"{item.text[:1]}{marker.rstrip()}"
        else:
            head = keep * 3 // 5
            tail = keep - head
            body = (
                f"{item.text[:head]}{marker}{item.text[-tail:]}"
                if tail > 0
                else f"{item.text[:head]}{marker.rstrip()}"
            )
        return _RenderedEntry(
            order=item.order,
            msg_id=item.msg_id,
            date_str=item.date_str,
            header=item.header,
            line=_format_transcript_line(item.header, body, has_media=item.has_media),
            text=body,
            has_media=item.has_media,
            excerpted=True,
            entry=item.entry,
        )

    low, high = 0, total_chars - 1
    best = _make(0)
    while low <= high:
        mid = (low + high) // 2
        candidate = _make(mid)
        if len(_assemble_chronological([candidate])) <= max_chars:
            best = candidate
            low = mid + 1
        else:
            high = mid - 1
    return best


def render_conversation_transcript(
    scoped_entries: Sequence[dict[str, Any]],
    trigger_entry: dict[str, Any],
    *,
    ancestors: Sequence[dict[str, Any]] = (),
    unavailable_reply_ids: set[str] | frozenset[str] = frozenset(),
    max_recent_messages: int | None = None,
    max_chars: int | None = None,
    historical_max_chars: int | None = None,
) -> ConversationTranscriptStats:
    """Build one chronological <conversation> transcript prioritizing trigger, ancestors, then newest."""
    runtime = get_settings().runtime
    window_limit = (
        runtime.context_prompt_messages if max_recent_messages is None else max(1, max_recent_messages)
    )
    budget = runtime.context_prompt_max_chars if max_chars is None else max(1, max_chars)
    hist_cap = runtime.context_message_chars if historical_max_chars is None else max(1, historical_max_chars)

    trigger_id = str(trigger_entry["msg_id"])
    trigger_original_text = str(trigger_entry.get("text") or "")
    trigger_original_chars = len(trigger_original_text)

    # Full scoped lookup table (all retained messages + ancestors + trigger) for ID-only reply name resolution.
    all_by_id: dict[str, dict[str, Any]] = {}
    for entry in scoped_entries:
        if entry.get("msg_id") is not None:
            all_by_id[str(entry["msg_id"])] = entry
    for anc in ancestors:
        if anc.get("msg_id") is not None:
            all_by_id.setdefault(str(anc["msg_id"]), anc)
    all_by_id[trigger_id] = trigger_entry

    speaker_names: dict[str, str] = {}
    for entry in all_by_id.values():
        uid = entry.get("user_id")
        if uid not in (None, ""):
            speaker_names[compact_user_id(uid)] = sanitize_display_name(
                str(entry.get("user_name") or ""),
                is_bot=bool(entry.get("is_bot")),
            )

    # Deduplicated sliding window of up to `window_limit` recent messages, always including trigger.
    recent_map: dict[str, dict[str, Any]] = {}
    for entry in scoped_entries:
        if entry.get("msg_id") is not None:
            recent_map[str(entry["msg_id"])] = entry
    recent_map[trigger_id] = trigger_entry

    recent_sorted = sorted(recent_map.values(), key=_chronological_sort_key)
    if len(recent_sorted) > window_limit:
        window = recent_sorted[-window_limit:]
        if not any(str(e["msg_id"]) == trigger_id for e in window):
            others = [e for e in recent_sorted if str(e["msg_id"]) != trigger_id]
            window = sorted([*others[-(window_limit - 1) :], trigger_entry], key=_chronological_sort_key)
    else:
        window = recent_sorted

    window_ids = {str(e["msg_id"]) for e in window}
    missing_ancestors: list[dict[str, Any]] = []
    seen_anc: set[str] = set()
    for anc in ancestors:
        anc_id = str(anc["msg_id"])
        if anc_id == trigger_id or anc_id in window_ids or anc_id in seen_anc:
            continue
        seen_anc.add(anc_id)
        missing_ancestors.append(anc)

    # Put ancestors (oldest-first) before window before stable-sorting chronologically.
    combined = [*reversed(missing_ancestors), *window]
    combined.sort(key=_chronological_sort_key)

    rendered_by_id: dict[str, _RenderedEntry] = {}
    for order, entry in enumerate(combined):
        mid = str(entry["msg_id"])
        is_trigger = mid == trigger_id
        raw_text = trigger_original_text if is_trigger else str(entry.get("text") or "")
        if not is_trigger and len(raw_text) > hist_cap:
            display_text = text_excerpt(raw_text, hist_cap)
            excerpted = True
        else:
            display_text = raw_text
            excerpted = False
        has_media = bool(entry.get("media_types"))
        date_str, header = _format_transcript_header(
            entry,
            all_by_id=all_by_id,
            speaker_names=speaker_names,
            unavailable_reply_ids=unavailable_reply_ids,
        )
        line = _format_transcript_line(header, display_text, has_media=has_media)
        rendered_by_id[mid] = _RenderedEntry(
            order=order,
            msg_id=mid,
            date_str=date_str,
            header=header,
            line=line,
            text=display_text,
            has_media=has_media,
            excerpted=excerpted,
            entry=entry,
        )

    # Tier 0: Trigger (full text prioritized; extreme input handled explicitly).
    trigger_item = rendered_by_id[trigger_id]
    trigger_truncated = False
    if len(_assemble_chronological([trigger_item])) <= budget:
        selected: list[_RenderedEntry] = [trigger_item]
    else:
        trigger_truncated = True
        selected = [_fit_extreme_trigger(trigger_item, max_chars=budget)]
    selected_ids = {trigger_id}

    # Tier 1 & 2: Direct parent first, then older ancestors (closest first).
    ancestor_priority_ids: list[str] = []
    for anc in ancestors:
        aid = str(anc["msg_id"])
        if aid != trigger_id and aid in rendered_by_id and aid not in ancestor_priority_ids:
            ancestor_priority_ids.append(aid)
    if not ancestor_priority_ids and trigger_entry.get("reply_to_id") is not None:
        direct_pid = str(trigger_entry["reply_to_id"])
        if direct_pid != trigger_id and direct_pid in rendered_by_id:
            ancestor_priority_ids.append(direct_pid)

    for aid in ancestor_priority_ids:
        cand = rendered_by_id[aid]
        if len(_assemble_chronological([*selected, cand])) <= budget:
            selected.append(cand)
            selected_ids.add(aid)
        else:
            fitted = _fit_excerpt_line(cand, selected, max_chars=budget)
            if fitted is not None:
                selected.append(fitted)
                selected_ids.add(aid)

    # Tier 3: Remaining recent window messages, newest first (contiguous suffix).
    for entry in reversed(window):
        mid = str(entry["msg_id"])
        if mid in selected_ids:
            continue
        cand = rendered_by_id[mid]
        if len(_assemble_chronological([*selected, cand])) <= budget:
            selected.append(cand)
            selected_ids.add(mid)
        else:
            break

    rendered = _assemble_chronological(selected)
    missing_anc_ids = {str(anc["msg_id"]) for anc in missing_ancestors}
    ancestors_added = len(selected_ids & missing_anc_ids)
    excerpted_messages = sum(1 for item in selected if item.excerpted)

    # Collect unique participants appearing in the rendered transcript (trigger first, then newest).
    participants: list[dict[str, Any]] = []
    seen_uids: set[str] = set()
    for item in [trigger_item, *sorted(selected, key=lambda x: x.order, reverse=True)]:
        ent = item.entry
        if ent.get("is_bot") or ent.get("user_id") in (None, ""):
            continue
        uid = compact_user_id(ent["user_id"])
        if uid in seen_uids:
            continue
        seen_uids.add(uid)
        display_name, username = split_legacy_user_name(
            str(ent.get("user_name") or ""),
            str(ent.get("username") or ""),
        )
        participants.append(
            {
                "user_id": uid,
                "user_name": display_name,
                "username": username if username and username != uid else "",
            }
        )

    return ConversationTranscriptStats(
        rendered=rendered,
        included_ids=selected_ids,
        included_messages=len(selected),
        scoped_messages=len(scoped_entries),
        ancestors_added=ancestors_added,
        excerpted_messages=excerpted_messages,
        trigger_truncated=trigger_truncated,
        trigger_original_chars=trigger_original_chars,
        chars=len(rendered),
        participants=tuple(participants),
    )


def _history_header(message: dict[str, Any], speaker_names: dict[str, str] | None = None) -> str:
    try:
        time_string = datetime.fromtimestamp(message["timestamp"]).strftime("%H:%M:%S")
    except (OSError, OverflowError, TypeError, ValueError):
        time_string = "?"
    display_name, username = split_legacy_user_name(
        str(message.get("user_name") or ""),
        str(message.get("username") or ""),
    )
    if message.get("is_bot"):
        name = "you"
    else:
        name = " ".join(display_name.split())[:80]
        if username and username != compact_user_id(message["user_id"]):
            name = f"{name} (@{username})"
    uid = compact_user_id(message["user_id"])
    fields = [time_string, f"(id:{message['msg_id']})", f"{name} [u:{uid}]"]
    if message["reply_to_id"] is not None:
        fields.append(f"reply:{message['reply_to_id']}")
    if message.get("reply_to_user_id") is not None:
        reply_uid = compact_user_id(message["reply_to_user_id"])
        reply_name = speaker_names.get(reply_uid) if speaker_names else None
        if reply_name:
            fields.append(f"to {reply_name} [u:{reply_uid}]")
        else:
            fields.append(f"to:u:{reply_uid}")
    if mentions := message.get("mentioned_users"):
        fields.append(f"mentions:{','.join(compact_user_id(item) for item in mentions[:8])}")
    if media := message["media_types"]:
        fields.append(f"[{', '.join(media)}]")
    return " ".join(fields)


def _history_line(header: str, text: str, limit: int) -> str:
    return f"{header} {json.dumps(text_excerpt(text, limit), ensure_ascii=False)}" if text else header


def get_recent_context_with_stats(
    platform: str,
    chat_id: int | str,
    current_msg_id: int | str | None = None,
    *,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
    max_chars: int = 12_000,
    max_messages: int | None = None,
    reference_timestamp: float | None = None,
    max_gap_seconds: float | None = None,
    max_age_seconds: float | None = None,
) -> RecentContextStats:
    """Legacy chronological history renderer (replaced by render_conversation_transcript in handler)."""
    store = _get_store()
    runtime = get_settings().runtime
    chat_key = _get_chat_key(platform, chat_id, coordination_scope, thread_id=thread_id)
    messages = store.load_messages(chat_key)
    buffered_count = len(messages)

    effective_max_gap = runtime.context_ttl_seconds if max_gap_seconds is None else max_gap_seconds
    effective_max_age = runtime.context_retention_seconds if max_age_seconds is None else max_age_seconds

    effective_ref_ts: float | None = None
    if reference_timestamp is not None and reference_timestamp > 0:
        effective_ref_ts = float(reference_timestamp)
    elif current_msg_id is not None:
        current_id_str = str(current_msg_id)
        for entry in reversed(messages):
            if str(entry.get("msg_id")) == current_id_str:
                ts = _entry_timestamp(entry)
                if ts > 0:
                    effective_ref_ts = ts
                break

    eligible_reversed: list[dict[str, Any]] = []
    seen = {str(current_msg_id)} if current_msg_id is not None else set()
    gap_anchor_ts: float | None = effective_ref_ts
    for message in reversed(messages):
        if max_messages is not None and len(eligible_reversed) >= max_messages:
            break
        message_id = str(message["msg_id"])
        if message_id in seen:
            continue
        seen.add(message_id)

        msg_ts = _entry_timestamp(message)
        if _is_expired_relative(msg_ts, effective_ref_ts, effective_max_age):
            break
        if msg_ts > 0 and effective_max_gap > 0:
            if effective_ref_ts is not None and msg_ts > effective_ref_ts:
                pass
            elif gap_anchor_ts is not None:
                if (gap_anchor_ts - msg_ts) > effective_max_gap:
                    break
                gap_anchor_ts = min(gap_anchor_ts, msg_ts)
            else:
                gap_anchor_ts = msg_ts

        eligible_reversed.append(message)

    eligible = list(reversed(eligible_reversed))
    if not eligible:
        return RecentContextStats(
            rendered="",
            complete_ids=set(),
            included_messages=0,
            buffered_messages=buffered_count,
            excerpted_messages=0,
            chars=0,
        )

    speaker_names = {
        compact_user_id(entry["user_id"]): (
            "you" if entry.get("is_bot") else " ".join(entry["user_name"].split())[:80]
        )
        for entry in messages
        if entry.get("user_id") is not None
    }

    line_budget = (
        max(1, (max_chars - max_messages) // max(1, max_messages)) if max_messages is not None else None
    )
    formatted: list[tuple[str, str, bool]] = []
    for message in eligible:
        msg_id = str(message["msg_id"])
        header = _history_header(message, speaker_names)
        text = message["text"]
        limit = _LEGACY_HISTORY_MESSAGE_MAX_CHARS
        line = _history_line(header, text, limit)
        if line_budget is not None and len(line) > line_budget:
            avail = max(1, line_budget - len(header) - 3)
            limit = min(len(text), avail)
            line = _history_line(header, text, limit)
            while len(line) > line_budget and limit > 1:
                limit = max(1, limit * avail // max(1, len(line) - len(header) - 3) - 1)
                line = _history_line(header, text, limit)
        formatted.append((msg_id, line, len(text) <= limit))

    chosen_reversed: list[tuple[str, str, bool]] = []
    remaining = max_chars
    for item in reversed(formatted):
        cost = len(item[1]) + (1 if chosen_reversed else 0)
        if cost > remaining:
            break
        chosen_reversed.append(item)
        remaining -= cost
    chosen = list(reversed(chosen_reversed))

    if max_messages is None and chosen:
        start_id = store.get_render_start_id(chat_key)
        start_idx = next((idx for idx, (mid, _, _) in enumerate(chosen) if mid == start_id), None)
        if start_idx is not None:
            chosen = chosen[start_idx:]
        else:
            rolled = len(chosen) < len(formatted) or buffered_count >= store.messages_per_chat
            if rolled and len(chosen) > 1:
                stride = max(1, min(15, store.messages_per_chat // 3))
                if start_id is not None and stride < len(chosen):
                    chosen = chosen[stride:]
            store.set_render_start_id(chat_key, chosen[0][0])

    rendered = "\n".join(line for _, line, _ in chosen)
    complete_ids = {mid for mid, _, is_complete in chosen if is_complete}
    return RecentContextStats(
        rendered=rendered,
        complete_ids=complete_ids,
        included_messages=len(chosen),
        buffered_messages=buffered_count,
        excerpted_messages=len(chosen) - len(complete_ids),
        chars=len(rendered),
    )


def get_recent_context(
    platform: str,
    chat_id: int | str,
    current_msg_id: int | str | None = None,
    *,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
    max_chars: int = 12_000,
    max_messages: int | None = None,
    reference_timestamp: float | None = None,
    max_gap_seconds: float | None = None,
    max_age_seconds: float | None = None,
) -> tuple[str, set[str]]:
    stats = get_recent_context_with_stats(
        platform,
        chat_id,
        current_msg_id,
        coordination_scope=coordination_scope,
        thread_id=thread_id,
        max_chars=max_chars,
        max_messages=max_messages,
        reference_timestamp=reference_timestamp,
        max_gap_seconds=max_gap_seconds,
        max_age_seconds=max_age_seconds,
    )
    return stats.rendered, stats.complete_ids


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
    display_name, username = split_legacy_user_name(
        str(entry.get("user_name") or ""),
        str(entry.get("username") or ""),
    )
    sender = f"{display_name} (@{username})" if username else display_name
    ts = _entry_timestamp(entry)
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
    """Return the retained text for one message from this chat (and topic/thread) without a platform fetch."""
    messages = scoped_chat_messages(
        msg.platform,
        msg.chat.id,
        coordination_scope=coordination_scope,
        thread_id=msg.chat.thread_id,
    )
    for entry in reversed(messages):
        if str(entry["msg_id"]) == message_id:
            return [_history_match(entry, entry["text"])]
    return []
