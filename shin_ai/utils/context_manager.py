"""Bounded, credential-scoped SQLite WAL store for recent conversation context."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from shin_ai.platforms.models import UnifiedMessage, UnifiedUser
from shin_ai.settings import get_settings
from shin_ai.utils.chat_identity import (
    chat_scope_key,
    normalize_chat_id,
    normalize_thread_id,
)
from shin_ai.utils.logger_config import logger

RECENT_CONTEXT_MAX_CHARS = 12_000
_HISTORY_MESSAGE_MAX_CHARS = 800
_SQLITE_TIMEOUT_SECONDS = 5.0
_SQLITE_BUSY_TIMEOUT_MS = 5_000
_GLOBAL_PRUNE_INTERVAL_SECONDS = 60.0

_IMAGE_DOCUMENT_MIME_TYPES = frozenset({"image/jpeg", "image/png", "image/webp"})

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
"""


@dataclass(frozen=True, slots=True)
class RecentContextStats:
    rendered: str
    complete_ids: set[str]
    included_messages: int
    buffered_messages: int
    excerpted_messages: int
    chars: int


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
    entry: dict[str, Any], *, max_text_chars: int, fallback_ts: float
) -> dict[str, Any] | None:
    """Keep only JSON-safe metadata fields, never raw platform objects or media bytes."""
    msg_id = entry.get("msg_id")
    if msg_id is None or isinstance(msg_id, bool):
        return None
    safe_msg_id: int | str = msg_id if isinstance(msg_id, (int, str)) else str(msg_id)

    text = entry.get("text")
    if not isinstance(text, str):
        text = ""
    elif len(text) > max_text_chars:
        text = text[:max_text_chars]

    platform = str(entry.get("platform") or "")
    user_id = entry.get("user_id")
    safe_user_id: int | str = (
        user_id
        if isinstance(user_id, (int, str)) and not isinstance(user_id, bool)
        else str(user_id or "")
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
        "user_name": str(entry.get("user_name") or ""),
        "text": text,
        "media_types": media_types,
        "reply_to_id": safe_reply_to_id,
        "reply_to_user_id": safe_reply_to_user_id,
        "mentioned_users": mentioned,
        "timestamp": ts,
    }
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


class ChatHistoryStore:
    """Single SQLite WAL (or :memory:) store for bounded recent chat messages."""

    def __init__(
        self,
        database_path: Path | str | None,
        *,
        max_chats: int,
        messages_per_chat: int,
        max_text_chars: int = 4_000,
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
        self._connection: sqlite3.Connection | None = None
        self._closed = False
        self._last_global_prune = 0.0
        self._writes_since_prune = 0
        self._hydrated_chats: OrderedDict[str, bool] = OrderedDict()
        self._render_start_ids: OrderedDict[str, str] = OrderedDict()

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
        except BaseException:
            conn.close()
            raise
        self._connection = conn
        return conn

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
                self._writes_since_prune += 1
                if (
                    (now - self._last_global_prune) >= _GLOBAL_PRUNE_INTERVAL_SECONDS
                    or self._writes_since_prune >= 32
                    or conn.execute("SELECT COUNT(*) FROM chat_history_chats").fetchone()[0] > self.max_chats
                ):
                    self._prune_global_locked(conn, cutoff=cutoff)
                    self._last_global_prune = now
                    self._writes_since_prune = 0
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
        """Return retained messages for one scoped chat in chronological order."""
        row_limit = self.messages_per_chat if limit is None else max(0, limit)
        if row_limit == 0:
            return []
        effective_age = self.retention_seconds if max_age_seconds is None else max_age_seconds
        with self._lock:
            if self._closed:
                return []
            conn = self._connect_locked()
            rows = conn.execute(
                """
                SELECT payload_json
                FROM chat_history_messages
                WHERE chat_key = ?
                ORDER BY
                    CASE WHEN numeric_id IS NOT NULL THEN 0 ELSE 1 END ASC,
                    numeric_id DESC,
                    timestamp DESC,
                    rowid DESC
                LIMIT ?
                """,
                (chat_key, row_limit),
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
            self._closed = True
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
                        labels.append(f"{' '.join(name.split())[:80]} [u:{uid}]")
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


def _build_message_entry(msg: UnifiedMessage) -> dict[str, Any] | None:
    if not msg.chat or not msg.from_user:
        return None

    compact_uid = compact_user_id(msg.from_user.id)
    user_name = msg.from_user.full_name or msg.from_user.first_name
    if msg.from_user.username and msg.from_user.username.lstrip("@") != compact_uid:
        user_name += f" (@{msg.from_user.username})"

    is_image_doc = bool(
        msg.document and (msg.document.mime_type or "").lower() in _IMAGE_DOCUMENT_MIME_TYPES
    )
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

    entry: dict[str, Any] = {
        "platform": msg.platform,
        "msg_id": msg.id,
        "user_id": msg.from_user.id,
        "user_name": user_name,
        "text": msg.text or msg.caption or "",
        "media_types": media_types,
        "reply_to_id": parent_id,
        "reply_to_user_id": parent_author.id if parent_author else None,
        "mentioned_users": mentioned_users(msg),
        "timestamp": msg.date or time.time(),
    }
    if msg.from_user.is_self:
        entry["is_bot"] = True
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

    compact_uid = compact_user_id(bot_user.id)
    user_name = bot_user.full_name or bot_user.first_name or "Bot"
    if bot_user.username and bot_user.username.lstrip("@") != compact_uid:
        user_name += f" (@{bot_user.username})"
    chat_key = _get_chat_key(platform, chat_id, coordination_scope, thread_id=thread_id)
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
    try:
        _get_store().upsert(chat_key, (entry,), overwrite=True)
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


def is_chat_history_hydrated(
    platform: str,
    chat_id: int | str,
    *,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
) -> bool:
    return _get_store().is_hydrated(
        _get_chat_key(platform, chat_id, coordination_scope, thread_id=thread_id)
    )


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


def text_excerpt(text: str, limit: int) -> str:
    """Keep the opening and the end, with an explicit gap between them."""
    if len(text) <= limit:
        return text
    if limit <= 1:
        return "…" if limit == 1 else ""
    head = (limit - 1) * 3 // 5
    tail = limit - 1 - head
    return f"{text[:head]}…{text[-tail:]}"


def _history_header(message: dict[str, Any], speaker_names: dict[str, str] | None = None) -> str:
    try:
        time_string = datetime.fromtimestamp(message["timestamp"]).strftime("%H:%M:%S")
    except (OSError, OverflowError, TypeError, ValueError):
        time_string = "?"
    name = "you" if message.get("is_bot") else " ".join(message["user_name"].split())[:80]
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
    max_chars: int = RECENT_CONTEXT_MAX_CHARS,
    max_messages: int | None = None,
    reference_timestamp: float | None = None,
    max_gap_seconds: float | None = None,
    max_age_seconds: float | None = None,
) -> RecentContextStats:
    """Render chronological history with a flat per-message cap and chunked rollover."""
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

    # Walk backwards from newest to apply trigger exclusion, age limit, and silent-gap cutoff.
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

    # Format every eligible message with one stable cap so lines never mutate as they age.
    line_budget = (
        max(1, (max_chars - max_messages) // max(1, max_messages))
        if max_messages is not None
        else None
    )
    formatted: list[tuple[str, str, bool]] = []
    for message in eligible:
        msg_id = str(message["msg_id"])
        header = _history_header(message, speaker_names)
        text = message["text"]
        limit = _HISTORY_MESSAGE_MAX_CHARS
        line = _history_line(header, text, limit)
        if line_budget is not None and len(line) > line_budget:
            avail = max(1, line_budget - len(header) - 3)
            limit = min(len(text), avail)
            line = _history_line(header, text, limit)
            while len(line) > line_budget and limit > 1:
                limit = max(1, limit * avail // max(1, len(line) - len(header) - 3) - 1)
                line = _history_line(header, text, limit)
        formatted.append((msg_id, line, len(text) <= limit))

    # Keep the newest suffix that fits within max_chars.
    chosen_reversed: list[tuple[str, str, bool]] = []
    remaining = max_chars
    for item in reversed(formatted):
        cost = len(item[1]) + (1 if chosen_reversed else 0)
        if cost > remaining:
            break
        chosen_reversed.append(item)
        remaining -= cost
    chosen = list(reversed(chosen_reversed))

    # Chunked rollover: keep line 1 byte-identical across turns until it rolls off
    # the retained window or out of the char budget, then advance once by a stride.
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
    max_chars: int = RECENT_CONTEXT_MAX_CHARS,
    max_messages: int | None = None,
    reference_timestamp: float | None = None,
    max_gap_seconds: float | None = None,
    max_age_seconds: float | None = None,
) -> tuple[str, set[str]]:
    """Render chronological history and return the IDs whose text appears in full."""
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
        buffered_chat_messages(platform, chat_id, coordination_scope=coordination_scope, thread_id=thread_id)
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
    return {
        "message_id": str(entry["msg_id"]),
        "sender": entry["user_name"],
        "timestamp": datetime.fromtimestamp(entry["timestamp"]).astimezone().isoformat(),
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
    messages = buffered_chat_messages(
        msg.platform,
        msg.chat.id,
        coordination_scope=coordination_scope,
        thread_id=msg.chat.thread_id,
    )
    retention_seconds = get_settings().runtime.context_retention_seconds
    ref_ts = msg.date if msg.date > 0 else None
    query = query.casefold()
    sender_filter = sender.casefold() if sender else None
    seen = {str(msg.id)}
    results = []
    for entry in reversed(messages):
        if _is_expired_relative(_entry_timestamp(entry), ref_ts, retention_seconds):
            continue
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
            sender_text = f"{entry['user_name']} {compact_user_id(entry['user_id'])}".casefold()
            if sender_filter not in sender_text:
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
    messages = buffered_chat_messages(
        msg.platform,
        msg.chat.id,
        coordination_scope=coordination_scope,
        thread_id=msg.chat.thread_id,
    )
    retention_seconds = get_settings().runtime.context_retention_seconds
    ref_ts = msg.date if msg.date > 0 else None
    for entry in reversed(messages):
        if _is_expired_relative(_entry_timestamp(entry), ref_ts, retention_seconds):
            continue
        if str(entry["msg_id"]) == message_id:
            return [_history_match(entry, entry["text"])]
    return []
