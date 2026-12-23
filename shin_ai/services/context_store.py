"""Bounded, credential-scoped SQLite WAL persistence for recent chat context."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from shin_ai.settings import get_settings
from shin_ai.utils.logger_config import logger

_SQLITE_TIMEOUT_SECONDS = 5.0
_SQLITE_BUSY_TIMEOUT_MS = 5_000
_CLEANUP_INTERVAL_SECONDS = 60.0

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chat_context_chats (
    storage_key TEXT PRIMARY KEY,
    platform TEXT NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chat_context_chats_updated
    ON chat_context_chats(updated_at DESC);

CREATE TABLE IF NOT EXISTS chat_context_messages (
    storage_key TEXT NOT NULL,
    msg_id TEXT NOT NULL,
    numeric_id INTEGER,
    timestamp REAL NOT NULL,
    recorded_at REAL NOT NULL,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (storage_key, msg_id)
);
CREATE INDEX IF NOT EXISTS idx_chat_context_messages_order
    ON chat_context_messages(storage_key, timestamp DESC, recorded_at DESC);
"""


def _numeric_message_id(platform: str, msg_id: Any) -> int | None:
    if platform == "whatsapp" or isinstance(msg_id, bool):
        return None
    if isinstance(msg_id, int):
        return msg_id
    if isinstance(msg_id, str) and msg_id.isdigit():
        return int(msg_id)
    return None


def _sanitize_entry(entry: dict[str, Any], *, max_text_chars: int) -> dict[str, Any] | None:
    """Keep only JSON-safe metadata fields — never raw platform objects or media bytes."""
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

    media_types = [
        str(label) for label in (entry.get("media_types") or ()) if isinstance(label, str) and label
    ]
    mentioned_users = [
        str(item)
        for item in (entry.get("mentioned_users") or ())
        if isinstance(item, (str, int)) and not isinstance(item, bool) and str(item)
    ]

    raw_ts = entry.get("timestamp")
    try:
        timestamp = float(raw_ts) if raw_ts is not None else time.time()
    except (TypeError, ValueError):
        timestamp = time.time()

    payload: dict[str, Any] = {
        "platform": platform,
        "msg_id": safe_msg_id,
        "user_id": safe_user_id,
        "user_name": str(entry.get("user_name") or ""),
        "text": text,
        "media_types": media_types,
        "reply_to_id": safe_reply_to_id,
        "reply_to_user_id": safe_reply_to_user_id,
        "mentioned_users": mentioned_users,
        "timestamp": timestamp,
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


def _storage_key(platform: str, chat_key: str) -> str:
    return f"{platform}|{chat_key}"


@dataclass(slots=True)
class _PendingChat:
    platform: str
    items: OrderedDict[str, tuple[dict[str, Any], bool, float]] = field(default_factory=OrderedDict)
    replace_range: tuple[int | None, int] | None = None


class ChatContextStore:
    """Single-writer SQLite WAL store for bounded, credential-scoped recent chat messages."""

    def __init__(
        self,
        database_path: Path | str,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.database_path = Path(database_path)
        self._clock = clock
        # The worker exclusively owns SQLite. Ingress only shares the pending queue.
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="shinai-context-store",
        )
        self._connection: sqlite3.Connection | None = None
        self._closed = False
        self._pending: OrderedDict[str, _PendingChat] = OrderedDict()
        self._pending_limits: tuple[int, int, float] = (2_000, 50, 604_800.0)
        self._flush_scheduled = False
        self._last_global_prune = 0.0

    def _ensure_connection(self) -> sqlite3.Connection:
        if self._connection is None:
            self.database_path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(
                self.database_path,
                timeout=_SQLITE_TIMEOUT_SECONDS,
                isolation_level=None,
            )
            try:
                connection.execute(f"PRAGMA busy_timeout={_SQLITE_BUSY_TIMEOUT_MS}")
                connection.execute("PRAGMA journal_mode=WAL")
                connection.execute("PRAGMA synchronous=NORMAL")
                connection.executescript(_SCHEMA)
            except BaseException:
                connection.close()
                raise
            self._connection = connection
        return self._connection

    def submit_upsert(
        self,
        *,
        platform: str,
        chat_key: str,
        entries: Sequence[dict[str, Any]],
        overwrite: bool,
        max_chats: int,
        messages_per_chat: int,
        max_text_chars: int,
        retention_seconds: float,
        replace_range: tuple[int | None, int] | None = None,
    ) -> None:
        """Queue safe metadata entries for background SQLite persistence without blocking."""
        if self._closed or (not entries and replace_range is None):
            return
        sanitized: list[dict[str, Any]] = []
        for raw in entries:
            clean = _sanitize_entry(raw, max_text_chars=max_text_chars)
            if clean is not None:
                sanitized.append(clean)
        if not sanitized and replace_range is None:
            return

        key = _storage_key(platform, chat_key)
        now = self._clock()
        should_schedule = False
        with self._lock:
            if self._closed:
                return
            self._pending_limits = (max_chats, messages_per_chat, retention_seconds)
            pending = self._pending.setdefault(key, _PendingChat(platform))
            self._pending.move_to_end(key)
            items = pending.items
            if replace_range is not None:
                # A complete platform page supersedes only the interval it covers.
                lower, upper = replace_range
                pending.replace_range = replace_range
                for mid in list(items):
                    number = _numeric_message_id(platform, mid)
                    if number is not None and number < upper and (lower is None or number >= lower):
                        del items[mid]

            for payload in sanitized:
                msg_id = str(payload["msg_id"])
                prev = items.get(msg_id)
                if prev is not None and prev[1] and not overwrite:
                    # Keep queued live entry rather than letting a backfill overwrite it.
                    continue
                items[msg_id] = (payload, overwrite or bool(prev and prev[1]), now)
                items.move_to_end(msg_id)

            if len(items) > messages_per_chat:
                # A backfill can arrive after live messages. Match SQLite's retention order.
                def order(mid: str):
                    payload, _, recorded_at = items[mid]
                    numeric_id = _numeric_message_id(platform, mid)
                    return numeric_id is not None, numeric_id, payload["timestamp"], recorded_at

                for mid in sorted(items, key=order)[:-messages_per_chat]:
                    del items[mid]
            while len(self._pending) > max_chats:
                self._pending.popitem(last=False)

            if not self._flush_scheduled:
                self._flush_scheduled = True
                should_schedule = True

        if should_schedule:
            try:
                self._executor.submit(self._flush_pending_safe)
            except RuntimeError:
                with self._lock:
                    self._flush_scheduled = False

    def _take_pending_batch(self) -> tuple[OrderedDict[str, _PendingChat], tuple[int, int, float]]:
        with self._lock:
            pending, self._pending = self._pending, OrderedDict()
            self._flush_scheduled = False
            return pending, self._pending_limits

    def _flush_pending_sync(self) -> None:
        # Newly arriving messages schedule their own batch behind any queued reads.
        batch, (max_chats, messages_per_chat, retention_seconds) = self._take_pending_batch()
        if batch:
            self._write_batch_sync(
                batch,
                max_chats=max_chats,
                messages_per_chat=messages_per_chat,
                retention_seconds=retention_seconds,
            )

    def _flush_pending_safe(self) -> None:
        try:
            self._flush_pending_sync()
        except (OSError, sqlite3.Error):
            logger.warning(
                "Could not persist recent chat context",
                exc_info=True,
                extra={"event_name": "context_store.write_failed"},
            )

    def _write_batch_sync(
        self,
        batch: OrderedDict[str, _PendingChat],
        *,
        max_chats: int,
        messages_per_chat: int,
        retention_seconds: float,
    ) -> None:
        connection = self._ensure_connection()
        now = self._clock()
        cutoff = now - retention_seconds
        connection.execute("BEGIN IMMEDIATE")
        try:
            for key, pending in batch.items():
                if pending.replace_range is not None:
                    lower, upper = pending.replace_range
                    connection.execute(
                        """DELETE FROM chat_context_messages
                           WHERE storage_key = ? AND numeric_id < ?
                           AND (? IS NULL OR numeric_id >= ?)""",
                        (key, upper, lower, lower),
                    )
                if not pending.items:
                    continue
                platform = pending.platform
                items = pending.items.values()
                latest_recorded = max(recorded_at for _, _, recorded_at in items)
                connection.execute(
                    """
                    INSERT INTO chat_context_chats (storage_key, platform, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(storage_key) DO UPDATE SET
                        updated_at = MAX(chat_context_chats.updated_at, excluded.updated_at)
                    """,
                    (key, platform, latest_recorded),
                )
                overwrite_rows = []
                ignore_rows = []
                for payload, overwrite, recorded_at in items:
                    row = (
                        key,
                        str(payload["msg_id"]),
                        _numeric_message_id(platform, payload["msg_id"]),
                        float(payload["timestamp"]),
                        recorded_at,
                        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                    )
                    if overwrite:
                        overwrite_rows.append(row)
                    else:
                        ignore_rows.append(row)
                if overwrite_rows:
                    connection.executemany(
                        """
                        INSERT INTO chat_context_messages (
                            storage_key, msg_id, numeric_id, timestamp, recorded_at, payload_json
                        )
                        VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT(storage_key, msg_id) DO UPDATE SET
                            numeric_id = excluded.numeric_id,
                            timestamp = excluded.timestamp,
                            recorded_at = excluded.recorded_at,
                            payload_json = excluded.payload_json
                        """,
                        overwrite_rows,
                    )
                if ignore_rows:
                    connection.executemany(
                        """
                        INSERT INTO chat_context_messages (
                            storage_key, msg_id, numeric_id, timestamp, recorded_at, payload_json
                        )
                        VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT(storage_key, msg_id) DO NOTHING
                        """,
                        ignore_rows,
                    )
                connection.execute(
                    """
                    DELETE FROM chat_context_messages
                    WHERE storage_key = ?
                      AND (
                          recorded_at < ?
                          OR msg_id IN (
                              SELECT msg_id FROM chat_context_messages
                              WHERE storage_key = ?
                              ORDER BY
                                  CASE WHEN numeric_id IS NOT NULL THEN 0 ELSE 1 END ASC,
                                  numeric_id DESC,
                                  timestamp DESC,
                                  recorded_at DESC, rowid DESC
                              LIMIT -1 OFFSET ?
                          )
                      )
                    """,
                    (key, cutoff, key, messages_per_chat),
                )

            should_prune_global = (now - self._last_global_prune) >= _CLEANUP_INTERVAL_SECONDS or len(
                batch
            ) >= 16
            if should_prune_global:
                self._prune_global_in_tx(connection, max_chats=max_chats, cutoff=cutoff)
                self._last_global_prune = now
            else:
                # Still enforce max_chats cap tightly when chats grow beyond limit.
                chat_count = connection.execute("SELECT COUNT(*) FROM chat_context_chats").fetchone()[0]
                if chat_count > max_chats:
                    self._prune_global_in_tx(connection, max_chats=max_chats, cutoff=cutoff)
                    self._last_global_prune = now
            connection.execute("COMMIT")
        except BaseException:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise

    @staticmethod
    def _prune_global_in_tx(connection: sqlite3.Connection, *, max_chats: int, cutoff: float) -> None:
        connection.execute("DELETE FROM chat_context_messages WHERE recorded_at < ?", (cutoff,))
        connection.execute("DELETE FROM chat_context_chats WHERE updated_at < ?", (cutoff,))
        connection.execute(
            """
            DELETE FROM chat_context_chats
            WHERE storage_key IN (
                SELECT storage_key FROM chat_context_chats
                ORDER BY updated_at DESC
                LIMIT -1 OFFSET ?
            )
            """,
            (max_chats,),
        )
        connection.execute(
            """
            DELETE FROM chat_context_messages
            WHERE storage_key NOT IN (SELECT storage_key FROM chat_context_chats)
            """
        )

    def _load_chat_sync(
        self,
        platform: str,
        chat_key: str,
        *,
        limit: int,
        retention_seconds: float,
    ) -> list[dict[str, Any]]:
        self._flush_pending_sync()
        if self._closed:
            return []
        connection = self._ensure_connection()
        cutoff = self._clock() - retention_seconds
        key = _storage_key(platform, chat_key)
        rows = connection.execute(
            """
            SELECT payload_json
            FROM chat_context_messages
            WHERE storage_key = ? AND recorded_at >= ?
            ORDER BY
                CASE WHEN numeric_id IS NOT NULL THEN 0 ELSE 1 END ASC,
                numeric_id DESC,
                timestamp DESC,
                recorded_at DESC, rowid DESC
            LIMIT ?
            """,
            (key, cutoff, limit),
        ).fetchall()
        entries = [
            entry
            for (payload_json,) in reversed(rows)
            if (entry := _deserialize_entry(payload_json)) is not None
        ]
        return entries

    async def load_chat(
        self,
        platform: str,
        chat_key: str,
        *,
        limit: int,
        retention_seconds: float,
    ) -> list[dict[str, Any]]:
        if self._closed:
            return []
        try:
            future = self._executor.submit(
                self._load_chat_sync,
                platform,
                chat_key,
                limit=limit,
                retention_seconds=retention_seconds,
            )
        except RuntimeError:
            return []
        return await asyncio.wrap_future(future)

    def flush_sync(self) -> None:
        if self._closed:
            return
        try:
            self._executor.submit(self._flush_pending_sync).result()
        except RuntimeError:
            return

    async def flush(self) -> None:
        if self._closed:
            return
        try:
            future = self._executor.submit(self._flush_pending_sync)
        except RuntimeError:
            return
        await asyncio.wrap_future(future)

    def _close_sync_on_worker(self) -> None:
        try:
            self._flush_pending_safe()
        finally:
            if self._connection is not None:
                self._connection.close()
                self._connection = None

    def close_sync(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        try:
            self._executor.submit(self._close_sync_on_worker).result()
        finally:
            self._executor.shutdown(wait=True, cancel_futures=False)


_store: ChatContextStore | None = None
_store_path: Path | None = None
_store_lock = threading.Lock()


def _get_store(database_path: Path) -> ChatContextStore:
    global _store, _store_path
    resolved = database_path.resolve()
    stale: ChatContextStore | None = None
    with _store_lock:
        if _store is not None and _store_path == resolved and not _store._closed:
            return _store
        stale = _store
        _store = ChatContextStore(resolved)
        _store_path = resolved
        active = _store
    if stale is not None:
        stale.close_sync()
    return active


def persist_chat_entries(
    *,
    platform: str,
    chat_key: str,
    entries: Sequence[dict[str, Any]],
    overwrite: bool,
    replace_range: tuple[int | None, int] | None = None,
) -> None:
    """Persist context entries asynchronously off the event loop when enabled."""
    runtime = get_settings().runtime
    database_path = runtime.context_database_path
    if database_path is None or (not entries and replace_range is None):
        return
    try:
        store = _get_store(database_path)
        store.submit_upsert(
            platform=platform,
            chat_key=chat_key,
            entries=entries,
            overwrite=overwrite,
            replace_range=replace_range,
            max_chats=runtime.context_max_chats,
            messages_per_chat=runtime.context_messages_per_chat,
            max_text_chars=runtime.context_message_chars,
            retention_seconds=runtime.context_retention_seconds,
        )
    except (OSError, sqlite3.Error):
        logger.warning(
            "Could not schedule chat context persistence",
            exc_info=True,
            extra={"event_name": "context_store.write_failed"},
        )


async def load_persisted_chat_entries(platform: str, chat_key: str) -> list[dict[str, Any]]:
    """Load persisted context entries for one scoped chat off the event loop."""
    runtime = get_settings().runtime
    database_path = runtime.context_database_path
    if database_path is None:
        return []
    try:
        store = _get_store(database_path)
        return await store.load_chat(
            platform,
            chat_key,
            limit=runtime.context_messages_per_chat,
            retention_seconds=runtime.context_retention_seconds,
        )
    except (OSError, sqlite3.Error):
        logger.warning(
            "Could not load persisted chat context",
            exc_info=True,
            extra={"event_name": "context_store.read_failed"},
        )
        raise


async def flush_chat_context_store() -> None:
    """Flush queued writes to SQLite (primarily for deterministic tests/shutdown)."""
    with _store_lock:
        current = _store
    if current is not None and not current._closed:
        await current.flush()


def close_chat_context_store_sync() -> None:
    """Synchronously flush and close the active chat context store."""
    global _store, _store_path
    with _store_lock:
        current = _store
        _store = None
        _store_path = None
    if current is not None:
        current.close_sync()


async def close_chat_context_store() -> None:
    """Flush and close the active chat context store on shutdown."""
    await asyncio.to_thread(close_chat_context_store_sync)
