"""Bounded SQLite records for local request inspection."""

import argparse
import asyncio
import json
import os
import sqlite3
import threading
import time
import uuid
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from shin_ai.settings import get_settings
from shin_ai.utils.logger_config import logger

MAX_LIST_RECORDS = 1_000
_SQLITE_TIMEOUT_SECONDS = 5.0
_SQLITE_BUSY_TIMEOUT_MS = 5_000

RequestStatus = Literal[
    "queued", "running", "delivered", "skipped", "failed", "rejected", "dropped", "cancelled"
]


@dataclass(frozen=True, slots=True)
class RequestTrace:
    request_id: str
    platform: str
    chat_id: str
    message_id: str
    attempt_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    started_at: float = field(default_factory=time.time)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY,
    attempt_id TEXT NOT NULL UNIQUE,
    request_id TEXT NOT NULL,
    platform TEXT NOT NULL,
    chat_id TEXT NOT NULL,
    message_id TEXT NOT NULL,
    pid INTEGER NOT NULL,
    started_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    status TEXT NOT NULL,
    reason TEXT
)
"""

_INDEX_SCHEMA = "CREATE INDEX IF NOT EXISTS request_start_order ON requests(started_at DESC, id DESC)"


class RequestTrackerStore:
    """Single-writer SQLite WAL store for bounded request lifecycle records."""

    def __init__(self, database_path: Path | str) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="shinai-request-tracker",
        )
        self._connection: sqlite3.Connection | None = None
        self._closed = False

    def _ensure_connection(self) -> sqlite3.Connection:
        if self._connection is None:
            connection = sqlite3.connect(
                self.database_path,
                timeout=_SQLITE_TIMEOUT_SECONDS,
                isolation_level=None,
            )
            try:
                connection.execute(f"PRAGMA busy_timeout={_SQLITE_BUSY_TIMEOUT_MS}")
                connection.execute("PRAGMA journal_mode=WAL")
                connection.execute("PRAGMA synchronous=NORMAL")
                connection.execute(_SCHEMA)
                connection.execute(_INDEX_SCHEMA)
            except BaseException:
                connection.close()
                raise
            self._connection = connection
        return self._connection

    def _record_sync(
        self,
        max_records: int,
        traces: tuple[RequestTrace, ...],
        status: RequestStatus,
        reason: str | None,
    ) -> None:
        with self._lock:
            if self._closed or not traces:
                return
            connection = self._ensure_connection()
            updated_at = time.time()
            connection.execute("BEGIN IMMEDIATE")
            try:
                connection.executemany(
                    """
                    INSERT INTO requests (attempt_id, request_id, platform, chat_id, message_id,
                                          pid, started_at, updated_at, status, reason)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(attempt_id) DO UPDATE SET
                        updated_at = excluded.updated_at, status = excluded.status, reason = excluded.reason
                    WHERE requests.status IN ('queued', 'running')
                      AND (requests.status != 'running' OR excluded.status != 'queued')
                    """,
                    (
                        (
                            trace.attempt_id,
                            trace.request_id,
                            trace.platform,
                            trace.chat_id,
                            trace.message_id,
                            os.getpid(),
                            trace.started_at,
                            updated_at,
                            status,
                            reason,
                        )
                        for trace in traces
                    ),
                )
                connection.execute(
                    """
                    DELETE FROM requests
                    WHERE id IN (SELECT id FROM requests ORDER BY started_at DESC, id DESC LIMIT -1 OFFSET ?)
                    """,
                    (max_records,),
                )
                connection.execute("COMMIT")
            except BaseException:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                raise

    async def record(
        self,
        max_records: int,
        traces: Sequence[RequestTrace],
        status: RequestStatus,
        reason: str | None,
    ) -> None:
        batch = tuple(traces)
        if not batch or self._closed:
            return
        try:
            future = self._executor.submit(self._record_sync, max_records, batch, status, reason)
        except RuntimeError:
            return
        await asyncio.wrap_future(future)

    def _close_sync(self) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None

    def close_sync(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        try:
            self._executor.submit(self._close_sync).result()
        finally:
            self._executor.shutdown(wait=True, cancel_futures=False)


_store: RequestTrackerStore | None = None
_store_path: Path | None = None
_store_lock = threading.Lock()


def _get_store(database_path: Path) -> RequestTrackerStore:
    global _store, _store_path
    resolved = database_path.resolve()
    stale: RequestTrackerStore | None = None
    with _store_lock:
        if _store is not None and _store_path == resolved and not _store._closed:
            return _store
        stale = _store
        _store = RequestTrackerStore(resolved)
        _store_path = resolved
        active = _store
    if stale is not None:
        stale.close_sync()
    return active


def close_request_tracker_store_sync() -> None:
    """Synchronously flush and close the active request tracker store."""
    global _store, _store_path
    with _store_lock:
        current = _store
        _store = None
        _store_path = None
    if current is not None:
        current.close_sync()


async def close_request_tracker_store() -> None:
    """Flush and close the active request tracker store on shutdown."""
    await asyncio.to_thread(close_request_tracker_store_sync)


async def track_request(trace: RequestTrace, status: RequestStatus, reason: str | None = None) -> None:
    await track_requests((trace,), status, reason)


async def track_requests(
    traces: Sequence[RequestTrace], status: RequestStatus, reason: str | None = None
) -> None:
    settings = get_settings().request_tracker
    if settings.database_path is None or not traces:
        return
    try:
        store = _get_store(settings.database_path)
        await store.record(settings.max_records, traces, status, reason)
    except (OSError, sqlite3.Error):
        logger.warning(
            "Could not update request tracker", exc_info=True, extra={"event_name": "tracker.failed"}
        )


def list_requests(database: Path, *, request_id: str | None = None, limit: int = 20) -> list[dict]:
    if not 1 <= limit <= MAX_LIST_RECORDS:
        raise ValueError(f"limit must be between 1 and {MAX_LIST_RECORDS}")
    if not database.exists():
        return []
    with closing(
        sqlite3.connect(
            f"{database.resolve().as_uri()}?mode=ro",
            uri=True,
            timeout=_SQLITE_TIMEOUT_SECONDS,
        )
    ) as connection:
        connection.execute(f"PRAGMA busy_timeout={_SQLITE_BUSY_TIMEOUT_MS}")
        connection.row_factory = sqlite3.Row
        if not connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'requests'"
        ).fetchone():
            return []
        rows = connection.execute(
            """
            SELECT request_id, platform, chat_id, message_id, pid, started_at, updated_at, status, reason
            FROM requests
            WHERE (? IS NULL OR request_id = ?)
            ORDER BY started_at DESC, id DESC
            LIMIT ?
            """,
            (request_id, request_id, limit),
        )
        return [dict(row) for row in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--database", type=Path, help="SQLite path. Defaults to request_tracker.database_path."
    )
    parser.add_argument("--id", help="Request ID shown as rid= in logs.")
    parser.add_argument("--limit", type=int, default=20, help="Number of records, newest first.")
    args = parser.parse_args()
    if not 1 <= args.limit <= MAX_LIST_RECORDS:
        parser.error(f"--limit must be between 1 and {MAX_LIST_RECORDS}")
    database = args.database if args.database is not None else get_settings().request_tracker.database_path
    if database is None:
        parser.error("Request tracking is disabled. Use --database to inspect an existing tracker.")
    try:
        for record in list_requests(database, request_id=args.id, limit=args.limit):
            print(json.dumps(record, ensure_ascii=False))
    except sqlite3.Error as error:
        parser.exit(1, f"Could not read request tracker: {error}\n")


if __name__ == "__main__":
    main()
