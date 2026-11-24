"""Bounded SQLite records for local request inspection."""

import argparse
import asyncio
import json
import os
import sqlite3
import time
import uuid
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from shin_ai.settings import get_settings
from shin_ai.utils.logger_config import logger

MAX_LIST_RECORDS = 1_000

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


def _record(
    database: Path,
    max_records: int,
    traces: Sequence[RequestTrace],
    status: RequestStatus,
    reason: str | None,
) -> None:
    database.parent.mkdir(parents=True, exist_ok=True)
    updated_at = time.time()
    with closing(sqlite3.connect(database, timeout=0.25)) as connection, connection:
        connection.execute(_SCHEMA)
        connection.execute(
            "CREATE INDEX IF NOT EXISTS request_start_order ON requests(started_at DESC, id DESC)"
        )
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


async def track_request(trace: RequestTrace, status: RequestStatus, reason: str | None = None) -> None:
    await track_requests((trace,), status, reason)


async def track_requests(
    traces: Sequence[RequestTrace], status: RequestStatus, reason: str | None = None
) -> None:
    settings = get_settings().request_tracker
    if settings.database_path is None:
        return
    try:
        await asyncio.to_thread(_record, settings.database_path, settings.max_records, traces, status, reason)
    except (OSError, sqlite3.Error):
        logger.warning(
            "Could not update request tracker", exc_info=True, extra={"event_name": "tracker.failed"}
        )


def list_requests(database: Path, *, request_id: str | None = None, limit: int = 20) -> list[dict]:
    if not 1 <= limit <= MAX_LIST_RECORDS:
        raise ValueError(f"limit must be between 1 and {MAX_LIST_RECORDS}")
    if not database.exists():
        return []
    with closing(sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)) as connection:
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
