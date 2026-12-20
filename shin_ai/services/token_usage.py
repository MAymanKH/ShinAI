"""Persistent daily token usage and model request tracking in SQLite."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sqlite3
import threading
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from shin_ai.settings import get_settings
from shin_ai.utils.logger_config import logger

_SCHEMA = """
CREATE TABLE IF NOT EXISTS token_usage_daily (
    day TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    stage TEXT NOT NULL,
    requests INTEGER NOT NULL DEFAULT 0,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    cached_input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cached_output_tokens INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL,
    PRIMARY KEY (day, provider, model, stage)
)
"""

_IMPORTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS token_usage_log_imports (
    fingerprint TEXT PRIMARY KEY,
    imported_at REAL NOT NULL
)
"""

_TEXT_USAGE_PATTERN = re.compile(
    r"^(?P<timestamp>\d{4}-\d{2}-\d{2}[\sT]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)\s*[\|\s].*?"
    r"Model usage\s+[—-]\s+"
    r"provider=(?P<provider>.+?)\s+"
    r"model=(?P<model>.+?)\s+"
    r"stage=(?P<stage>\S+)\s+"
    r"turn=(?P<turn>-?\d+)\s+"
    r"input=(?P<input>\S+)\s+"
    r"cached=(?P<cached>\S+)\s+"
    r"output=(?P<output>\S+)"
)


@dataclass(frozen=True, slots=True)
class TokenUsageRecord:
    """Aggregated token spend and request count for one UTC day, provider, model, and stage."""

    day: str
    provider: str
    model: str
    stage: str
    requests: int
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    cached_output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.cached_input_tokens + self.output_tokens + self.cached_output_tokens


def _non_negative_int(value: int | None) -> int:
    if value is None or isinstance(value, bool):
        return 0
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        return 0
    return parsed if parsed > 0 else 0


def split_token_counts(
    input_tokens: int | None,
    cached_input_tokens: int | None,
    output_tokens: int | None,
    cached_output_tokens: int | None = None,
) -> tuple[int, int, int, int]:
    """Split provider totals into disjoint (input, cached_input, output, cached_output) buckets.

    Provider APIs report prompt/input totals inclusive of cached input tokens, so
    uncached input is ``max(0, input_tokens - cached_input_tokens)`` and the four
    returned counts always sum to total spent tokens without double-counting.
    """
    raw_input = _non_negative_int(input_tokens)
    cached_in = _non_negative_int(cached_input_tokens)
    uncached_in = max(0, raw_input - cached_in)

    raw_output = _non_negative_int(output_tokens)
    cached_out = _non_negative_int(cached_output_tokens)
    uncached_out = max(0, raw_output - cached_out)

    return uncached_in, cached_in, uncached_out, cached_out


def _normalize_label(value: str | None, default: str) -> str:
    text = str(value).strip() if value is not None else ""
    if not text or text.casefold() == "none":
        return default
    return text


def _utc_day(timestamp: float | None = None) -> str:
    when = datetime.fromtimestamp(time.time() if timestamp is None else timestamp, UTC)
    return when.strftime("%Y-%m-%d")


class TokenUsageStore:
    """Single-writer SQLite WAL store for daily token usage counters."""

    def __init__(self, database_path: Path | str) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="shinai-token-usage",
        )
        self._connection: sqlite3.Connection | None = None
        self._closed = False

    def _ensure_connection(self) -> sqlite3.Connection:
        if self._connection is None:
            connection = sqlite3.connect(
                self.database_path,
                timeout=5.0,
                isolation_level=None,
            )
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=NORMAL")
            connection.execute("PRAGMA busy_timeout=5000")
            connection.execute(_SCHEMA)
            connection.execute(_IMPORTS_SCHEMA)
            self._connection = connection
        return self._connection

    def _record_sync(
        self,
        day: str,
        provider: str,
        model: str,
        stage: str,
        requests: int,
        uncached_input: int,
        cached_input: int,
        uncached_output: int,
        cached_output: int,
    ) -> None:
        with self._lock:
            if self._closed:
                return
            connection = self._ensure_connection()
            now = time.time()
            connection.execute(
                """
                INSERT INTO token_usage_daily (
                    day, provider, model, stage, requests,
                    input_tokens, cached_input_tokens, output_tokens, cached_output_tokens,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(day, provider, model, stage) DO UPDATE SET
                    requests = requests + excluded.requests,
                    input_tokens = input_tokens + excluded.input_tokens,
                    cached_input_tokens = cached_input_tokens + excluded.cached_input_tokens,
                    output_tokens = output_tokens + excluded.output_tokens,
                    cached_output_tokens = cached_output_tokens + excluded.cached_output_tokens,
                    updated_at = excluded.updated_at
                """,
                (
                    day,
                    provider,
                    model,
                    stage,
                    requests,
                    uncached_input,
                    cached_input,
                    uncached_output,
                    cached_output,
                    now,
                ),
            )

    def _record_safe(
        self,
        day: str,
        provider: str,
        model: str,
        stage: str,
        requests: int,
        uncached_input: int,
        cached_input: int,
        uncached_output: int,
        cached_output: int,
    ) -> None:
        try:
            self._record_sync(
                day,
                provider,
                model,
                stage,
                requests,
                uncached_input,
                cached_input,
                uncached_output,
                cached_output,
            )
        except (OSError, sqlite3.Error):
            logger.warning(
                "Could not persist token usage",
                exc_info=True,
                extra={"event_name": "token_usage.failed"},
            )

    def submit_record(
        self,
        *,
        provider: str,
        model: str | None,
        stage: str,
        input_tokens: int | None,
        cached_input_tokens: int | None,
        output_tokens: int | None,
        cached_output_tokens: int | None = None,
        timestamp: float | None = None,
        requests: int = 1,
    ) -> None:
        if self._closed:
            return
        uncached_in, cached_in, uncached_out, cached_out = split_token_counts(
            input_tokens,
            cached_input_tokens,
            output_tokens,
            cached_output_tokens,
        )
        day = _utc_day(timestamp)
        provider_label = _normalize_label(provider, "unknown")
        model_label = _normalize_label(model, "unknown")
        stage_label = _normalize_label(stage, "chat")
        try:
            self._executor.submit(
                self._record_safe,
                day,
                provider_label,
                model_label,
                stage_label,
                max(0, int(requests)),
                uncached_in,
                cached_in,
                uncached_out,
                cached_out,
            )
        except RuntimeError:
            # Executor was shut down concurrently.
            return

    def _read_all_sync(self) -> list[TokenUsageRecord]:
        with self._lock:
            if self._closed:
                return []
            if not self.database_path.exists() and self._connection is None:
                return []
            connection = self._ensure_connection()
            rows = connection.execute(
                """
                SELECT day, provider, model, stage, requests,
                       input_tokens, cached_input_tokens, output_tokens, cached_output_tokens
                FROM token_usage_daily
                ORDER BY day ASC, provider ASC, model ASC, stage ASC
                """
            ).fetchall()
            return [
                TokenUsageRecord(
                    day=str(row[0]),
                    provider=str(row[1]),
                    model=str(row[2]),
                    stage=str(row[3]),
                    requests=int(row[4]),
                    input_tokens=int(row[5]),
                    cached_input_tokens=int(row[6]),
                    output_tokens=int(row[7]),
                    cached_output_tokens=int(row[8]),
                )
                for row in rows
            ]

    def read_all(self) -> list[TokenUsageRecord]:
        if self._closed:
            return []
        return self._executor.submit(self._read_all_sync).result()

    def flush(self) -> None:
        if self._closed:
            return
        self._executor.submit(lambda: None).result()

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


_store: TokenUsageStore | None = None
_store_path: Path | None = None
_store_lock = threading.Lock()


def _get_store() -> TokenUsageStore | None:
    global _store, _store_path
    try:
        database_path = get_settings().token_usage.database_path
    except Exception:
        return None
    if database_path is None:
        return None
    resolved = database_path.resolve()
    stale: TokenUsageStore | None = None
    with _store_lock:
        if _store is not None and _store_path == resolved and not _store._closed:
            return _store
        stale = _store
        _store = TokenUsageStore(resolved)
        _store_path = resolved
        active = _store
    if stale is not None:
        stale.close_sync()
    return active


def record_token_usage(
    *,
    provider: str,
    model: str | None,
    stage: str,
    input_tokens: int | None,
    cached_input_tokens: int | None,
    output_tokens: int | None,
    cached_output_tokens: int | None = None,
    timestamp: float | None = None,
    requests: int = 1,
) -> None:
    """Persist one completed model generation turn's token counts in the background."""
    store = _get_store()
    if store is None:
        return
    store.submit_record(
        provider=provider,
        model=model,
        stage=stage,
        input_tokens=input_tokens,
        cached_input_tokens=cached_input_tokens,
        output_tokens=output_tokens,
        cached_output_tokens=cached_output_tokens,
        timestamp=timestamp,
        requests=requests,
    )


def _read_database_readonly(database: Path) -> list[TokenUsageRecord]:
    if not database.exists():
        return []
    with closing(sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)) as connection:
        if not connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'token_usage_daily'"
        ).fetchone():
            return []
        rows = connection.execute(
            """
            SELECT day, provider, model, stage, requests,
                   input_tokens, cached_input_tokens, output_tokens, cached_output_tokens
            FROM token_usage_daily
            ORDER BY day ASC, provider ASC, model ASC, stage ASC
            """
        ).fetchall()
        return [
            TokenUsageRecord(
                day=str(row[0]),
                provider=str(row[1]),
                model=str(row[2]),
                stage=str(row[3]),
                requests=int(row[4]),
                input_tokens=int(row[5]),
                cached_input_tokens=int(row[6]),
                output_tokens=int(row[7]),
                cached_output_tokens=int(row[8]),
            )
            for row in rows
        ]


def load_token_usage(database: Path | None = None) -> list[TokenUsageRecord]:
    """Return all recorded daily token usage rows, flushing pending writes first."""
    if database is not None:
        resolved = database.resolve()
        with _store_lock:
            active = _store if _store is not None and _store_path == resolved and not _store._closed else None
        if active is not None:
            return active.read_all()
        try:
            return _read_database_readonly(resolved)
        except (OSError, sqlite3.Error):
            logger.warning(
                "Could not read token usage database",
                exc_info=True,
                extra={"event_name": "token_usage.read_failed"},
            )
            return []

    store = _get_store()
    if store is None:
        return []
    try:
        return store.read_all()
    except (OSError, sqlite3.Error):
        logger.warning(
            "Could not read token usage database",
            exc_info=True,
            extra={"event_name": "token_usage.read_failed"},
        )
        return []


def flush_token_usage_store() -> None:
    """Wait for any queued token usage writes to finish."""
    with _store_lock:
        current = _store
    if current is not None and not current._closed:
        current.flush()


def close_token_usage_store_sync() -> None:
    """Synchronously flush and close the active token usage store."""
    global _store, _store_path
    with _store_lock:
        current = _store
        _store = None
        _store_path = None
    if current is not None:
        current.close_sync()


async def close_token_usage_store() -> None:
    """Flush and close the active token usage store on shutdown."""
    close_token_usage_store_sync()


def _parse_optional_int(raw: str | int | None) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    text = str(raw).strip()
    if not text or text.casefold() in {"none", "-"}:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def _parse_log_usage_line(line: str) -> tuple[str, str, str, str, int, int, int, int] | None:
    """Parse one text or JSON log line containing a ``provider.usage`` event."""
    stripped = line.strip()
    if not stripped:
        return None

    if stripped.startswith("{"):
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            return None
        if not isinstance(payload, dict) or payload.get("event") != "provider.usage":
            return None
        fields = payload.get("fields")
        timestamp_str = payload.get("timestamp")
        if not isinstance(fields, dict) or not isinstance(timestamp_str, str):
            return None
        try:
            when = datetime.fromisoformat(timestamp_str)
        except ValueError:
            return None
        day = when.astimezone(UTC).strftime("%Y-%m-%d") if when.tzinfo else when.strftime("%Y-%m-%d")
        uncached_in, cached_in, uncached_out, cached_out = split_token_counts(
            _parse_optional_int(fields.get("input_tokens")),
            _parse_optional_int(fields.get("cached_tokens")),
            _parse_optional_int(fields.get("output_tokens")),
            _parse_optional_int(fields.get("cached_output_tokens")),
        )
        return (
            day,
            _normalize_label(fields.get("provider"), "unknown"),
            _normalize_label(fields.get("model"), "unknown"),
            _normalize_label(fields.get("stage"), "chat"),
            uncached_in,
            cached_in,
            uncached_out,
            cached_out,
        )

    match = _TEXT_USAGE_PATTERN.match(stripped)
    if not match:
        return None
    raw_ts = match.group("timestamp")
    try:
        when = datetime.fromisoformat(raw_ts)
    except ValueError:
        return None
    # Naive text file logs record local wall-clock time; aware ISO logs keep their offset.
    if when.tzinfo is None:
        when = when.astimezone()
    day = when.astimezone(UTC).strftime("%Y-%m-%d")
    uncached_in, cached_in, uncached_out, cached_out = split_token_counts(
        _parse_optional_int(match.group("input")),
        _parse_optional_int(match.group("cached")),
        _parse_optional_int(match.group("output")),
        None,
    )
    return (
        day,
        _normalize_label(match.group("provider"), "unknown"),
        _normalize_label(match.group("model"), "unknown"),
        _normalize_label(match.group("stage"), "chat"),
        uncached_in,
        cached_in,
        uncached_out,
        cached_out,
    )


def _open_log_file(path: Path):
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8-sig", errors="replace")
    return path.open("r", encoding="utf-8-sig", errors="replace")


def backfill_from_log_files(
    log_paths: Iterable[Path | str],
    *,
    database: Path | None = None,
) -> tuple[int, int]:
    """Idempotently import ``provider.usage`` entries from ShinAI text or JSON log files.

    Returns ``(imported_count, skipped_duplicates)``.
    """
    target = database if database is not None else get_settings().token_usage.database_path
    if target is None:
        raise ValueError("Token usage tracking is disabled; pass --database to import into a file.")
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    flush_token_usage_store()

    imported = 0
    skipped = 0
    now = time.time()

    with closing(sqlite3.connect(target, timeout=5.0)) as connection, connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA busy_timeout=5000")
        connection.execute(_SCHEMA)
        connection.execute(_IMPORTS_SCHEMA)

        for raw_path in log_paths:
            path = Path(raw_path)
            if not path.is_file():
                continue
            seen_in_file: dict[str, int] = {}
            with _open_log_file(path) as handle:
                for line in handle:
                    parsed = _parse_log_usage_line(line)
                    if parsed is None:
                        continue
                    normalized_line = line.strip()
                    occurrence = seen_in_file.get(normalized_line, 0) + 1
                    seen_in_file[normalized_line] = occurrence
                    fingerprint = hashlib.sha256(f"{occurrence}:{normalized_line}".encode()).hexdigest()

                    cursor = connection.execute(
                        "INSERT OR IGNORE INTO token_usage_log_imports (fingerprint, imported_at) VALUES (?, ?)",
                        (fingerprint, now),
                    )
                    if cursor.rowcount == 0:
                        skipped += 1
                        continue

                    day, provider, model, stage, uncached_in, cached_in, uncached_out, cached_out = parsed
                    connection.execute(
                        """
                        INSERT INTO token_usage_daily (
                            day, provider, model, stage, requests,
                            input_tokens, cached_input_tokens, output_tokens, cached_output_tokens,
                            updated_at
                        )
                        VALUES (?, ?, ?, ?, 1, ?, ?, ?, ?, ?)
                        ON CONFLICT(day, provider, model, stage) DO UPDATE SET
                            requests = requests + 1,
                            input_tokens = input_tokens + excluded.input_tokens,
                            cached_input_tokens = cached_input_tokens + excluded.cached_input_tokens,
                            output_tokens = output_tokens + excluded.output_tokens,
                            cached_output_tokens = cached_output_tokens + excluded.cached_output_tokens,
                            updated_at = excluded.updated_at
                        """,
                        (day, provider, model, stage, uncached_in, cached_in, uncached_out, cached_out, now),
                    )
                    imported += 1

    return imported, skipped


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--database",
        type=Path,
        help="SQLite path. Defaults to token_usage.database_path.",
    )
    parser.add_argument(
        "--backfill-logs",
        nargs="+",
        type=Path,
        help="Import provider.usage entries from one or more ShinAI log files.",
    )
    args = parser.parse_args(argv)
    database = args.database if args.database is not None else get_settings().token_usage.database_path
    if database is None:
        parser.error("Token usage tracking is disabled. Use --database to specify a SQLite file.")

    if args.backfill_logs:
        imported, skipped = backfill_from_log_files(args.backfill_logs, database=database)
        days = sorted({record.day for record in load_token_usage(database=database)})
        span = f" Stored UTC days: {len(days)} ({days[0]} to {days[-1]})." if days else ""
        print(f"Imported {imported:,} usage entries ({skipped:,} duplicates skipped).{span}")
        return

    records = load_token_usage(database=database)
    for record in records:
        print(
            json.dumps(
                {
                    "day": record.day,
                    "provider": record.provider,
                    "model": record.model,
                    "stage": record.stage,
                    "requests": record.requests,
                    "input_tokens": record.input_tokens,
                    "cached_input_tokens": record.cached_input_tokens,
                    "output_tokens": record.output_tokens,
                    "cached_output_tokens": record.cached_output_tokens,
                    "total_tokens": record.total_tokens,
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
