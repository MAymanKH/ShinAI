import asyncio
import sqlite3
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from shin_ai.utils import memory

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


def _sqlite_error(message: str, code: int | None = None) -> sqlite3.OperationalError:
    error = sqlite3.OperationalError(message)
    if code is not None:
        error.sqlite_errorcode = code
    return error


@pytest.mark.parametrize(
    "failures",
    [
        [_sqlite_error("busy", sqlite3.SQLITE_BUSY)],
        [_sqlite_error("locked", sqlite3.SQLITE_LOCKED)],
        [_sqlite_error("busy snapshot", sqlite3.SQLITE_BUSY | (2 << 8))],
        [
            _sqlite_error("database is locked"),
            _sqlite_error("database table is locked", sqlite3.SQLITE_LOCKED),
        ],
    ],
)
async def test_save_memory_retries_transient_sqlite_locks_with_same_id_off_loop(
    monkeypatch, caplog, failures
):
    loop_thread = threading.get_ident()
    seen_ids: list[str] = []
    worker_threads: list[int] = []
    sleeps: list[float] = []
    remaining = list(failures)

    def insert(records):
        worker_threads.append(threading.get_ident())
        assert len(records) == 1
        seen_ids.append(records[0].id)
        if remaining:
            raise remaining.pop(0)
        return 1

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    wake = Mock()
    monkeypatch.setattr(memory, "get_archive", lambda: SimpleNamespace(insert=insert))
    monkeypatch.setattr(memory, "_retry_sleep", fake_sleep)
    monkeypatch.setattr(memory, "wake_indexer", wake)

    with caplog.at_level("INFO", logger="shin_ai"):
        await memory.save_memory(
            platform="telegram",
            user_id=7,
            username="sam",
            prompt="secret-prompt-body",
            response="secret-reply-body",
            chat_id=20,
        )

    assert len(seen_ids) == len(failures) + 1
    assert len(set(seen_ids)) == 1
    assert all(thread_id != loop_thread for thread_id in worker_threads)
    assert sleeps == list(memory._RETRY_DELAYS[: len(failures)])
    wake.assert_called_once()
    retry_logs = [r for r in caplog.records if getattr(r, "event_name", None) == "memory.save_retry"]
    saved_logs = [r for r in caplog.records if getattr(r, "event_name", None) == "memory.saved"]
    assert len(retry_logs) == len(failures)
    assert len(saved_logs) == 1
    assert "secret-prompt-body" not in caplog.text
    assert "secret-reply-body" not in caplog.text


async def test_save_memory_stops_after_bounded_retries_and_does_not_wake(monkeypatch, caplog):
    seen_ids: list[str] = []
    sleeps: list[float] = []

    def insert(records):
        seen_ids.append(records[0].id)
        raise _sqlite_error("database is locked", sqlite3.SQLITE_BUSY)

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    wake = Mock()
    monkeypatch.setattr(memory, "get_archive", lambda: SimpleNamespace(insert=insert))
    monkeypatch.setattr(memory, "_retry_sleep", fake_sleep)
    monkeypatch.setattr(memory, "wake_indexer", wake)

    with caplog.at_level("INFO", logger="shin_ai"):
        with pytest.raises(sqlite3.OperationalError, match="database is locked"):
            await memory.save_memory("telegram", 7, "sam", "hello", "world", chat_id=20)

    assert len(seen_ids) == len(memory._RETRY_DELAYS) + 1
    assert len(set(seen_ids)) == 1
    assert sleeps == list(memory._RETRY_DELAYS)
    wake.assert_not_called()
    assert not [r for r in caplog.records if getattr(r, "event_name", None) == "memory.saved"]


@pytest.mark.parametrize(
    "error",
    [
        _sqlite_error("attempt to write a readonly database", sqlite3.SQLITE_READONLY),
        _sqlite_error("database or disk is full", sqlite3.SQLITE_FULL),
        _sqlite_error("disk I/O error", sqlite3.SQLITE_IOERR),
        _sqlite_error("database is locked", sqlite3.SQLITE_READONLY),
        _sqlite_error("no such table: memories"),
        sqlite3.IntegrityError("UNIQUE constraint failed: memories.id"),
        ValueError("Memory ID already belongs to a different exchange"),
    ],
)
async def test_save_memory_never_retries_permanent_errors(monkeypatch, error):
    attempts = 0
    sleeps: list[float] = []

    def insert(records):
        nonlocal attempts
        attempts += 1
        raise error

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    wake = Mock()
    monkeypatch.setattr(memory, "get_archive", lambda: SimpleNamespace(insert=insert))
    monkeypatch.setattr(memory, "_retry_sleep", fake_sleep)
    monkeypatch.setattr(memory, "wake_indexer", wake)

    with pytest.raises(type(error)):
        await memory.save_memory("telegram", 7, "sam", "hello", "world", chat_id=20)

    assert attempts == 1
    assert sleeps == []
    wake.assert_not_called()


async def test_save_memory_recovers_from_real_sqlite_write_lock_without_blocking_loop(
    memory_archive, monkeypatch
):
    # Initialize schema/WAL before taking an external write lock.
    assert memory_archive.status()["total"] == 0
    blocker = sqlite3.connect(memory_archive.path, isolation_level=None)
    blocker.execute("BEGIN IMMEDIATE")
    sleeps: list[float] = []
    wake = Mock()

    async def release_on_retry(delay: float) -> None:
        sleeps.append(delay)
        if blocker.in_transaction:
            blocker.execute("COMMIT")

    monkeypatch.setattr(memory, "_retry_sleep", release_on_retry)
    monkeypatch.setattr(memory, "wake_indexer", wake)

    ticks = 0
    stop_ticking = asyncio.Event()

    async def ticker() -> None:
        nonlocal ticks
        while not stop_ticking.is_set():
            ticks += 1
            await asyncio.sleep(0.05)

    tick_task = asyncio.create_task(ticker())
    try:
        await memory.save_memory("telegram", 7, "sam", "locked prompt", "saved reply", chat_id=20)
    finally:
        stop_ticking.set()
        await tick_task
        if blocker.in_transaction:
            blocker.execute("ROLLBACK")
        blocker.close()

    assert sleeps == [memory._RETRY_DELAYS[0]]
    assert ticks >= 5
    wake.assert_called_once()
    assert memory_archive.status() == {"total": 1, "pending": 1, "vectors": 0}
