import sqlite3
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from shin_ai.utils import memory

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


def _sqlite_error(code: int | None = None, message: str = "database is locked") -> sqlite3.OperationalError:
    error = sqlite3.OperationalError(message)
    if code is not None:
        error.sqlite_errorcode = code
    return error


@pytest.fixture
def patched_save(monkeypatch):
    insert = Mock(return_value=1)
    wake = Mock()
    monkeypatch.setattr(memory, "_RETRY_DELAYS", (0, 0))
    monkeypatch.setattr(memory, "get_archive", lambda: SimpleNamespace(insert=insert))
    monkeypatch.setattr(memory, "wake_indexer", wake)
    return insert, wake


@pytest.mark.parametrize(
    "failures",
    [
        [_sqlite_error(sqlite3.SQLITE_BUSY)],
        [_sqlite_error(sqlite3.SQLITE_LOCKED)],
        [_sqlite_error(sqlite3.SQLITE_BUSY | (2 << 8))],
        [_sqlite_error(sqlite3.SQLITE_BUSY), _sqlite_error(sqlite3.SQLITE_LOCKED)],
    ],
)
async def test_save_memory_retries_transient_locks(patched_save, caplog, failures):
    insert, wake = patched_save
    insert.side_effect = [*failures, 1]

    with caplog.at_level("WARNING", logger="shin_ai"):
        await memory.save_memory("telegram", 7, "sam", "secret-prompt", "secret-reply", chat_id=20)

    assert insert.call_count == len(failures) + 1
    assert len({call.args[0][0].id for call in insert.call_args_list}) == 1
    wake.assert_called_once()
    assert len(caplog.records) == len(failures)
    assert "secret-prompt" not in caplog.text
    assert "secret-reply" not in caplog.text


async def test_save_memory_stops_after_bounded_retries(patched_save):
    insert, wake = patched_save
    insert.side_effect = _sqlite_error(sqlite3.SQLITE_BUSY)

    with pytest.raises(sqlite3.OperationalError):
        await memory.save_memory("telegram", 7, "sam", "hello", "world", chat_id=20)

    assert insert.call_count == 3
    assert len({call.args[0][0].id for call in insert.call_args_list}) == 1
    wake.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [
        _sqlite_error(sqlite3.SQLITE_READONLY),
        _sqlite_error(sqlite3.SQLITE_FULL, "disk full"),
        _sqlite_error(sqlite3.SQLITE_IOERR, "disk I/O error"),
        _sqlite_error(None, "database is locked"),
        sqlite3.IntegrityError("UNIQUE constraint failed"),
        ValueError("invalid record"),
    ],
)
async def test_save_memory_does_not_retry_permanent_errors(patched_save, error):
    insert, wake = patched_save
    insert.side_effect = error

    with pytest.raises(type(error)):
        await memory.save_memory("telegram", 7, "sam", "hello", "world", chat_id=20)

    assert insert.call_count == 1
    wake.assert_not_called()
