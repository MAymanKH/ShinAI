import asyncio
import json
import sqlite3
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import numpy as np
import pytest

from shin_ai.services import memory_index as worker
from shin_ai.settings import MemorySettings
from shin_ai.utils import memory
from shin_ai.utils.db import Memory, MemoryArchive

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


def _sqlite_error(code):
    error = sqlite3.OperationalError("database is locked")
    error.sqlite_errorcode = code
    return error


async def test_save_retries_locks_with_one_exchange_id(memory_archive, monkeypatch, caplog):
    insert = Mock(
        side_effect=[_sqlite_error(sqlite3.SQLITE_BUSY_SNAPSHOT), _sqlite_error(sqlite3.SQLITE_LOCKED), 1]
    )
    wake = Mock()
    monkeypatch.setattr(memory, "_RETRY_DELAYS", (0, 0))
    monkeypatch.setattr(memory_archive, "insert", insert)
    monkeypatch.setattr(memory, "wake_indexer", wake)
    await memory.save_memory("telegram", 7, "sam", "secret-prompt", "secret-reply")
    assert insert.call_count == 3
    assert len({call.args[0][0].id for call in insert.call_args_list}) == 1
    wake.assert_called_once()
    assert "secret-prompt" not in caplog.text and "secret-reply" not in caplog.text


@pytest.mark.parametrize(
    ("code", "attempts"), [(sqlite3.SQLITE_BUSY, 3), (sqlite3.SQLITE_READONLY, 1), (None, 1)]
)
async def test_failed_save_bounds_retries_and_never_wakes_indexer(
    memory_archive, monkeypatch, code, attempts
):
    insert = Mock(side_effect=_sqlite_error(code))
    monkeypatch.setattr(memory, "_RETRY_DELAYS", (0, 0))
    monkeypatch.setattr(memory_archive, "insert", insert)
    monkeypatch.setattr(memory, "wake_indexer", lambda: pytest.fail("nothing was archived"))
    with pytest.raises(sqlite3.OperationalError):
        await memory.save_memory("telegram", 7, "sam", "hello", "world")
    assert insert.call_count == attempts


async def test_restart_retries_unconfirmed_points_without_embedding_twice(memory_archive, monkeypatch):
    saved = []

    async def server(request):
        if request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "result": {
                        "config": {
                            "params": {"vectors": {"size": 2, "distance": "Cosine"}},
                            "metadata": {"embedding_spec": memory_archive.spec.to_dict()},
                        },
                        "payload_schema": worker._FIELDS,
                    }
                },
            )
        assert request.url.params["wait"] == "true"
        saved.append(json.loads(request.content)["points"])
        if len(saved) == 1:
            raise httpx.ReadTimeout("response lost")
        return httpx.Response(200, json={"result": {"status": "completed"}})

    settings = MemorySettings(memory_archive.path, "http://test", "memories", 1)
    embed = AsyncMock(return_value=np.array([1.0, 0.0]))
    monkeypatch.setattr(worker, "get_embedding_service", lambda: SimpleNamespace(encode_document=embed))
    await memory.save_memory("telegram", 1, "sam", "private prompt", "answer")
    index = worker.QdrantIndex(settings, transport=httpx.MockTransport(server))
    async with index.client:
        with pytest.raises(httpx.ReadTimeout):
            await worker.index_batch(memory_archive, index)
        assert not index.available
        assert memory_archive.status() == {"total": 1, "pending": 1, "vectors": 1}
        with pytest.raises(ConnectionError):
            await index.search([1, 0], None, 1, spec=memory_archive.spec)
    archive = MemoryArchive(memory_archive.path, memory_archive.model)
    index = worker.QdrantIndex(settings, transport=httpx.MockTransport(server))
    async with index.client:
        assert await worker.index_batch(archive, index) == 1
        assert await worker.index_batch(archive, index) == 0
    embed.assert_awaited_once()
    assert saved[0] == saved[1]
    assert "private prompt" not in str(saved)
    assert archive.status()["pending"] == 0


async def test_timeout_is_bounded_and_keeps_archive(memory_archive, monkeypatch):
    async def slow(request):
        await asyncio.sleep(30)

    index = worker.QdrantIndex(
        MemorySettings(memory_archive.path, "http://test", "memories", 0.01),
        transport=httpx.MockTransport(slow),
    )
    monkeypatch.setattr(
        worker,
        "get_embedding_service",
        lambda: SimpleNamespace(encode_document=AsyncMock(return_value=[1, 0])),
    )
    await memory.save_memory("telegram", 1, "sam", "request", "response")
    async with index.client:
        with pytest.raises(TimeoutError):
            await worker.index_batch(memory_archive, index)
        assert not index.available
    assert memory_archive.status()["pending"] == 1


async def test_worker_starts_with_pending_rows_and_recovers_without_new_messages(memory_archive, monkeypatch):
    await memory.save_memory("telegram", 1, "sam", "request", "response")
    monkeypatch.setattr(worker, "_RETRY_SECONDS", 0.01)
    index = SimpleNamespace(
        upsert=AsyncMock(side_effect=[ConnectionError(), None]), client=SimpleNamespace(aclose=AsyncMock())
    )
    monkeypatch.setattr(worker, "_index", index)
    monkeypatch.setattr(
        worker,
        "get_embedding_service",
        lambda: SimpleNamespace(encode_document=AsyncMock(return_value=[1, 0])),
    )
    completed = asyncio.Event()
    loop = asyncio.get_running_loop()
    acknowledge = memory_archive.acknowledge

    def confirm(ids):
        acknowledge(ids)
        loop.call_soon_threadsafe(completed.set)

    monkeypatch.setattr(memory_archive, "acknowledge", confirm)
    worker.start_indexer()
    try:
        await asyncio.wait_for(completed.wait(), timeout=2)
        assert memory_archive.status()["pending"] == 0
        assert index.upsert.await_count == 2
    finally:
        await worker.stop_indexer()


async def test_upsert_preserves_float32_components(memory_archive):
    matrix = np.random.default_rng(17).standard_normal((8, 1024), dtype=np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    records = [Memory(str(i), "doc", {}, "passage", row.tobytes()) for i, row in enumerate(matrix)]

    async def server(request):
        assert request.headers["content-type"] == "application/json"
        points = json.loads(request.content)["points"]
        received = np.asarray([p["vector"] for p in points], dtype=np.float32)
        assert received.tobytes() == matrix.tobytes()
        return httpx.Response(200, json={"result": {"status": "completed"}})

    index = worker.QdrantIndex(
        MemorySettings(memory_archive.path, "http://test", "memories", 1),
        transport=httpx.MockTransport(server),
    )
    index._validated = (1024, memory_archive.spec)
    index._indexes_ready = True
    async with index.client:
        await index.upsert(
            records, {record.id: record.vector for record in records}, spec=memory_archive.spec
        )


@pytest.mark.parametrize(
    ("timestamp", "expected"), [("9", 9), (11, 11), (12.9, 12), ("0", 0), ("invalid", None), (True, None)]
)
async def test_index_uses_numeric_timestamps_without_changing_metadata(timestamp, expected):
    row = Memory("key", "doc", {"timestamp": timestamp}, "passage")
    payload = worker._payload(row)
    if expected is None:
        assert "timestamp" not in payload
    else:
        assert type(payload["timestamp"]) is int and payload["timestamp"] == expected
    assert row.metadata["timestamp"] == timestamp


async def test_index_batch_sorts_missing_by_length_and_preserves_order(memory_archive, monkeypatch):
    cached = np.array([9.0, 1.0], dtype=np.float32).tobytes()
    memory_archive.insert(
        [
            Memory("short", "d1", {}, "a" * 5),
            Memory("cached", "d2", {}, "c" * 30, cached),
            Memory("long", "d3", {}, "b" * 20),
            Memory("mid", "d4", {}, "m" * 12),
        ]
    )
    encode = AsyncMock(return_value=np.array([[20, 1], [12, 1], [5, 1]], dtype="<f4"))
    monkeypatch.setattr(worker, "get_embedding_service", lambda: SimpleNamespace(encode_document=encode))
    index = AsyncMock()
    assert await worker.index_batch(memory_archive, index) == 4
    encode.assert_awaited_once_with(["b" * 20, "m" * 12, "a" * 5])
    index.upsert.assert_awaited_once()
    records, vectors = index.upsert.await_args.args
    assert [row.id for row in records] == ["short", "cached", "long", "mid"]
    assert [np.frombuffer(vectors[row.id], dtype="<f4")[0] for row in records] == [5, 9, 20, 12]
