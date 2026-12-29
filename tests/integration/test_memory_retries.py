import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import numpy as np
import pytest

from shin_ai.services import memory_index as worker
from shin_ai.settings import MemorySettings
from shin_ai.utils import memory
from shin_ai.utils.db import MemoryArchive

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


async def test_restart_retries_unconfirmed_points_without_embedding_twice(memory_archive, monkeypatch):
    saved = []

    async def server(request):
        if request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "result": {
                        "config": {"params": {"vectors": {"size": 2, "distance": "Cosine"}}},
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
    monkeypatch.setattr(worker, "get_embedding_service", lambda: SimpleNamespace(encode_background=embed))
    await memory.save_memory("telegram", 1, "sam", "private prompt", "answer")
    index = worker.QdrantIndex(settings, transport=httpx.MockTransport(server))
    async with index.client:
        with pytest.raises(httpx.ReadTimeout):
            await worker.index_batch(memory_archive, index)
        assert not index.available
        assert memory_archive.status() == {"total": 1, "pending": 1, "vectors": 1}
        with pytest.raises(ConnectionError):
            await index.search([1, 0], None, 1)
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
        worker, "get_embedding_service", lambda: SimpleNamespace(encode=AsyncMock(return_value=[1, 0]))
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
        worker, "get_embedding_service", lambda: SimpleNamespace(encode=AsyncMock(return_value=[1, 0]))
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
    from shin_ai.utils.db import Memory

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
    index.dimension = 1024
    async with index.client:
        await index.upsert(records, {record.id: record.vector for record in records})


async def test_upsert_coerces_numeric_timestamp_payloads_and_omits_invalid(memory_archive):
    from shin_ai.utils.db import Memory

    vec = np.array([1.0, 0.0], dtype=np.float32).tobytes()
    records = [
        Memory("str-ts", "doc", {"platform": "telegram", "timestamp": "9"}, "p", vec),
        Memory("int-ts", "doc", {"platform": "telegram", "timestamp": 11}, "p", vec),
        Memory("float-ts", "doc", {"platform": "telegram", "timestamp": 12.9}, "p", vec),
        Memory("zero-ts", "doc", {"platform": "telegram", "timestamp": "0"}, "p", vec),
        Memory("bad-ts", "doc", {"platform": "telegram", "timestamp": "invalid"}, "p", vec),
        Memory("bool-ts", "doc", {"platform": "telegram", "timestamp": True}, "p", vec),
        Memory("no-ts", "doc", {"platform": "telegram"}, "p", vec),
    ]
    captured = {}

    async def server(request):
        for point in json.loads(request.content)["points"]:
            captured[point["payload"]["memory_id"]] = point["payload"]
        return httpx.Response(200, json={"result": {"status": "completed"}})

    index = worker.QdrantIndex(
        MemorySettings(memory_archive.path, "http://test", "memories", 1),
        transport=httpx.MockTransport(server),
    )
    index.dimension = 2
    async with index.client:
        await index.upsert(records, {record.id: record.vector for record in records})

    assert captured["str-ts"]["timestamp"] == 9 and type(captured["str-ts"]["timestamp"]) is int
    assert captured["int-ts"]["timestamp"] == 11 and type(captured["int-ts"]["timestamp"]) is int
    assert captured["float-ts"]["timestamp"] == 12 and type(captured["float-ts"]["timestamp"]) is int
    assert captured["zero-ts"]["timestamp"] == 0 and type(captured["zero-ts"]["timestamp"]) is int
    assert "timestamp" not in captured["bad-ts"]
    assert "timestamp" not in captured["bool-ts"]
    assert "timestamp" not in captured["no-ts"]
    # Original metadata stays untouched for archive re-import comparisons.
    assert records[0].metadata["timestamp"] == "9"
    assert records[4].metadata["timestamp"] == "invalid"


async def test_index_batch_sorts_missing_by_length_and_preserves_order(memory_archive, monkeypatch):
    from shin_ai.utils.db import Memory

    cached = np.array([9.0, 1.0], dtype=np.float32).tobytes()
    memory_archive.insert(
        [
            Memory("short", "d1", {}, "a" * 5),
            Memory("cached", "d2", {}, "c" * 30, cached),
            Memory("long", "d3", {}, "b" * 20),
            Memory("mid", "d4", {}, "m" * 12),
        ]
    )
    seen, upserted = [], []

    async def encode_bg(texts):
        seen.append(texts)
        return np.asarray([[float(len(t)), 1.0] for t in texts], dtype=np.float32)

    async def server(request):
        upserted.append(json.loads(request.content)["points"])
        return httpx.Response(200, json={"result": {"status": "completed"}})

    monkeypatch.setattr(worker, "get_embedding_service", lambda: SimpleNamespace(encode_background=encode_bg))
    settings = MemorySettings(memory_archive.path, "http://test", "memories", 1)
    index = worker.QdrantIndex(settings, transport=httpx.MockTransport(server))
    index.dimension = 2
    async with index.client:
        assert await worker.index_batch(memory_archive, index) == 4
    assert seen == [["b" * 20, "m" * 12, "a" * 5]]
    assert len(upserted) == 1
    expected = [("short", [5.0, 1.0]), ("cached", [9.0, 1.0]), ("long", [20.0, 1.0]), ("mid", [12.0, 1.0])]
    assert [(p["payload"]["memory_id"], p["vector"]) for p in upserted[0]] == expected
