"""Post-delivery memory persistence under transient failures."""

import asyncio
import sqlite3
from unittest.mock import AsyncMock, Mock, call

import chromadb
import httpx
import numpy as np
import pytest
from chromadb.errors import ChromaAuthError, InvalidDimensionException, RateLimitError

from shin_ai.core import handler
from shin_ai.platforms.models import UnifiedChat, UnifiedMessage, UnifiedUser
from shin_ai.utils import memory

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.fixture
def saver(monkeypatch):
    embedder = Mock(encode_background=AsyncMock(return_value=np.array([1.0, 0.0])))
    monkeypatch.setattr(memory, "get_embedding_service", lambda: embedder)
    monkeypatch.setattr(memory, "_retry_sleep", AsyncMock())
    return embedder


def enqueue(mid):
    msg = UnifiedMessage(
        "telegram", mid, UnifiedChat(22, "Club", "GROUP"), UnifiedUser(7, "sam", "Sam", False)
    )
    return handler._enqueue_interaction_memory_save(
        msg=msg,
        platform=msg.platform,
        messages=["answer"],
        completed_actions=[],
        original_prompt=f"private prompt {mid}",
        reply_text="",
    )


async def test_retry_after_lost_ack_persists_one_record(tmp_path, monkeypatch, saver, caplog):
    client = chromadb.PersistentClient(path=str(tmp_path))
    collection = client.get_or_create_collection("chat_memories")
    original_add = collection.add
    ids = []

    def lose_first_ack(**kwargs):
        ids.extend(kwargs["ids"])
        original_add(**kwargs)
        if len(ids) == 1:
            raise httpx.ReadTimeout("private error details")

    monkeypatch.setattr(memory, "_get_memory_collection", lambda: collection)
    monkeypatch.setattr(collection, "add", lose_first_ack)
    try:
        with caplog.at_level("INFO", logger="shin_ai"):
            assert enqueue(1)
            await handler.shutdown_memory_save_queue()
        assert len(ids) == 2 and ids[0] == ids[1]
        assert collection.count() == 1
        assert "private prompt 1" in collection.get()["documents"][0]
        saver.encode_background.assert_awaited_once()
        events = [getattr(record, "event_name", None) for record in caplog.records]
        assert events.count("memory.save_retry") == 1
        assert events.count("memory.save_completed") == 1
        assert "memory.save_failed" not in events
        assert "private" not in caplog.text
    finally:
        client.close()


async def test_retry_budget_is_shared_and_worker_continues(monkeypatch, saver, caplog):
    saver.encode_background.side_effect = [TimeoutError(), np.array([1.0]), np.array([2.0])]
    collection = Mock()
    collection.add.side_effect = [sqlite3.OperationalError("database is locked"), None]
    get_collection = Mock(side_effect=[RateLimitError(), collection, collection])
    monkeypatch.setattr(memory, "_get_memory_collection", get_collection)
    with caplog.at_level("INFO", logger="shin_ai"):
        assert enqueue(1)
        assert enqueue(2)
        await handler.shutdown_memory_save_queue()
    assert memory._retry_sleep.await_args_list == [call(0.25), call(1.0)]
    assert saver.encode_background.await_count == 3
    assert collection.add.call_count == 2
    assert "private prompt 2" in collection.add.call_args.kwargs["documents"][0]
    events = [getattr(record, "event_name", None) for record in caplog.records]
    assert events.count("memory.save_failed") == 1
    assert events.count("memory.save_completed") == 1


async def test_retry_embedded_lock_and_wrapped_http_error_without_reembedding(monkeypatch, saver):
    request = httpx.Request("POST", "https://chroma.invalid")
    response = httpx.Response(503, request=request)
    wrapped = Exception("service unavailable")
    wrapped.__context__ = httpx.HTTPStatusError("service unavailable", request=request, response=response)
    collection = Mock()
    collection.add.side_effect = [sqlite3.OperationalError("database is locked"), wrapped, None]
    monkeypatch.setattr(memory, "_get_memory_collection", lambda: collection)

    await memory.save_memory("telegram", 7, "sam", "question", "answer")

    assert collection.add.call_count == 3
    assert len({c.kwargs["ids"][0] for c in collection.add.call_args_list}) == 1
    saver.encode_background.assert_awaited_once()
    assert memory._retry_sleep.await_args_list == [call(0.25), call(1.0)]


@pytest.mark.parametrize(
    "error",
    [
        ChromaAuthError(),
        InvalidDimensionException(),
        sqlite3.OperationalError("readonly database"),
        ValueError("invalid"),
    ],
)
async def test_permanent_error_fails_immediately(error, monkeypatch, saver):
    collection = Mock()
    collection.add.side_effect = error
    monkeypatch.setattr(memory, "_get_memory_collection", lambda: collection)
    with pytest.raises(type(error)):
        await memory.save_memory("telegram", 7, "sam", "question", "answer")
    collection.add.assert_called_once()
    memory._retry_sleep.assert_not_awaited()


async def test_shutdown_cancels_backoff_without_another_write(monkeypatch, saver, caplog):
    sleeping = asyncio.Event()

    async def wait_for_cancellation(_delay):
        sleeping.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(memory, "_retry_sleep", wait_for_cancellation)
    collection = Mock()
    collection.add.side_effect = ConnectionResetError()
    monkeypatch.setattr(memory, "_get_memory_collection", lambda: collection)
    assert enqueue(1)
    try:
        await asyncio.wait_for(sleeping.wait(), timeout=1)
    finally:
        await handler.shutdown_memory_save_queue(grace_seconds=0)
    collection.add.assert_called_once()
    assert any(getattr(record, "event_name", None) == "memory.save_dropped" for record in caplog.records)
