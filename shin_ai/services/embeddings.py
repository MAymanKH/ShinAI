"""One lazy, bounded embedding model shared by all semantic features."""

from __future__ import annotations

import asyncio
import contextvars
import gc
import os
import threading
import time
from collections.abc import Awaitable, Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from shin_ai.services.native_work import NativeWorkLimiter
from shin_ai.settings import get_settings
from shin_ai.utils.logger_config import logger

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

EMBEDDING_PRIORITY_INTERACTIVE = 0
EMBEDDING_PRIORITY_BACKGROUND = 10

ModelFactory = Callable[[str], Any]
Offload = Callable[..., Awaitable[Any]]
ThreadConfigurer = Callable[[int | None], None]


@dataclass(slots=True)
class _SharedEncode:
    task: asyncio.Task[Any]
    waiters: int = 0


_interaction_embedding_cache: contextvars.ContextVar[dict[str, _SharedEncode] | None] = (
    contextvars.ContextVar("shinai_interaction_embedding_cache", default=None)
)


@contextmanager
def interaction_embedding_scope():
    """Share normalized query embeddings across sequential and concurrent calls within one scope."""
    token = _interaction_embedding_cache.set({})
    try:
        yield
    finally:
        _interaction_embedding_cache.reset(token)


def normalize_query_cache_key(texts: str | Sequence[str]) -> str | None:
    """Return a canonical key for single ``query: ...`` strings, excluding passages and batches."""
    if not isinstance(texts, str):
        return None
    stripped = texts.strip()
    if not stripped.lower().startswith("query:"):
        return None
    body = " ".join(stripped[len("query:") :].split())
    if not body:
        return None
    return f"query: {body}"


def _classify_embedding_kind(texts: str | Sequence[str]) -> tuple[str, int]:
    if isinstance(texts, str):
        lowered = texts.lstrip().lower()
        if lowered.startswith("query:"):
            return "query", 1
        if lowered.startswith("passage:"):
            return "passage", 1
        return "text", 1
    return "batch", len(texts)


def _configure_torch_cpu_threads(cpu_threads: int | None) -> None:
    if cpu_threads is None:
        return
    try:
        import torch
    except ImportError:
        return
    torch.set_num_threads(cpu_threads)
    try:
        torch.set_num_interop_threads(max(1, min(cpu_threads, 2)))
    except RuntimeError:
        # Inter-op thread count can only be configured before parallel work begins.
        pass


def _default_model_factory(model_name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


async def _offload_to_thread(function, *args):
    return await asyncio.to_thread(function, *args)


def _consume_shared_task_exception(task: asyncio.Task[Any]) -> None:
    if not task.cancelled():
        task.exception()


def _combine_batch_results(chunks: list[Any]) -> Any:
    if len(chunks) == 1:
        return chunks[0]
    if all(isinstance(chunk, list) for chunk in chunks):
        return [item for chunk in chunks for item in chunk]
    if all(isinstance(chunk, tuple) for chunk in chunks):
        return tuple(item for chunk in chunks for item in chunk)
    import numpy as np

    return np.concatenate(chunks, axis=0)


class EmbeddingService:
    """Loads one model and bounds native inference workspace concurrency."""

    def __init__(
        self,
        model_name: str,
        *,
        max_concurrency: int = 1,
        batch_size: int = 16,
        cpu_threads: int | None = None,
        model_factory: ModelFactory = _default_model_factory,
        offload: Offload = _offload_to_thread,
        configure_threads: ThreadConfigurer = _configure_torch_cpu_threads,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.cpu_threads = cpu_threads
        self._model_factory = model_factory
        self._offload = offload
        self._configure_threads = configure_threads
        self._model = None
        self._model_lock = threading.Lock()
        self._limiter = NativeWorkLimiter(
            max_concurrency,
            task_name="shinai-embedding-inference",
        )

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _get_model(self):
        if self._model is not None:
            return self._model
        with self._model_lock:
            if self._model is None:
                self._configure_threads(self.cpu_threads)
                logger.info(
                    "Loading embedding model '%s' (cpu_threads=%s)...",
                    self.model_name,
                    self.cpu_threads if self.cpu_threads is not None else "default",
                    extra={
                        "event_name": "model.loading",
                        "event_fields": {"cpu_threads": self.cpu_threads},
                    },
                )
                self._model = self._model_factory(self.model_name)
                logger.info(
                    "Embedding model '%s' loaded.",
                    self.model_name,
                    extra={
                        "event_name": "model.ready",
                        "event_fields": {"cpu_threads": self.cpu_threads},
                    },
                )
        return self._model

    def _encode_sync(self, texts: str | Sequence[str]):
        # Store unit vectors for cosine search and diversity ranking.
        return self._get_model().encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        )

    async def _encode_uncached(self, texts: str | Sequence[str], *, priority: int) -> Any:
        kind, item_count = _classify_embedding_kind(texts)
        priority_label = "background" if priority >= EMBEDDING_PRIORITY_BACKGROUND else "interactive"
        enqueued_at = time.monotonic()
        wait_ms = 0
        infer_ms = 0

        async def run(commit):
            nonlocal wait_ms, infer_ms
            started_at = time.monotonic()
            wait_ms = max(0, round((started_at - enqueued_at) * 1_000))
            commit()
            result = await self._offload(self._encode_sync, texts)
            infer_ms = max(0, round((time.monotonic() - started_at) * 1_000))
            return result

        result = await self._limiter.run(run, priority=priority)
        logger.info(
            "Embedding completed — kind=%s priority=%s items=%d wait_ms=%d infer_ms=%d",
            kind,
            priority_label,
            item_count,
            wait_ms,
            infer_ms,
            extra={
                "event_name": "embedding.completed",
                "event_fields": {
                    "kind": kind,
                    "priority": priority_label,
                    "items": item_count,
                    "wait_ms": wait_ms,
                    "infer_ms": infer_ms,
                    "shared_hit": False,
                },
            },
        )
        return result

    async def encode(
        self,
        texts: str | Sequence[str],
        *,
        priority: int = EMBEDDING_PRIORITY_INTERACTIVE,
    ):
        cache = _interaction_embedding_cache.get()
        cache_key = normalize_query_cache_key(texts) if cache is not None else None
        if cache is None or cache_key is None:
            return await self._encode_uncached(texts, priority=priority)

        shared = cache.get(cache_key)
        if shared is not None and shared.task.done():
            if shared.task.cancelled() or shared.task.exception() is not None:
                cache.pop(cache_key, None)
                shared = None
            else:
                logger.debug(
                    "Reused interaction query embedding",
                    extra={
                        "event_name": "embedding.cache_hit",
                        "event_fields": {"kind": "query", "shared_hit": True},
                    },
                )
                return shared.task.result()

        is_follower = shared is not None
        if shared is None:
            task = asyncio.create_task(
                self._encode_uncached(cache_key, priority=priority),
                name="shinai-shared-query-embed",
            )
            task.add_done_callback(_consume_shared_task_exception)
            shared = _SharedEncode(task=task)
            cache[cache_key] = shared

        shared.waiters += 1
        try:
            result = await asyncio.shield(shared.task)
        except asyncio.CancelledError:
            shared.waiters -= 1
            if shared.waiters == 0 and not shared.task.done():
                if cache.get(cache_key) is shared:
                    cache.pop(cache_key, None)
                shared.task.cancel()
            raise
        except BaseException:
            shared.waiters -= 1
            if cache.get(cache_key) is shared:
                cache.pop(cache_key, None)
            raise
        else:
            shared.waiters -= 1
            if is_follower:
                logger.debug(
                    "Shared in-flight interaction query embedding",
                    extra={
                        "event_name": "embedding.cache_hit",
                        "event_fields": {"kind": "query", "shared_hit": True},
                    },
                )
            return result

    async def encode_background(self, texts: str | Sequence[str]):
        if isinstance(texts, str) or self.batch_size <= 0 or len(texts) <= self.batch_size:
            return await self.encode(texts, priority=EMBEDDING_PRIORITY_BACKGROUND)

        # Re-acquire the priority limiter per inference batch so interactive queries
        # preempt long background batches without splitting downstream bulk writes.
        chunks = []
        for offset in range(0, len(texts), self.batch_size):
            chunk = texts[offset : offset + self.batch_size]
            chunks.append(await self.encode(chunk, priority=EMBEDDING_PRIORITY_BACKGROUND))
        return _combine_batch_results(chunks)

    async def close(self) -> None:
        await self._limiter.close()
        with self._model_lock:
            self._model = None
        gc.collect()


async def encode_embedding(service: Any, texts: str | Sequence[str], *, background: bool = False) -> Any:
    """Invoke ``service`` with background priority when supported, keeping test doubles compatible."""
    if background:
        bg_fn = getattr(service, "encode_background", None)
        if callable(bg_fn):
            return await bg_fn(texts)
    return await service.encode(texts)


_service: EmbeddingService | None = None
_service_lock = threading.Lock()


def get_embedding_service() -> EmbeddingService:
    global _service
    if _service is None:
        with _service_lock:
            if _service is None:
                settings = get_settings().embedding
                _service = EmbeddingService(
                    settings.model,
                    max_concurrency=settings.max_concurrency,
                    batch_size=settings.batch_size,
                    cpu_threads=settings.cpu_threads,
                )
    return _service


async def close_embedding_service() -> None:
    global _service
    service = _service
    _service = None
    if service is not None:
        await service.close()
