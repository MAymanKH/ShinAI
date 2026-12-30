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
from typing import Any, Literal

from shin_ai.services.native_work import NativeWorkLimiter
from shin_ai.settings import EmbeddingSettings, get_settings, is_e5_embedding_model
from shin_ai.utils.logger_config import logger

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

EMBEDDING_PRIORITY_INTERACTIVE = 0
EMBEDDING_PRIORITY_BACKGROUND = 10

EmbeddingRole = Literal["query", "document"]

_QUERY_PROMPT_CANDIDATES = ("query", "SearchQuery", "search_query", "retrieval_query")
_DOCUMENT_PROMPT_CANDIDATES = ("document", "Document", "passage", "corpus", "retrieval_document")

ModelFactory = Callable[[EmbeddingSettings], Any]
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


def _strip_legacy_prefix(text: str, prefix: str) -> str:
    stripped = text.lstrip()
    if stripped.lower().startswith(prefix):
        return stripped[len(prefix) :].lstrip()
    return text


def _is_multimodal_embeddinggemma(model_name: str) -> bool:
    name = model_name.strip().lower().rsplit("/", 1)[-1]
    return name.startswith("embeddinggemma-2")


def build_model_load_kwargs(settings: EmbeddingSettings) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if settings.truncate_dim is not None:
        kwargs["truncate_dim"] = settings.truncate_dim
    if settings.text_only and _is_multimodal_embeddinggemma(settings.model):
        kwargs["config_kwargs"] = {"vision_config": None, "audio_config": None}
    if settings.dtype in ("float32", "bfloat16"):
        kwargs["model_kwargs"] = {"dtype": settings.dtype}
    return kwargs


def _clean_for_role(texts: str | Sequence[str], role: EmbeddingRole) -> str | list[str]:
    legacy = "query:" if role == "query" else "passage:"
    if isinstance(texts, str):
        return _strip_legacy_prefix(texts, legacy)
    return [_strip_legacy_prefix(item, legacy) for item in texts]


def _select_prompt_name(model: Any, role: EmbeddingRole) -> str | None:
    prompts = getattr(model, "prompts", None)
    if not isinstance(prompts, dict) or not prompts:
        return None
    candidates = _QUERY_PROMPT_CANDIDATES if role == "query" else _DOCUMENT_PROMPT_CANDIDATES
    for candidate in candidates:
        if candidate in prompts:
            return candidate
    return None


def _classify_embedding_kind(texts: str | Sequence[str], role: EmbeddingRole) -> tuple[str, int]:
    if role == "query":
        return "query", 1 if isinstance(texts, str) else len(texts)
    return ("passage", 1) if isinstance(texts, str) else ("batch", len(texts))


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


def _apply_max_seq_length(model: Any, max_seq_length: int | None) -> None:
    if max_seq_length is None or not hasattr(model, "max_seq_length"):
        return
    current = getattr(model, "max_seq_length", None)
    if current is None or (
        isinstance(current, int) and not isinstance(current, bool) and current > max_seq_length
    ):
        model.max_seq_length = max_seq_length


def _default_model_factory(settings: EmbeddingSettings):
    from sentence_transformers import SentenceTransformer

    kwargs = build_model_load_kwargs(settings)
    if "model_kwargs" in kwargs and isinstance(kwargs["model_kwargs"].get("dtype"), str):
        import torch

        dtype_name = kwargs["model_kwargs"]["dtype"]
        kwargs["model_kwargs"] = {"dtype": getattr(torch, dtype_name)}
    return SentenceTransformer(settings.model, **kwargs)


async def _offload_to_thread(function, *args):
    return await asyncio.to_thread(function, *args)


def _consume_shared_task_exception(task: asyncio.Task[Any]) -> None:
    if not task.cancelled():
        task.exception()


class EmbeddingService:
    """Loads one model and bounds native inference workspace concurrency."""

    def __init__(
        self,
        settings: EmbeddingSettings,
        *,
        model_factory: ModelFactory | None = None,
        offload: Offload = _offload_to_thread,
        configure_threads: ThreadConfigurer = _configure_torch_cpu_threads,
    ) -> None:
        self.settings = settings
        self._model_factory = model_factory
        self._offload = offload
        self._configure_threads = configure_threads
        self._model = None
        self._model_lock = threading.Lock()
        self._limiter = NativeWorkLimiter(
            settings.max_concurrency,
            task_name="shinai-embedding-inference",
        )

    @property
    def model_name(self) -> str:
        return self.settings.model

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _get_model(self):
        if self._model is not None:
            return self._model
        with self._model_lock:
            if self._model is None:
                self._configure_threads(self.settings.cpu_threads)
                logger.info(
                    "Loading embedding model '%s' (cpu_threads=%s)...",
                    self.settings.model,
                    self.settings.cpu_threads if self.settings.cpu_threads is not None else "default",
                    extra={
                        "event_name": "model.loading",
                        "event_fields": {"cpu_threads": self.settings.cpu_threads},
                    },
                )
                if self._model_factory is not None:
                    model = self._model_factory(self.settings)
                else:
                    model = _default_model_factory(self.settings)
                _apply_max_seq_length(model, self.settings.max_seq_length)
                self._model = model
                effective_max_seq_length = getattr(model, "max_seq_length", None)
                logger.info(
                    "Embedding model '%s' loaded (max_seq_length=%s).",
                    self.settings.model,
                    effective_max_seq_length,
                    extra={
                        "event_name": "model.ready",
                        "event_fields": {
                            "cpu_threads": self.settings.cpu_threads,
                            "max_seq_length": effective_max_seq_length,
                        },
                    },
                )
        return self._model

    def _encode_sync(self, texts: str | Sequence[str], role: EmbeddingRole):
        # Store unit vectors for cosine search and diversity ranking.
        model = self._get_model()
        cleaned = _clean_for_role(texts, role)
        base_kwargs: dict[str, Any] = {
            "batch_size": self.settings.batch_size,
            "show_progress_bar": False,
            "normalize_embeddings": True,
        }
        explicit_prompt = (
            self.settings.query_prompt_name if role == "query" else self.settings.document_prompt_name
        )
        explicit_prefix = self.settings.query_prefix if role == "query" else self.settings.document_prefix
        method_name = "encode_query" if role == "query" else "encode_document"
        role_method = getattr(model, method_name, None)
        encode_fn = role_method if callable(role_method) else model.encode

        # SentenceTransformers resolves `prompt` before `prompt_name` and `default_prompt_name`,
        # so passing `prompt=` overrides any model default without double-applying it.
        if explicit_prompt is not None:
            return encode_fn(cleaned, prompt_name=explicit_prompt, **base_kwargs)
        if explicit_prefix is not None:
            return encode_fn(cleaned, prompt=explicit_prefix, **base_kwargs)

        detected_prompt = _select_prompt_name(model, role)
        if detected_prompt is not None:
            return encode_fn(cleaned, prompt_name=detected_prompt, **base_kwargs)
        if is_e5_embedding_model(self.settings.model):
            prefix = "query: " if role == "query" else "passage: "
            return encode_fn(cleaned, prompt=prefix, **base_kwargs)
        return encode_fn(cleaned, **base_kwargs)

    async def _encode_uncached(
        self,
        texts: str | Sequence[str],
        *,
        priority: int,
        role: EmbeddingRole,
    ) -> Any:
        kind, item_count = _classify_embedding_kind(texts, role)
        priority_label = "background" if priority >= EMBEDDING_PRIORITY_BACKGROUND else "interactive"
        enqueued_at = time.monotonic()
        wait_ms = 0
        infer_ms = 0

        async def run(commit):
            nonlocal wait_ms, infer_ms
            started_at = time.monotonic()
            wait_ms = max(0, round((started_at - enqueued_at) * 1_000))
            commit()
            result = await self._offload(self._encode_sync, texts, role)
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

    async def _encode_cached_query(
        self,
        cache_key: str,
        payload: str,
        *,
        priority: int,
    ):
        cache = _interaction_embedding_cache.get()
        if cache is None:
            return await self._encode_uncached(payload, priority=priority, role="query")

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
                self._encode_uncached(payload, priority=priority, role="query"),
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

    async def encode_query(
        self,
        text: str,
        *,
        priority: int = EMBEDDING_PRIORITY_INTERACTIVE,
    ):
        body = " ".join(_strip_legacy_prefix(text, "query:").split())
        if not body:
            return await self._encode_uncached(text, priority=priority, role="query")
        return await self._encode_cached_query(f"query: {body}", body, priority=priority)

    async def encode_document(
        self,
        texts: str | Sequence[str],
        *,
        priority: int = EMBEDDING_PRIORITY_BACKGROUND,
    ):
        batch_size = self.settings.batch_size
        if isinstance(texts, str) or batch_size <= 0 or len(texts) <= batch_size:
            return await self._encode_uncached(texts, priority=priority, role="document")

        # Re-acquire the priority limiter per inference batch so interactive queries
        # preempt long background batches without splitting downstream bulk writes.
        chunks = [
            await self._encode_uncached(
                texts[offset : offset + batch_size], priority=priority, role="document"
            )
            for offset in range(0, len(texts), batch_size)
        ]
        import numpy as np

        return np.concatenate(chunks, axis=0)

    async def close(self) -> None:
        await self._limiter.close()
        with self._model_lock:
            self._model = None
        gc.collect()


_service: EmbeddingService | None = None
_service_lock = threading.Lock()


def get_embedding_service() -> EmbeddingService:
    global _service
    if _service is None:
        with _service_lock:
            if _service is None:
                _service = EmbeddingService(get_settings().embedding)
    return _service


async def close_embedding_service() -> None:
    global _service
    service = _service
    _service = None
    if service is not None:
        await service.close()
