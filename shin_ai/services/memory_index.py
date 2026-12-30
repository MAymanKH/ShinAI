"""Index durable memories in a separate Qdrant process."""

from __future__ import annotations

import asyncio
import time
import uuid

import httpx
import orjson

from shin_ai.services.embeddings import get_embedding_service
from shin_ai.settings import EmbeddingSpec, MemorySettings, get_settings
from shin_ai.utils.db import Memory, MemoryArchive, get_archive
from shin_ai.utils.logger_config import logger
from shin_ai.utils.memory_lookup_filters import parse_timestamp_epoch

_FIELDS = {
    "platform": "keyword",
    "chat_id": "keyword",
    "chat_type": "keyword",
    "username": "keyword",
    "username_normalized": "keyword",
    "display_name_normalized": "keyword",
    "first_name_normalized": "keyword",
    "chat_title": "keyword",
    "chat_title_normalized": "keyword",
    "timestamp": "integer",
}
_RETRY_SECONDS = 30
_EMBEDDING_SPEC_KEY = "embedding_spec"


def point_id(key: str) -> str:
    # Legacy IDs need not be valid UUIDs. Retries always address the same point.
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "shinai:memory:" + key))


def _payload(record: Memory) -> dict:
    meta = record.metadata
    payload = {key: meta[key] for key in _FIELDS if key != "timestamp" and key in meta}
    payload["memory_id"] = record.id
    if (epoch := parse_timestamp_epoch(meta.get("timestamp"))) is not None:
        payload["timestamp"] = epoch
    return payload


class QdrantIndex:
    def __init__(
        self,
        settings: MemorySettings,
        spec: EmbeddingSpec | None = None,
        *,
        transport=None,
    ):
        self.client = httpx.AsyncClient(
            base_url=f"{settings.qdrant_url}/collections/{settings.collection}/",
            headers={"api-key": settings.api_key} if settings.api_key else {},
            timeout=settings.timeout_seconds,
            trust_env=False,
            transport=transport,
        )
        self.spec = spec
        self.timeout = settings.timeout_seconds
        self.retry_at = 0.0
        self._validated: tuple[int, EmbeddingSpec] | None = None
        self._indexes_ready = False
        self._setup = asyncio.Lock()

    @property
    def available(self) -> bool:
        return time.monotonic() >= self.retry_at

    def _resolve_spec(self, spec: EmbeddingSpec | None) -> EmbeddingSpec:
        resolved = spec if spec is not None else self.spec
        if resolved is None:
            raise ValueError("Embedding specification is required to validate Qdrant collection")
        return resolved

    @staticmethod
    def _validate_collection_info(
        info: dict,
        *,
        dimension: int | None,
        spec: EmbeddingSpec,
        require_spec: bool = True,
    ) -> None:
        config = info.get("config") or {}
        params = (config.get("params") or {}).get("vectors")
        expected_dim = dimension if dimension is not None else spec.truncate_dim
        if (
            not isinstance(params, dict)
            or params.get("distance") != "Cosine"
            or (expected_dim is not None and params.get("size") != expected_dim)
        ):
            raise ValueError("Qdrant collection must match the archive dimension and use Cosine")
        metadata = config.get("metadata")
        raw_spec = metadata.get(_EMBEDDING_SPEC_KEY) if isinstance(metadata, dict) else None
        if raw_spec is None:
            if require_spec:
                raise ValueError(
                    "Qdrant collection lacks persisted embedding_spec metadata. "
                    "Point memory.collection to a fresh collection name and run rebuild "
                    "(when SQLite provenance is verified) or reembed."
                )
            return
        if EmbeddingSpec.from_dict(raw_spec) != spec:
            raise ValueError(
                "Qdrant collection embedding_spec differs from active embedding configuration. "
                "Point memory.collection to a fresh collection name and run rebuild or reembed."
            )

    async def _request(self, method, path, body=None, *, allowed=()):
        if not self.available:
            raise ConnectionError("Qdrant retry cooldown")
        try:
            async with asyncio.timeout(self.timeout):
                content = orjson.dumps(body, option=orjson.OPT_SERIALIZE_NUMPY) if body is not None else None
                response = await self.client.request(
                    method, path, content=content, headers={"Content-Type": "application/json"}
                )
                if response.status_code in allowed:
                    return None
                response.raise_for_status()
                return response.json()["result"]
        except Exception:
            self._validated = None
            self._indexes_ready = False
            self.retry_at = time.monotonic() + _RETRY_SECONDS
            raise

    async def ensure_collection(self, dimension: int, *, spec: EmbeddingSpec | None = None) -> None:
        expected_spec = self._resolve_spec(spec)
        if self._validated == (dimension, expected_spec) and self._indexes_ready:
            return
        async with self._setup:
            if self._validated == (dimension, expected_spec) and self._indexes_ready:
                return
            info = await self._request("GET", "", allowed=(404,))
            if info is None:
                await self._request(
                    "PUT",
                    "",
                    {
                        "vectors": {"size": dimension, "distance": "Cosine", "on_disk": True},
                        "metadata": {_EMBEDDING_SPEC_KEY: expected_spec.to_dict()},
                    },
                    allowed=(409,),
                )
                info = await self._request("GET", "")
            self._validate_collection_info(info, dimension=dimension, spec=expected_spec)
            for key, kind in _FIELDS.items():
                if key not in info["payload_schema"]:
                    await self._request("PUT", "index?wait=true", {"field_name": key, "field_schema": kind})
            self._validated = (dimension, expected_spec)
            self._indexes_ready = True

    async def ensure_search_collection(self, dimension: int, *, spec: EmbeddingSpec | None = None) -> None:
        if not self.available:
            raise ConnectionError("Qdrant retry cooldown")
        expected_spec = self._resolve_spec(spec)
        if self._validated == (dimension, expected_spec):
            return
        async with self._setup:
            if self._validated == (dimension, expected_spec):
                return
            info = await self._request("GET", "", allowed=(404,))
            if info is None:
                raise ValueError("Qdrant collection does not exist. Run sync or rebuild before searching.")
            self._validate_collection_info(info, dimension=dimension, spec=expected_spec)
            self._validated = (dimension, expected_spec)

    async def ensure_fresh_collection(
        self, expected_dimension: int | None = None, *, spec: EmbeddingSpec | None = None
    ) -> None:
        expected_spec = self._resolve_spec(spec)
        info = await self._request("GET", "", allowed=(404,))
        if info is None:
            return
        counted = await self._request("POST", "points/count", {"exact": True})
        if counted["count"] > 0:
            raise ValueError(
                "Qdrant collection already contains points. Set memory.collection to a fresh collection name before reembedding."
            )
        self._validate_collection_info(info, dimension=expected_dimension, spec=expected_spec)

    async def verify_collection(
        self, dimension: int | None, expected_count: int, *, spec: EmbeddingSpec | None = None
    ) -> None:
        expected_spec = self._resolve_spec(spec)
        info = await self._request("GET", "", allowed=(404,))
        if info is None:
            if expected_count > 0:
                raise ValueError("Qdrant collection does not exist. Run sync or rebuild before verifying.")
            return
        self._validate_collection_info(
            info,
            dimension=dimension,
            spec=expected_spec,
            require_spec=expected_count > 0 or dimension is not None,
        )
        counted = await self._request("POST", "points/count", {"exact": True})
        if counted["count"] != expected_count:
            raise ValueError(
                "Qdrant point count differs from archive. Run rebuild against a fresh collection."
            )

    async def upsert(
        self, records: list[Memory], vectors: dict[str, bytes], *, spec: EmbeddingSpec | None = None
    ) -> None:
        import numpy as np

        await self.ensure_collection(len(vectors[records[0].id]) // 4, spec=spec)
        points = [
            {
                "id": point_id(row.id),
                "vector": np.frombuffer(vectors[row.id], dtype="<f4"),
                "payload": _payload(row),
            }
            for row in records
        ]
        result = await self._request("PUT", "points?wait=true", {"points": points})
        if result["status"] != "completed":
            raise RuntimeError("Qdrant did not confirm the upsert")

    async def verify_ids(self, ids: list[str]) -> None:
        expected = {point_id(key): key for key in ids}
        points = await self._request(
            "POST", "points", {"ids": list(expected), "with_payload": ["memory_id"], "with_vector": False}
        )
        if {point["id"]: point["payload"]["memory_id"] for point in points} != expected:
            raise ValueError("Qdrant points differ from archive IDs. Run rebuild against a fresh collection.")

    async def search(
        self,
        vector: list[float],
        where: dict | None,
        limit: int,
        *,
        spec: EmbeddingSpec | None = None,
    ) -> list[tuple[str, float]]:
        await self.ensure_search_collection(len(vector), spec=spec)
        body = {"query": vector, "limit": limit, "with_payload": ["memory_id"]}
        if where:
            body["filter"] = where
        result = await self._request("POST", "points/query", body)
        return [
            (hit["payload"]["memory_id"], hit["score"])
            for hit in result["points"]
            if "memory_id" in hit.get("payload", {})
        ]


async def index_batch(archive: MemoryArchive, index: QdrantIndex, limit: int = 128) -> int:
    records = await asyncio.to_thread(archive.pending, limit)
    if not records:
        return 0
    dimension = await asyncio.to_thread(archive.indexed_dimension)
    vectors = {row.id: row.vector for row in records if row.vector is not None}
    if vectors and dimension is None:
        raise ValueError("Archive has cached vectors without an embedding specification")
    missing = [row for row in records if row.vector is None]
    if missing:
        import numpy as np

        # Sort missing passages longest-first so chunked background encoding minimizes padding.
        missing.sort(key=lambda row: len(row.passage), reverse=True)
        texts = [row.passage for row in missing]
        encoded = await get_embedding_service().encode_document(texts[0] if len(texts) == 1 else texts)
        matrix = np.atleast_2d(np.asarray(encoded, dtype="<f4"))
        if matrix.ndim != 2 or not np.isfinite(matrix).all() or (np.linalg.norm(matrix, axis=1) == 0).any():
            raise ValueError("Invalid memory embedding")
        fresh = {row.id: vector.tobytes() for row, vector in zip(missing, matrix, strict=True)}
        await asyncio.to_thread(archive.cache_vectors, fresh)
        vectors.update(fresh)
        if dimension is None:
            dimension = matrix.shape[1]
    if dimension and any(len(v) != dimension * 4 for v in vectors.values()):
        raise ValueError("Stored vector dimension mismatch")
    await index.upsert(records, vectors, spec=archive.spec)
    await asyncio.to_thread(archive.acknowledge, list(vectors))
    logger.info("Indexed %d memories", len(records), extra={"event_name": "memory.indexed"})
    return len(records)


_index: QdrantIndex | None = None
_worker: asyncio.Task | None = None
_wakeup: asyncio.Event | None = None


def get_index() -> QdrantIndex:
    global _index
    if _index is None:
        settings = get_settings()
        _index = QdrantIndex(settings.memory, settings.embedding.spec)
    return _index


async def _run(wakeup: asyncio.Event) -> None:
    while True:
        wakeup.clear()
        try:
            if await index_batch(get_archive(), get_index()):
                continue
        except Exception as error:
            logger.warning(
                "Memory indexing deferred (%s), retrying in %ds",
                type(error).__name__,
                _RETRY_SECONDS,
                exc_info=False,
                extra={"event_name": "memory.index_deferred"},
            )
            await asyncio.sleep(_RETRY_SECONDS)
            continue
        # Also pick up imports and writes from other processes.
        try:
            await asyncio.wait_for(wakeup.wait(), timeout=_RETRY_SECONDS)
        except TimeoutError:
            pass


def start_indexer() -> None:
    global _worker, _wakeup
    if _worker is None or _worker.done():
        _wakeup = asyncio.Event()
        _worker = asyncio.create_task(_run(_wakeup), name="shinai-memory-index")


def wake_indexer() -> None:
    if _wakeup is not None:
        _wakeup.set()


async def stop_indexer() -> None:
    global _worker, _wakeup, _index
    if _worker is not None:
        _worker.cancel()
        await asyncio.gather(_worker, return_exceptions=True)
        _worker = _wakeup = None
    if _index is not None:
        await _index.client.aclose()
        _index = None
