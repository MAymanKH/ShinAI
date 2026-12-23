import asyncio

from shin_ai.services.embeddings import get_embedding_service
from shin_ai.utils.db import collection_count, get_chroma_client

# Lazy-initialized to avoid loading the model at import time
_collection = None


def _get_collection():
    global _collection
    if _collection is None:
        _collection = get_chroma_client().get_or_create_collection("style_group")
    return _collection


async def get_style_examples(query: str, k: int = 10) -> list[str]:
    normalized = " ".join((query or "").split())
    if not normalized or k <= 0:
        return []
    collection = await asyncio.to_thread(_get_collection)
    count = await collection_count(collection)
    if count is not None and count <= 0:
        return []
    q_emb = (await get_embedding_service().encode(f"query: {normalized}")).tolist()
    n_results = min(k, count) if count is not None else k
    res = await asyncio.to_thread(
        collection.query,
        query_embeddings=[q_emb],
        n_results=n_results,
    )
    docs = res.get("documents") or []
    return docs[0] if docs else []
