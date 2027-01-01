"""Cosine relevance and diversity ranking for semantic lookup."""

from __future__ import annotations

import asyncio
from typing import Any

MAX_COSINE_DISTANCE = 2.0


def within_distance(score: float, max_cosine_distance: float) -> bool:
    """Qdrant cosine scores increase with similarity."""
    return score >= 1.0 - max_cosine_distance


def cosine_similarities(query_embedding: Any, matrix: Any) -> Any:
    """Cosine similarity between one vector and each row of ``matrix``.

    For unit-normalised embeddings this is a plain dot product; the vectors are
    normalised defensively so the result stays correct regardless.
    """
    import numpy as np

    rows = np.asarray(matrix, dtype=np.float64)
    query = np.asarray(query_embedding, dtype=np.float64).reshape(-1)
    if rows.ndim != 2 or 0 in rows.shape:
        return np.zeros(0, dtype=np.float64)

    rows = rows / np.clip(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12, None)
    query = query / max(float(np.linalg.norm(query)), 1e-12)
    return rows @ query


def select_mmr_indices(
    query_embedding: Any,
    candidate_embeddings: Any,
    limit: int,
    *,
    lambda_param: float = 0.65,
    relevance_bonus: list[float] | None = None,
) -> list[int]:
    """Maximal Marginal Relevance, returning selected candidate indices.

    Balances relevance to the query against redundancy among the picks. The
    diversity term is computed against the whole candidate set at once rather
    than by re-scanning the selected list per candidate, which keeps the cost
    linear in candidates per selected item.
    """
    import numpy as np

    candidates = np.asarray(candidate_embeddings, dtype=np.float64)
    if candidates.ndim != 2 or 0 in candidates.shape or limit <= 0:
        return []

    query = np.asarray(query_embedding, dtype=np.float64).reshape(-1)

    # Embeddings are unit-normalised, so a dot product is the cosine
    # similarity; normalising defensively keeps this correct if that ever
    # stops holding.
    candidates = candidates / np.clip(np.linalg.norm(candidates, axis=1, keepdims=True), 1e-12, None)
    query = query / max(float(np.linalg.norm(query)), 1e-12)

    relevance = candidates @ query
    if relevance_bonus is not None:
        relevance += relevance_bonus
    similarity = candidates @ candidates.T

    total = candidates.shape[0]
    limit = min(limit, total)
    selected: list[int] = []
    # Running max similarity from each candidate to anything already selected.
    redundancy = np.zeros(total, dtype=np.float64)
    available = np.ones(total, dtype=bool)

    for _ in range(limit):
        scores = lambda_param * relevance - (1.0 - lambda_param) * redundancy
        scores[~available] = -np.inf
        best = int(np.argmax(scores))
        if not np.isfinite(scores[best]):
            break
        selected.append(best)
        available[best] = False
        redundancy = np.maximum(redundancy, similarity[best])

    return selected


async def select_mmr_indices_async(
    query_embedding: Any,
    candidate_embeddings: Any,
    limit: int,
    *,
    lambda_param: float = 0.65,
    relevance_bonus: list[float] | None = None,
) -> list[int]:
    """Run MMR off the event loop; candidate pools can reach several hundred."""
    return await asyncio.to_thread(
        select_mmr_indices,
        query_embedding,
        candidate_embeddings,
        limit,
        lambda_param=lambda_param,
        relevance_bonus=relevance_bonus,
    )
