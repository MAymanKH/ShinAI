"""
Memory Lookup Tool

Provides the bot with an explicit tool to query its long-term memory
with fine-grained filters
"""

import asyncio
import json
import time

from shin_ai.services.embeddings import get_embedding_service
from shin_ai.settings import get_settings
from shin_ai.utils.db import collection_count
from shin_ai.utils.logger_config import logger
from shin_ai.utils.memory import _get_memory_collection
from shin_ai.utils.memory_lookup_filters import (
    build_filter_summary,
    build_memory_where_filter,
    fetch_newest_memories,
    memory_chat_filter,
    sort_memory_results_by_timestamp,
)
from shin_ai.utils.similarity import (
    select_mmr_indices_async,
    within_distance,
)


async def _batch_fetch_surrounding(
    results: list[dict],
    num_surrounding: int = 3,
) -> None:
    """Batch-fetch surrounding interactions by grouping same-chat results."""
    if not results:
        return

    # Group results by (platform, chat) so we can do one query per group
    groups: dict[tuple, list[dict]] = {}
    for r in results:
        key = (r.get("platform") or "", r.get("chat_id") or r.get("chat_title") or "")
        if key not in groups:
            groups[key] = []
        groups[key].append(r)

    tasks = []
    max_queries = 5

    for _key, group_results in groups.items():
        if len(tasks) >= max_queries:
            break

        platform = group_results[0].get("platform")
        chat_id = group_results[0].get("chat_id")
        chat_title = group_results[0].get("chat_title")
        user_id = group_results[0].get("user_id")

        # Compute covering time range
        epochs = [r.get("timestamp_epoch", 0) for r in group_results]
        min_epoch = min(epochs)
        max_epoch = max(epochs)

        clauses = []
        if platform and platform != "Unknown":
            clauses.append({"platform": {"$eq": platform}})
        if chat_id and chat_id != "Unknown":
            clauses.append({"chat_id": {"$eq": chat_id}})
        elif chat_title and chat_title != "Unknown":
            clauses.append({"chat_title": {"$eq": chat_title}})
        elif user_id and user_id != "Unknown":
            clauses.append({"user_id": {"$eq": user_id}})

        window = 86400
        if min_epoch:
            clauses.append({"timestamp": {"$gte": min_epoch - window}})
        if max_epoch:
            clauses.append({"timestamp": {"$lte": max_epoch + window}})

        if clauses:
            where_filter = clauses[0] if len(clauses) == 1 else {"$and": clauses}
            tasks.append(_fetch_context_chunk(where_filter, group_results, num_surrounding))

    if tasks:
        await asyncio.gather(*tasks)


async def _fetch_context_chunk(
    where_filter: dict,
    results: list[dict],
    num_surrounding: int,
) -> None:
    """Fetch surrounding context for a group of results sharing a chat."""
    try:
        chunk_results = await asyncio.to_thread(
            _get_memory_collection().get,
            where=where_filter,
            limit=500,
            include=["documents", "metadatas"],
        )

        docs = chunk_results.get("documents") or []
        metas = chunk_results.get("metadatas") or []

        candidates = []
        for doc, meta in zip(docs, metas, strict=False):
            if not meta:
                continue
            candidates.append(
                {
                    "timestamp": meta.get("timestamp", 0),
                    "date_string": meta.get("date_string", "Unknown"),
                    "username": meta.get("username", "Unknown"),
                    "text": doc,
                }
            )

        candidates.sort(key=lambda x: x["timestamp"])

        for result in results:
            target_ts = result.get("timestamp_epoch", 0)
            if not target_ts or not candidates:
                result["surrounding_interactions"] = []
                continue

            closest_idx = 0
            min_diff = float("inf")
            for i, cand in enumerate(candidates):
                diff = abs(cand["timestamp"] - target_ts)
                if diff < min_diff:
                    min_diff = diff
                    closest_idx = i

            start_idx = max(0, closest_idx - num_surrounding)
            end_idx = min(len(candidates), closest_idx + num_surrounding + 1)

            surrounding = []
            for i in range(start_idx, end_idx):
                cand = candidates[i]
                surrounding.append(
                    {
                        "timestamp": cand["date_string"],
                        "username": cand["username"],
                        "text": cand["text"],
                        "is_result_interaction": (i == closest_idx),
                    }
                )
            result["surrounding_interactions"] = surrounding
    except Exception as e:
        logger.error("Failed to fetch batch surrounding context: %s", e, exc_info=True)
        for result in results:
            result.setdefault("surrounding_interactions", [])


# Core lookup function
async def memory_lookup_tool(
    keywords: str | None = None,
    usernames: list[str] | None = None,
    chat_titles: list[str] | None = None,
    platform: str | None = None,
    time_start: str | None = None,
    time_end: str | None = None,
    limit: int = 4,
    include_surrounding: bool = False,
    all_chats: bool = False,
    *,
    chat_scope: tuple[str, int | str] | None = None,
) -> str:
    """
    Search the bot's long-term memory with optional filters.

    At least one filter parameter must be provided.
    Returns a JSON string with the matching memories or an error object.
    """
    started = time.monotonic()

    # Validation
    if not any((keywords, usernames, chat_titles, platform, time_start, time_end, chat_scope)):
        return json.dumps(
            {
                "error": "At least one filter parameter must be provided (keywords, usernames, chat_titles, platform, or time_start)."
            },
            ensure_ascii=False,
        )

    # Clamp limit
    limit = max(1, min(limit, 8))
    effective_scope = None if all_chats else chat_scope

    try:
        base_filter = build_memory_where_filter(
            usernames=usernames,
            chat_titles=chat_titles,
            platform=platform,
            time_start=time_start,
            time_end=time_end,
        )
        where_filter = base_filter
        if effective_scope:
            scope = memory_chat_filter(*effective_scope)
            where_filter = {"$and": [scope, base_filter]} if base_filter else scope

        used_cross_chat_fallback = False

        async def _run_lookup(active_filter: dict | None) -> list[dict]:
            if keywords:
                return await _lookup_with_keywords(
                    keywords, active_filter, limit, fallback_metadata=bool(usernames or chat_titles)
                )
            return await _lookup_metadata_only(active_filter, limit)

        results = await _run_lookup(where_filter)
        if not results and effective_scope and (keywords or usernames):
            used_cross_chat_fallback = True
            results = await _run_lookup(base_filter)

        scope_label = (
            "cross_chat_fallback"
            if used_cross_chat_fallback
            else ("current_chat" if effective_scope else "cross_chat")
        )
        active_filters = sorted(
            build_filter_summary(keywords, usernames, chat_titles, platform, time_start, time_end)
        )

        if not results:
            duration_ms = round((time.monotonic() - started) * 1_000)
            logger.info(
                "Memory lookup finished — mode=%s scope=%s results=0 duration_ms=%d filters=%s",
                "keywords" if keywords else "metadata_only",
                scope_label,
                duration_ms,
                ",".join(active_filters) or "none",
                extra={
                    "event_name": "memory.lookup",
                    "event_fields": {
                        "mode": "keywords" if keywords else "metadata_only",
                        "scope": scope_label,
                        "filters": active_filters,
                        "result_count": 0,
                        "surrounding_count": 0,
                        "duration_ms": duration_ms,
                    },
                },
            )
            return json.dumps(
                {
                    "query_filters": build_filter_summary(
                        keywords, usernames, chat_titles, platform, time_start, time_end
                    ),
                    "results": [],
                    "message": "No memories matched the given filters.",
                },
                ensure_ascii=False,
            )

        if include_surrounding:
            await _batch_fetch_surrounding(results[:2], num_surrounding=1)
        seen_text = {r["text"] for r in results}
        surrounding_count = 0
        for r in results:
            r["text"] = r["text"][:700]
            r.pop("timestamp_epoch", None)
            if "surrounding_interactions" in r:
                neighbors = []
                for neighbor in r["surrounding_interactions"]:
                    if neighbor["text"] not in seen_text:
                        seen_text.add(neighbor["text"])
                        neighbor["text"] = neighbor["text"][:500]
                        neighbors.append(neighbor)
                r["surrounding_interactions"] = neighbors
                surrounding_count += len(neighbors)

        payload = json.dumps(
            {
                "query_filters": build_filter_summary(
                    keywords, usernames, chat_titles, platform, time_start, time_end
                ),
                "count": len(results),
                "results": results,
            },
            ensure_ascii=False,
        )
        duration_ms = round((time.monotonic() - started) * 1_000)
        logger.info(
            "Memory lookup finished — mode=%s scope=%s results=%d neighbors=%d chars=%d duration_ms=%d filters=%s",
            "keywords" if keywords else "metadata_only",
            scope_label,
            len(results),
            surrounding_count,
            len(payload),
            duration_ms,
            ",".join(active_filters) or "none",
            extra={
                "event_name": "memory.lookup",
                "event_fields": {
                    "mode": "keywords" if keywords else "metadata_only",
                    "scope": scope_label,
                    "filters": active_filters,
                    "result_count": len(results),
                    "surrounding_count": surrounding_count,
                    "response_chars": len(payload),
                    "duration_ms": duration_ms,
                },
            },
        )
        return payload

    except Exception as e:
        logger.error("Memory lookup tool failed: %s", e, exc_info=True)
        return json.dumps({"error": f"Memory lookup failed: {e!s}"}, ensure_ascii=False)


async def _lookup_with_keywords(
    keywords: str,
    where_filter: dict | None,
    limit: int,
    *,
    fallback_metadata: bool = False,
) -> list[dict]:
    """Rank the best matches across the full filtered corpus."""
    import numpy as np

    normalized = " ".join((keywords or "").split())
    if not normalized:
        return await _lookup_metadata_only(where_filter, limit) if fallback_metadata else []
    collection = await asyncio.to_thread(_get_memory_collection)
    count = await collection_count(collection)
    if count is not None and count <= 0:
        return []

    query_emb = await get_embedding_service().encode(f"query: {normalized}")
    query_emb_list = query_emb.tolist()
    n_results = min(limit * 3, count) if count is not None else limit * 3
    results = await asyncio.to_thread(
        collection.query,
        query_embeddings=[query_emb_list],
        where=where_filter,
        n_results=n_results,
        include=["documents", "distances", "embeddings", "metadatas"],
    )
    docs = results.get("documents", [[]])[0]
    dists = results.get("distances", [[]])[0]
    embs = results.get("embeddings", [[]])[0]
    metadata = results.get("metadatas", [[]])[0]
    filtered = [
        (doc, emb, meta or {})
        for doc, dist, emb, meta in zip(docs, dists, embs, metadata, strict=False)
        if within_distance(dist, get_settings().retrieval.lookup_max_distance)
    ]
    if not filtered:
        return await _lookup_metadata_only(where_filter, limit) if fallback_metadata else []

    f_docs, f_embs, f_metas = zip(*filtered, strict=False)
    selected = await select_mmr_indices_async(query_emb_list, np.array(f_embs), limit)
    return sort_memory_results_by_timestamp([(f_docs[i], f_metas[i]) for i in selected])


async def _lookup_metadata_only(
    where_filter: dict | None,
    limit: int,
) -> list[dict]:
    """Retrieve the newest memories matching metadata filters, sorted newest-to-oldest."""
    if where_filter is None:
        return []

    try:
        pairs = await fetch_newest_memories(_get_memory_collection(), where_filter, limit)
        return sort_memory_results_by_timestamp(pairs)
    except Exception as e:
        logger.error("ChromaDB metadata-only get() failed: %s", e, exc_info=True)
        return []


# Tool schema (OpenAI function-calling format)
# Used by Groq, Cerebras, OpenRouter, and Local LLM providers.

MEMORY_LOOKUP_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "memory_lookup_tool",
        "description": (
            "Search the bot's long-term conversation memory with flexible filters. "
            "The bot already receives relevant long-term memory in the <long_term_memory> "
            "context section. Use this tool ONLY when the injected memories are insufficient "
            "and you need additional results, specific filters (username, chat title, platform, "
            "time range), or surrounding context that the injected section does not provide."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "keywords": {
                    "type": "string",
                    "description": (
                        "Free-text keywords for semantic similarity search across memory content. "
                        "Use this to find memories about a specific topic or containing specific phrases."
                    ),
                },
                "usernames": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Filter by usernames or WhatsApp phone numbers. "
                        "Examples: ['ahmed', 'john_doe'] or ['+201234567890']. "
                        "Matches stored usernames and display names. Older records may require the original case."
                    ),
                },
                "chat_titles": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Filter by chat or group titles. "
                        "Examples: ['Dev Team', 'Family Group']. "
                        "Older records may require the original case."
                    ),
                },
                "platform": {
                    "type": "string",
                    "enum": ["telegram", "whatsapp", "discord"],
                    "description": "Filter by messaging platform.",
                },
                "time_start": {
                    "type": "string",
                    "description": (
                        "Start of time range in ISO 8601 format (e.g. '2025-01-15' or '2025-01-15T14:30:00'). "
                        "Only memories from this time onward will be returned."
                    ),
                },
                "time_end": {
                    "type": "string",
                    "description": (
                        "End of time range in ISO 8601 format (e.g. '2025-01-20' or '2025-01-20T23:59:59'). "
                        "Only memories up to this time will be returned."
                    ),
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of results to return. Defaults to 4. Max 8.",
                },
                "include_surrounding": {
                    "type": "boolean",
                    "description": "Include a few neighboring exchanges when needed to understand a match.",
                },
                "all_chats": {
                    "type": "boolean",
                    "description": "Set true to search across all chats and platforms instead of preferring the current chat first.",
                },
            },
            "required": [],
        },
    },
}
