"""
Memory Lookup Tool

Provides the bot with an explicit tool to query its long-term memory
with fine-grained filters
"""

import asyncio
import json
import time

from shin_ai.services.embeddings import get_embedding_service
from shin_ai.services.memory_index import get_index
from shin_ai.settings import get_settings
from shin_ai.utils.db import get_archive
from shin_ai.utils.logger_config import logger
from shin_ai.utils.memory_lookup_filters import (
    build_filter_summary,
    build_memory_where_filter,
    combine_memory_filters,
    is_memory_visible,
    memory_chat_filter,
    memory_visibility_filter,
    qdrant_visibility_filter,
    same_chat_scope,
    sort_memory_rows_by_timestamp,
)
from shin_ai.utils.similarity import (
    select_mmr_indices_async,
    within_distance,
)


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
    viewer_scope: tuple[str, int | str] | None = None,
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
    effective_viewer_scope = viewer_scope if viewer_scope is not None else chat_scope
    effective_scope = None if all_chats else chat_scope
    sqlite_visibility = memory_visibility_filter(effective_viewer_scope)
    qdrant_visibility = qdrant_visibility_filter(effective_viewer_scope)

    try:
        base_filter = build_memory_where_filter(
            usernames=usernames,
            chat_titles=chat_titles,
            platform=platform,
            time_start=time_start,
            time_end=time_end,
        )
        scoped_filter = combine_memory_filters(
            memory_chat_filter(*effective_scope) if effective_scope else None,
            base_filter,
        )
        current_chat_confined = same_chat_scope(effective_scope, effective_viewer_scope)

        used_cross_chat_fallback = False

        async def _run_lookup(
            active_filter: dict | None,
            *,
            enforce_visibility: bool,
        ) -> list[tuple[str, dict, int]]:
            row_visibility = sqlite_visibility if enforce_visibility else None
            vec_visibility = qdrant_visibility if enforce_visibility else None
            if keywords:
                return await _fetch_keyword_rows(
                    keywords,
                    active_filter,
                    limit,
                    fallback_metadata=bool(usernames or chat_titles),
                    sqlite_visibility=row_visibility,
                    qdrant_visibility=vec_visibility,
                )
            return await _fetch_metadata_rows(active_filter, limit, visibility=row_visibility)

        rows = await _run_lookup(scoped_filter, enforce_visibility=not current_chat_confined)
        if not rows and effective_scope and ((keywords and keywords.strip()) or (usernames and base_filter)):
            used_cross_chat_fallback = True
            rows = await _run_lookup(base_filter, enforce_visibility=True)

        if effective_viewer_scope is not None:
            rows = [row for row in rows if is_memory_visible(row[1], effective_viewer_scope)]

        scope_label = (
            "cross_chat_fallback"
            if used_cross_chat_fallback
            else ("current_chat" if effective_scope else "cross_chat")
        )
        summary = build_filter_summary(keywords, usernames, chat_titles, platform, time_start, time_end)
        active_filters = sorted(summary)
        seen_text = {doc for doc, _, _ in rows}
        results = []
        surrounding_count = 0
        for i, (doc, meta, rowid) in enumerate(rows):
            result = _format_memory_result(doc, meta)
            results.append(result)
            if not include_surrounding or i >= 2:
                continue
            result["surrounding_interactions"] = []
            try:
                neighbors = await asyncio.to_thread(get_archive().neighbors, meta, rowid)
            except Exception:
                logger.exception("Failed to fetch surrounding memories")
                continue
            for neighbor_doc, neighbor_meta in neighbors:
                if not is_memory_visible(neighbor_meta, effective_viewer_scope):
                    continue
                if neighbor_doc in seen_text:
                    continue
                seen_text.add(neighbor_doc)
                result["surrounding_interactions"].append(
                    _format_surrounding_memory(neighbor_doc, neighbor_meta)
                )
                surrounding_count += 1

        response = {"query_filters": summary, "results": results}
        if results:
            response["count"] = len(results)
        else:
            response["message"] = "No memories matched the given filters."
        payload = json.dumps(response, ensure_ascii=False)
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


def _format_memory_result(doc: str, meta: dict) -> dict:
    return {
        "timestamp": meta.get("date_string", meta.get("timestamp", "Unknown")),
        "platform": meta.get("platform", "Unknown"),
        "username": meta.get("username", "Unknown"),
        "user_id": meta.get("user_id", "Unknown"),
        "chat_title": meta.get("chat_title", "Unknown"),
        "chat_id": meta.get("chat_id", "Unknown"),
        "text": doc[:700],
    }


def _format_surrounding_memory(doc: str, meta: dict) -> dict:
    return {
        "timestamp": meta.get("date_string", "Unknown"),
        "username": meta.get("username", "Unknown"),
        "text": doc[:500],
        "is_result_interaction": False,
    }


async def _fetch_keyword_rows(
    keywords: str,
    where_filter: dict | None,
    limit: int,
    *,
    fallback_metadata: bool = False,
    sqlite_visibility: dict | None = None,
    qdrant_visibility: dict | None = None,
) -> list[tuple[str, dict, int]]:
    """Rank the best matches across the full filtered corpus."""
    import numpy as np

    normalized = " ".join((keywords or "").split())
    if not normalized:
        return (
            await _fetch_metadata_rows(where_filter, limit, visibility=sqlite_visibility)
            if fallback_metadata
            else []
        )
    archive = get_archive()
    dimension = await asyncio.to_thread(archive.indexed_dimension)
    if dimension is None:
        return (
            await _fetch_metadata_rows(where_filter, limit, visibility=sqlite_visibility)
            if fallback_metadata
            else []
        )
    qdrant_filter = combine_memory_filters(where_filter, qdrant_visibility)
    sqlite_filter = combine_memory_filters(where_filter, sqlite_visibility)
    search_limit = limit * 6 if sqlite_visibility is not None else limit * 3
    index = get_index()
    try:
        if not index.available:
            raise ConnectionError("Qdrant retry cooldown")
        query = (await get_embedding_service().encode(f"query: {normalized}")).tolist()
        if len(query) != dimension:
            raise ValueError("Query dimension differs from the memory archive")
        hits = await index.search(query, qdrant_filter, search_limit)
    except Exception as error:
        logger.warning(
            "Semantic recall unavailable (%s)",
            type(error).__name__,
            exc_info=False,
            extra={"event_name": "memory.search_unavailable"},
        )
        if fallback_metadata:
            return await _fetch_metadata_rows(where_filter, limit, visibility=sqlite_visibility)
        raise RuntimeError("Semantic memory temporarily unavailable") from None
    gate = get_settings().retrieval.lookup_max_distance
    ids = [key for key, score in hits if within_distance(score, gate)]
    rows = await asyncio.to_thread(archive.candidates, ids, sqlite_filter) if ids else {}
    candidates = [rows[key] for key in ids if key in rows]
    if not candidates:
        return (
            await _fetch_metadata_rows(where_filter, limit, visibility=sqlite_visibility)
            if fallback_metadata
            else []
        )
    matrix = np.array([np.frombuffer(row[3], dtype="<f4") for row in candidates])
    selected = await select_mmr_indices_async(query, matrix, limit)
    return sort_memory_rows_by_timestamp([candidates[i][:3] for i in selected])


async def _fetch_metadata_rows(
    where_filter: dict | None,
    limit: int,
    *,
    visibility: dict | None = None,
) -> list[tuple[str, dict, int]]:
    if not where_filter:
        return []
    effective_filter = combine_memory_filters(where_filter, visibility)
    return await asyncio.to_thread(get_archive().newest, effective_filter, limit)


# Tool schema (OpenAI function-calling format)
# Used by Groq, Cerebras, OpenRouter, and Local LLM providers.

MEMORY_LOOKUP_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "memory_lookup_tool",
        "description": (
            "Search the bot's long-term conversation memory with flexible filters "
            "(keywords, usernames, chat titles, platform, time range, or surrounding context). "
            "Use this when past conversations, people, or named groups matter and are not "
            "already visible in <conversation>. Results are limited to the current chat and "
            "public group chats."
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
                    "description": (
                        "Set true to search across the current chat and public group chats on all "
                        "platforms instead of preferring the current chat first."
                    ),
                },
            },
            "required": [],
        },
    },
}
