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
    clean_memory_names,
    memory_chat_filter,
    parse_timestamp_epoch,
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
) -> str:
    """
    Search the bot's long-term memory with optional filters.

    At least one filter parameter must be provided.
    Returns a JSON string with the matching memories or an error object.
    """
    started = time.monotonic()

    if keywords is not None and not isinstance(keywords, str):
        return json.dumps({"error": "keywords must be text."})
    if usernames is not None and (
        not isinstance(usernames, (list, tuple)) or not all(isinstance(v, str) for v in usernames)
    ):
        return json.dumps({"error": "usernames must be a list of text values."})
    if chat_titles is not None and (
        not isinstance(chat_titles, (list, tuple)) or not all(isinstance(v, str) for v in chat_titles)
    ):
        return json.dumps({"error": "chat_titles must be a list of text values."})
    if platform is not None and not isinstance(platform, str):
        return json.dumps({"error": "platform must be text."})
    if time_start is not None and not isinstance(time_start, str):
        return json.dumps({"error": "time_start must be text."})
    if time_end is not None and not isinstance(time_end, str):
        return json.dumps({"error": "time_end must be text."})

    keywords = " ".join((keywords or "").split())
    clean_usernames = clean_memory_names(usernames)
    clean_chat_titles = clean_memory_names(chat_titles)
    if usernames and not clean_usernames:
        return json.dumps({"error": "usernames must contain at least one non-empty name."})
    if chat_titles and not clean_chat_titles:
        return json.dumps({"error": "chat_titles must contain at least one non-empty title."})
    clean_platform = platform.strip().lower() if platform and platform.strip() else None
    clean_time_start = time_start.strip() if time_start and time_start.strip() else None
    clean_time_end = time_end.strip() if time_end and time_end.strip() else None
    if not any(
        (
            keywords,
            clean_usernames,
            clean_chat_titles,
            clean_platform,
            clean_time_start,
            clean_time_end,
            chat_scope,
        )
    ):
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
            usernames=clean_usernames,
            chat_titles=clean_chat_titles,
            platform=clean_platform,
            time_start=clean_time_start,
            time_end=clean_time_end,
        )
        scope_filter = memory_chat_filter(*effective_scope) if effective_scope else None
        scoped_filter = _and_filters(scope_filter, base_filter)

        scopes = [("current_chat" if effective_scope else "cross_chat", scoped_filter)]
        if effective_scope and (keywords or (clean_usernames and base_filter)):
            scopes.append(("cross_chat_fallback", base_filter))

        rows, scope_label, mode = await _search_archive(
            keywords,
            scopes,
            limit,
            allow_metadata_fallback=bool(base_filter and (clean_usernames or clean_chat_titles)),
        )
        summary = build_filter_summary(
            keywords, clean_usernames, clean_chat_titles, clean_platform, clean_time_start, clean_time_end
        )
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
                if neighbor_doc in seen_text:
                    continue
                seen_text.add(neighbor_doc)
                result["surrounding_interactions"].append(
                    _format_surrounding_memory(neighbor_doc, neighbor_meta)
                )
                surrounding_count += 1

        response = {"query_filters": summary, "results": results}
        if results:
            if mode == "metadata_fallback":
                response["warning"] = (
                    "Topic search unavailable. Results match metadata only, not the keywords."
                )
            response["count"] = len(results)
        else:
            response["message"] = "No memories matched the given filters."
        payload = json.dumps(response, ensure_ascii=False)
        duration_ms = round((time.monotonic() - started) * 1_000)
        logger.info(
            "Memory lookup finished — mode=%s scope=%s results=%d neighbors=%d chars=%d duration_ms=%d filters=%s",
            mode,
            scope_label,
            len(results),
            surrounding_count,
            len(payload),
            duration_ms,
            ",".join(active_filters) or "none",
            extra={
                "event_name": "memory.lookup",
                "event_fields": {
                    "mode": mode,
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


def _and_filters(left: dict | None, right: dict | None) -> dict | None:
    return {"must": [left, right]} if left and right else (left or right)


def _format_memory_result(doc: str, meta: dict) -> dict:
    return {
        "timestamp": meta.get("date_string", meta.get("timestamp", "Unknown")),
        "platform": meta.get("platform", "Unknown"),
        "username": meta.get("username", "Unknown"),
        "user_id": meta.get("user_id", "Unknown"),
        "chat_title": meta.get("chat_title", "Unknown"),
        "chat_id": meta.get("chat_id", "Unknown"),
        "chat_type": meta.get("chat_type", "Unknown"),
        "text": doc[:700],
    }


def _format_surrounding_memory(doc: str, meta: dict) -> dict:
    return {
        "timestamp": meta.get("date_string", "Unknown"),
        "username": meta.get("username", "Unknown"),
        "text": doc[:500],
        "is_result_interaction": False,
    }


type _Rows = list[tuple[str, dict, int]]
type _Scopes = list[tuple[str, dict | None]]


async def _search_archive(
    keywords: str, scopes: _Scopes, limit: int, *, allow_metadata_fallback: bool
) -> tuple[_Rows, str, str]:
    """Keep a topic miss distinct from an unavailable index."""
    if keywords:
        dimension = await asyncio.to_thread(get_archive().indexed_dimension)
        if dimension is None and not allow_metadata_fallback:
            return [], scopes[0][0], "keywords"
        try:
            if dimension is not None:
                rows, scope = await _fetch_keyword_rows(keywords, scopes, limit, dimension)
                return rows, scope, "keywords"
        except Exception as error:
            logger.warning(
                "Semantic recall unavailable (%s)",
                type(error).__name__,
                extra={"event_name": "memory.search_unavailable"},
            )
            if not allow_metadata_fallback:
                raise RuntimeError("Semantic memory temporarily unavailable") from None

    mode = "metadata_fallback" if keywords else "metadata_only"
    for scope, where in scopes:
        if where:
            rows = await asyncio.to_thread(get_archive().newest, where, limit)
            if rows:
                return rows, scope, mode
    return [], scopes[-1][0], mode


def _recency_bonus(timestamp: object, now: float) -> float:
    """Tip close matches by at most 0.02 cosine units, halving every 30 days."""
    epoch = parse_timestamp_epoch(timestamp)
    if epoch is None or epoch > now:
        return 0.0
    return 0.02 * 0.5 ** ((now - epoch) / (30 * 86400))


async def _fetch_keyword_rows(
    keywords: str, scopes: _Scopes, limit: int, dimension: int
) -> tuple[_Rows, str]:
    """Embed once, then widen the search only if no local match clears the gate."""
    import numpy as np

    archive = get_archive()
    index = get_index()
    if not index.available:
        raise ConnectionError("Qdrant retry cooldown")
    await index.ensure_search_collection(dimension, spec=archive.spec)
    query = (await get_embedding_service().encode_query(keywords)).tolist()
    if len(query) != dimension:
        raise ValueError("Query dimension differs from the memory archive")
    gate = get_settings().retrieval.lookup_max_distance
    for scope, where in scopes:
        hits = await index.search(query, where, limit * 3, spec=archive.spec)
        ids = [key for key, score in hits if within_distance(score, gate)]
        if not ids:
            continue
        rows = await asyncio.to_thread(archive.candidates, ids, where)
        candidates = [rows[key] for key in ids if key in rows]
        if candidates:
            matrix = np.array([np.frombuffer(row[3], dtype="<f4") for row in candidates])
            now = time.time()
            bonuses = [_recency_bonus(row[1].get("timestamp"), now) for row in candidates]
            selected = await select_mmr_indices_async(query, matrix, limit, relevance_bonus=bonuses)
            return sort_memory_rows_by_timestamp([candidates[i][:3] for i in selected]), scope
    return [], scopes[-1][0]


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
            "already visible in <conversation>. Can search across all chats (groups and DMs)."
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
                    "description": "Set true to search across all chats (groups and DMs) on all platforms instead of preferring the current chat first.",
                },
            },
            "required": [],
        },
    },
}
