import asyncio
from datetime import datetime

from shin_ai.utils.chat_identity import normalize_chat_id
from shin_ai.utils.logger_config import logger


async def fetch_newest_memories(collection, where: dict | None, limit: int) -> list[tuple[str, dict]]:
    """Fetch up to `limit` newest matching memories ordered by timestamp descending."""
    if where is None or limit <= 0:
        return []
    index = await asyncio.to_thread(collection.get, where=where, include=["metadatas"])
    ids = index.get("ids") or []
    metas = index.get("metadatas") or []
    if not ids:
        return []
    ranked = sorted(
        zip(ids, metas, strict=False),
        key=lambda item: (item[1] or {}).get("timestamp", 0),
        reverse=True,
    )
    selected_ids = [item_id for item_id, _ in ranked[:limit]]
    result = await asyncio.to_thread(collection.get, ids=selected_ids, include=["documents", "metadatas"])
    docs_by_id = {
        item_id: (doc, meta or {})
        for item_id, doc, meta in zip(
            result.get("ids") or [],
            result.get("documents") or [],
            result.get("metadatas") or [],
            strict=False,
        )
    }
    return [docs_by_id[item_id] for item_id in selected_ids if item_id in docs_by_id]


def normalize_memory_name(value: str) -> str:
    return " ".join(value.strip().lstrip("@").casefold().split())


def memory_chat_filter(platform: str, chat_id: int | str) -> dict:
    return {
        "$and": [
            {"platform": platform},
            {"chat_id": {"$in": sorted({str(chat_id), normalize_chat_id(platform, chat_id)})}},
        ]
    }


def memory_name_filter(field: str, values: list[str], *, aliases: tuple[str, ...] = ()) -> dict | None:
    raw = {value.strip().lstrip("@") for value in values if value.strip().lstrip("@").strip()}
    if not raw:
        return None
    normalized = {normalize_memory_name(value) for value in raw}
    legacy = raw | normalized
    if field == "username":
        # Older records used this placeholder for an absent username.
        legacy.discard("Unknown")
    choices = [
        {field: {"$in": sorted(legacy)}},
        {f"{field}_normalized": {"$in": sorted(normalized)}},
        *({alias: {"$in": sorted(normalized)}} for alias in aliases),
    ]
    return {"$or": choices}


def parse_iso_to_epoch(iso_str: str) -> int | None:
    """Parse an ISO-8601 datetime string to a Unix epoch integer."""
    try:
        dt = datetime.fromisoformat(iso_str)
        return int(dt.timestamp())
    except ValueError:
        pass

    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d-%m-%Y"):
        try:
            dt = datetime.strptime(iso_str, fmt)
            return int(dt.timestamp())
        except ValueError:
            continue

    logger.warning("Could not parse time string: %r", iso_str)
    return None


def build_memory_where_filter(
    usernames: list[str] | None = None,
    chat_titles: list[str] | None = None,
    platform: str | None = None,
    time_start: str | None = None,
    time_end: str | None = None,
) -> dict | None:
    where_clauses: list[dict] = []

    if usernames:
        if names := memory_name_filter(
            "username", usernames, aliases=("display_name_normalized", "first_name_normalized")
        ):
            where_clauses.append(names)

    if chat_titles:
        if titles := memory_name_filter("chat_title", chat_titles):
            where_clauses.append(titles)

    if platform:
        where_clauses.append({"platform": {"$eq": platform.strip().lower()}})

    start_epoch = parse_iso_to_epoch(time_start) if time_start else None
    end_epoch = parse_iso_to_epoch(time_end) if time_end else None

    if start_epoch is not None:
        where_clauses.append({"timestamp": {"$gte": start_epoch}})
    if end_epoch is not None:
        where_clauses.append({"timestamp": {"$lte": end_epoch}})

    if len(where_clauses) == 1:
        return where_clauses[0]
    if len(where_clauses) > 1:
        return {"$and": where_clauses}
    return None


def sort_memory_results_by_timestamp(pairs: list[tuple[str, dict]]) -> list[dict]:
    """
    Sort (doc, meta) pairs newest-to-oldest and format each as a result dict
    with all metadata fields visible to the bot.
    """

    def ts(pair):
        return pair[1].get("timestamp", 0) if pair[1] else 0

    sorted_pairs = sorted(pairs, key=ts, reverse=True)
    results = []
    for doc, meta in sorted_pairs:
        entry = {
            "timestamp": meta.get("date_string", meta.get("timestamp", "Unknown")),
            "timestamp_epoch": meta.get("timestamp", 0),
            "platform": meta.get("platform", "Unknown"),
            "username": meta.get("username", "Unknown"),
            "user_id": meta.get("user_id", "Unknown"),
            "chat_title": meta.get("chat_title", "Unknown"),
            "chat_id": meta.get("chat_id", "Unknown"),
            "text": doc,
        }
        results.append(entry)
    return results


def build_filter_summary(
    keywords: str | None,
    usernames: list[str] | None,
    chat_titles: list[str] | None,
    platform: str | None,
    time_start: str | None,
    time_end: str | None,
) -> dict:
    """Build a human-readable summary of the applied filters."""
    summary = {}
    if keywords:
        summary["keywords"] = keywords
    if usernames:
        summary["usernames"] = usernames
    if chat_titles:
        summary["chat_titles"] = chat_titles
    if platform:
        summary["platform"] = platform
    if time_start:
        summary["time_start"] = time_start
    if time_end:
        summary["time_end"] = time_end
    return summary
