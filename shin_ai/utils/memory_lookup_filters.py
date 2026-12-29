import re
from collections.abc import Collection
from datetime import datetime

from shin_ai.utils.chat_identity import normalize_chat_id
from shin_ai.utils.logger_config import logger

_MIN_TIMESTAMP_EPOCH = -62135596800  # 0001-01-01T00:00:00Z
_MAX_TIMESTAMP_EPOCH = 253402300799  # 9999-12-31T23:59:59Z
_PUBLIC_GROUP_CHAT_TYPES = frozenset({"GROUP", "SUPERGROUP", "FORUM", "group", "supergroup", "forum"})


def parse_timestamp_epoch(value: object) -> int | None:
    """Coerce an int, finite float, or integer string into a valid Unix epoch."""
    if type(value) is int:  # Stored epochs are already integers. Exclude JSON booleans.
        epoch = value
    elif isinstance(value, (float, str)):
        try:
            epoch = int(value)
        except (ValueError, OverflowError):
            return None
    else:
        return None
    return epoch if _MIN_TIMESTAMP_EPOCH <= epoch <= _MAX_TIMESTAMP_EPOCH else None


def sql_filter(condition: dict) -> tuple[str, list]:
    """Compile the subset of Qdrant conditions used for local archive reads."""
    for group, op in (("must", " AND "), ("should", " OR ")):
        if group in condition:
            parts = [sql_filter(item) for item in condition[group]]
            return "(" + op.join(expr for expr, _ in parts) + ")", [v for _, values in parts for v in values]
    key = condition["key"]
    if not re.fullmatch(r"[a-z_]+", key):
        raise ValueError("Invalid memory field")
    field = "timestamp" if key == "timestamp" else f"json_extract(metadata, '$.{key}')"
    if "range" in condition:
        comparisons = {"gte": ">=", "lte": "<="}
        parts = [f"{field} {comparisons[op]} ?" for op in condition["range"]]
        values = list(condition["range"].values())
        expr = " AND ".join(parts)
        return (f"({expr})" if len(parts) > 1 else expr), values
    match = condition["match"]
    if "any" in match:
        values = match["any"]
        return f"{field} IN ({','.join('?' for _ in values)})", values
    return f"{field} = ?", [match["value"]]


def exact(key: str, value: str) -> dict:
    return {"key": key, "match": {"value": value}}


def one_of(key: str, values: Collection[str]) -> dict:
    return {"key": key, "match": {"any": sorted(values)}}


def timestamp_bound(operator: str, epoch: int) -> dict:
    return {"key": "timestamp", "range": {operator: epoch}}


def normalize_memory_name(value: str) -> str:
    return " ".join(value.strip().lstrip("@").casefold().split())


def memory_chat_filter(platform: str, chat_id: int | str) -> dict:
    platform, raw = platform.strip().lower(), str(chat_id).strip()
    return {"must": [exact("platform", platform), one_of("chat_id", {raw, normalize_chat_id(platform, raw)})]}


def memory_visibility_filter(
    viewer_scope: tuple[str, int | str] | None, *, include_untyped: bool = False
) -> dict | None:
    """Allow known public groups or the viewer's exact chat (plus untyped points in Qdrant)."""
    if viewer_scope is None:
        return None
    clauses: list[dict] = [one_of("chat_type", _PUBLIC_GROUP_CHAT_TYPES)]
    if include_untyped:
        clauses.append({"is_empty": {"key": "chat_type"}})
    platform, chat_id = viewer_scope
    raw_id = "" if chat_id is None or isinstance(chat_id, bool) else str(chat_id).strip()
    if isinstance(platform, str) and platform.strip() and raw_id:
        clauses.insert(0, memory_chat_filter(platform, raw_id))
    return clauses[0] if len(clauses) == 1 else {"should": clauses}


def matches_memory_filter(metadata: dict, condition: dict) -> bool:
    """Evaluate a visibility filter against hydrated SQLite metadata."""
    if "must" in condition:
        return all(matches_memory_filter(metadata, item) for item in condition["must"])
    if "should" in condition:
        return any(matches_memory_filter(metadata, item) for item in condition["should"])
    value, match = metadata.get(condition["key"]), condition["match"]
    return value in match["any"] if "any" in match else value == match["value"]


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
        one_of(field, legacy),
        one_of(f"{field}_normalized", normalized),
        *(one_of(alias, normalized) for alias in aliases),
    ]
    return {"should": choices}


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
        where_clauses.append(exact("platform", platform.strip().lower()))

    start_epoch = parse_iso_to_epoch(time_start) if time_start else None
    end_epoch = parse_iso_to_epoch(time_end) if time_end else None

    if start_epoch is not None:
        where_clauses.append(timestamp_bound("gte", start_epoch))
    if end_epoch is not None:
        where_clauses.append(timestamp_bound("lte", end_epoch))

    if where_clauses:
        return {"must": where_clauses}
    return None


def _timestamp_sort_key(row: tuple[str, dict, int]) -> tuple[bool, int]:
    epoch = parse_timestamp_epoch(row[1].get("timestamp"))
    return (epoch is not None, epoch or 0)


def sort_memory_rows_by_timestamp(rows: list[tuple[str, dict, int]]) -> list[tuple[str, dict, int]]:
    """Order raw archive rows newest-first while preserving tie order."""
    return sorted(rows, key=_timestamp_sort_key, reverse=True)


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
