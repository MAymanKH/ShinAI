import math
import re
from datetime import datetime

from shin_ai.utils.chat_identity import normalize_chat_id
from shin_ai.utils.logger_config import logger

_MIN_SQLITE_INT = -(1 << 63)
_MAX_SQLITE_INT = (1 << 63) - 1


def parse_timestamp_epoch(value: object) -> int | None:
    """Coerce a numeric or legacy string timestamp into a signed 64-bit Unix epoch."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        epoch = value
    elif isinstance(value, float):
        if not math.isfinite(value):
            return None
        epoch = int(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            epoch = int(text)
        except ValueError:
            try:
                number = float(text)
            except ValueError:
                return None
            if not math.isfinite(number):
                return None
            epoch = int(number)
    else:
        return None
    return epoch if _MIN_SQLITE_INT <= epoch <= _MAX_SQLITE_INT else None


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


def one_of(key: str, values: set[str]) -> dict:
    return {"key": key, "match": {"any": sorted(values)}}


def timestamp_bound(operator: str, epoch: int) -> dict:
    return {"key": "timestamp", "range": {operator: epoch}}


def normalize_memory_name(value: str) -> str:
    return " ".join(value.strip().lstrip("@").casefold().split())


def memory_chat_filter(platform: str, chat_id: int | str) -> dict:
    return {
        "must": [
            exact("platform", platform),
            one_of("chat_id", {str(chat_id), normalize_chat_id(platform, chat_id)}),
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


def sort_memory_results_by_timestamp(rows: list[tuple[str, dict, int]]) -> list[dict]:
    """Keep the SQLite row ID for precise same-second context lookups."""
    results = []
    for doc, meta, rowid in sorted(rows, key=_timestamp_sort_key, reverse=True):
        epoch = parse_timestamp_epoch(meta.get("timestamp"))
        entry = {
            "rowid": rowid,
            "timestamp": meta.get("date_string", meta.get("timestamp", "Unknown")),
            "timestamp_epoch": epoch or 0,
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
