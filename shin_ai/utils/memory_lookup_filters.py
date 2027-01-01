import re
from collections.abc import Collection, Sequence
from datetime import datetime

from shin_ai.utils.chat_identity import normalize_chat_id

_MIN_TIMESTAMP_EPOCH = -62135596800  # 0001-01-01T00:00:00Z
_MAX_TIMESTAMP_EPOCH = 253402300799  # 9999-12-31T23:59:59Z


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
    if not platform.strip() or chat_id is None or isinstance(chat_id, bool) or not str(chat_id).strip():
        raise ValueError("Missing archive chat identity")
    platform, raw = platform.strip().lower(), str(chat_id).strip()
    return {"must": [exact("platform", platform), one_of("chat_id", {raw, normalize_chat_id(platform, raw)})]}


def clean_memory_names(values: Sequence[str] | None) -> list[str]:
    """Strip leading mentions and whitespace while preserving legacy case and internal spacing."""
    names = []
    for value in values or ():
        for index, char in enumerate(value):
            if char != "@" and not char.isspace():
                names.append(value[index:].rstrip())
                break
    return names


def memory_name_filter(field: str, values: Sequence[str], *, aliases: tuple[str, ...] = ()) -> dict:
    raw = set(values)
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


def _parse_time_bound(field: str, value: str | None) -> int | None:
    """Only an omitted bound may leave the search open-ended."""
    if value is None:
        return None
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d-%m-%Y"):
            try:
                dt = datetime.strptime(value, fmt)
                break
            except ValueError:
                continue
        else:
            raise ValueError(
                f"{field} must be a valid date or datetime, e.g. 2025-01-15T14:30:00Z."
            ) from None
    try:
        return int(dt.timestamp())
    except (ValueError, OverflowError, OSError):
        raise ValueError(f"{field} is outside the supported date range.") from None


def build_memory_where_filter(
    usernames: list[str] | None = None,
    chat_titles: list[str] | None = None,
    platform: str | None = None,
    time_start: str | None = None,
    time_end: str | None = None,
) -> dict | None:
    """Build archive conditions from validated, cleaned name and title lists."""
    where_clauses: list[dict] = []

    if usernames:
        where_clauses.append(
            memory_name_filter(
                "username", usernames, aliases=("display_name_normalized", "first_name_normalized")
            )
        )

    if chat_titles:
        where_clauses.append(memory_name_filter("chat_title", chat_titles))

    if platform and (clean_platform := platform.strip().lower()):
        where_clauses.append(exact("platform", clean_platform))

    start_epoch = _parse_time_bound("time_start", time_start)
    end_epoch = _parse_time_bound("time_end", time_end)
    if start_epoch is not None and end_epoch is not None and start_epoch > end_epoch:
        raise ValueError("time_start must be earlier than or equal to time_end.")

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
