import re
from collections.abc import Collection
from datetime import datetime

from shin_ai.utils.chat_identity import normalize_chat_id
from shin_ai.utils.logger_config import logger

_MIN_TIMESTAMP_EPOCH = -62135596800  # 0001-01-01T00:00:00Z
_MAX_TIMESTAMP_EPOCH = 253402300799  # 9999-12-31T23:59:59Z
PUBLIC_GROUP_CHAT_TYPES = frozenset({"GROUP", "SUPERGROUP", "FORUM"})
_PUBLIC_GROUP_CHAT_TYPE_VALUES = PUBLIC_GROUP_CHAT_TYPES | frozenset(
    kind.lower() for kind in PUBLIC_GROUP_CHAT_TYPES
)
_NON_PUBLIC_CHAT_TYPE_VALUES = frozenset(
    {"PRIVATE", "BOT", "CHANNEL", "MONOFORUM", "private", "bot", "channel", "monoforum"}
)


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


def _normalized_scope(scope: tuple[str, int | str]) -> tuple[str, set[str]]:
    if not isinstance(scope, tuple) or len(scope) != 2:
        return "", set()
    platform, chat_id = scope
    norm_platform = platform.strip().lower() if isinstance(platform, str) else ""
    if not norm_platform or chat_id is None or isinstance(chat_id, bool):
        return "", set()
    raw_chat_id = str(chat_id).strip()
    if not raw_chat_id:
        return "", set()
    norm_chat_id = normalize_chat_id(norm_platform, raw_chat_id)
    return norm_platform, {value for value in (raw_chat_id, norm_chat_id) if value}


def same_chat_scope(
    left: tuple[str, int | str] | None,
    right: tuple[str, int | str] | None,
) -> bool:
    if left is None or right is None:
        return False
    left_platform, left_ids = _normalized_scope(left)
    right_platform, right_ids = _normalized_scope(right)
    return bool(left_platform and left_platform == right_platform and left_ids and left_ids <= right_ids)


def combine_memory_filters(*filters: dict | None) -> dict | None:
    clauses = [condition for condition in filters if condition]
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"must": clauses}


def memory_chat_filter(platform: str, chat_id: int | str) -> dict:
    norm_platform = platform.strip().lower()
    raw_chat_id = str(chat_id).strip()
    return {
        "must": [
            exact("platform", norm_platform),
            one_of("chat_id", {raw_chat_id, normalize_chat_id(norm_platform, raw_chat_id)}),
        ]
    }


def memory_visibility_filter(viewer_scope: tuple[str, int | str] | None) -> dict | None:
    """Build an authoritative SQLite filter allowing only the viewer's chat or known public groups."""
    if viewer_scope is None:
        return None
    public_groups = one_of("chat_type", _PUBLIC_GROUP_CHAT_TYPE_VALUES)
    norm_platform, chat_ids = _normalized_scope(viewer_scope)
    if not norm_platform or not chat_ids:
        return public_groups
    return {
        "should": [
            {"must": [exact("platform", norm_platform), one_of("chat_id", chat_ids)]},
            public_groups,
        ]
    }


def qdrant_visibility_filter(viewer_scope: tuple[str, int | str] | None) -> dict | None:
    """Build a backward-compatible Qdrant filter that excludes known non-public points outside the viewer's chat.

    Existing Qdrant points indexed before chat_type was added omit that field, so Qdrant cannot
    require chat_type IN public types without a full rebuild. SQLite enforces the strict allowlist.
    """
    if viewer_scope is None:
        return None
    exclude_non_public = {"must_not": [one_of("chat_type", _NON_PUBLIC_CHAT_TYPE_VALUES)]}
    norm_platform, chat_ids = _normalized_scope(viewer_scope)
    if not norm_platform or not chat_ids:
        return exclude_non_public
    return {
        "should": [
            {"must": [exact("platform", norm_platform), one_of("chat_id", chat_ids)]},
            exclude_non_public,
        ]
    }


def is_memory_visible(metadata: dict, viewer_scope: tuple[str, int | str] | None) -> bool:
    """Return True when a memory row is visible to the viewer's chat."""
    if viewer_scope is None:
        return True
    chat_type = metadata.get("chat_type")
    if isinstance(chat_type, str) and chat_type in _PUBLIC_GROUP_CHAT_TYPE_VALUES:
        return True
    norm_platform, chat_ids = _normalized_scope(viewer_scope)
    if not norm_platform or not chat_ids:
        return False
    record_platform = metadata.get("platform")
    if not isinstance(record_platform, str) or record_platform.strip().lower() != norm_platform:
        return False
    record_chat_id = metadata.get("chat_id")
    if record_chat_id is None or isinstance(record_chat_id, bool):
        return False
    raw_chat_id = str(record_chat_id).strip()
    if not raw_chat_id:
        return False
    return raw_chat_id in chat_ids or normalize_chat_id(norm_platform, raw_chat_id) in chat_ids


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
