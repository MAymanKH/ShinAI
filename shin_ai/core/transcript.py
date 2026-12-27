"""Pure transcript sanitization, selection, budget fitting, and chronological rendering."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from shin_ai.settings import get_settings

_RESERVED_PROMPT_TAG = re.compile(
    r"<(?=\s*/?\s*(?:conversation|context)\b)",
    re.IGNORECASE,
)
_CONTROL_OR_BREAK_CHARS = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]+")
_ZERO_WIDTH_CHARS = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff]+")
_SPOOFED_YOU_TAG = re.compile(r"\[\s*you\s*\]", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class ConversationTranscriptStats:
    rendered: str
    included_ids: set[str]
    included_messages: int
    scoped_messages: int
    ancestors_added: int
    excerpted_messages: int
    trigger_truncated: bool
    trigger_original_chars: int
    chars: int
    included_entries: tuple[dict[str, Any], ...] = ()


def compact_user_id(user_id: int | str) -> str:
    """Shorten standard WhatsApp JIDs while preserving unique user identity."""
    raw = str(user_id)
    if raw.endswith("@s.whatsapp.net"):
        return raw.removesuffix("@s.whatsapp.net")
    return raw


def user_id_local_part(user_id: int | str) -> str:
    """Return the bare local identifier before any JID server or device suffix."""
    raw = str(user_id or "").strip()
    if "@" in raw:
        raw = raw.split("@", 1)[0]
    return raw.split(":", 1)[0]


def numeric_msg_id(platform: str, msg_id: Any) -> int | None:
    if platform == "whatsapp" or isinstance(msg_id, bool) or msg_id is None:
        return None
    if isinstance(msg_id, int):
        return msg_id
    if isinstance(msg_id, str) and msg_id.isascii() and msg_id.isdecimal():
        return int(msg_id)
    return None


def entry_timestamp(entry: dict[str, Any]) -> float:
    raw = entry.get("timestamp")
    try:
        return float(raw) if raw is not None else 0.0
    except (TypeError, ValueError):
        return 0.0


def chronological_sort_key(entry: dict[str, Any]) -> tuple[int, int, float]:
    num_id = numeric_msg_id(str(entry.get("platform") or ""), entry.get("msg_id"))
    ts = entry_timestamp(entry)
    if num_id is not None:
        return (0, num_id, ts)
    return (1, 0, ts)


def escape_conversation_tags(text: str) -> str:
    """Keep reserved <conversation> and <context> tags literal without altering mentions or code."""
    return _RESERVED_PROMPT_TAG.sub("&lt;", text)


def sanitize_single_line(text: str, *, max_chars: int = 80) -> str:
    """Collapse control chars, Unicode line separators (including U+0085), and excess spaces onto one line."""
    cleaned = _CONTROL_OR_BREAK_CHARS.sub(" ", text)
    collapsed = " ".join(cleaned.split())
    if max_chars > 0 and len(collapsed) > max_chars:
        return collapsed[:max_chars].rstrip()
    return collapsed


def _neutralize_you_tag(text: str) -> str:
    return _SPOOFED_YOU_TAG.sub("(YOU)", _ZERO_WIDTH_CHARS.sub("", text))


def sanitize_display_name(raw_name: str, *, is_bot: bool = False, max_chars: int = 80) -> str:
    """Render a safe single-line speaker name that cannot spoof [YOU] or prompt tags."""
    if is_bot:
        return "[YOU]"
    cleaned = sanitize_single_line(_ZERO_WIDTH_CHARS.sub("", raw_name or ""), max_chars=max_chars)
    cleaned = _SPOOFED_YOU_TAG.sub("(YOU)", cleaned)
    cleaned = escape_conversation_tags(cleaned)
    return cleaned or "User"


def text_excerpt(text: str, limit: int) -> str:
    """Keep the opening and the end, with an explicit gap between them."""
    if len(text) <= limit:
        return text
    if limit <= 1:
        return "…" if limit == 1 else ""
    head = (limit - 1) * 3 // 5
    tail = limit - 1 - head
    return f"{text[:head]}…{text[-tail:]}"


MAX_MESSAGE_ID_CHARS = 128
MAX_USER_ID_CHARS = 80


def _sanitize_token(raw: Any, *, max_chars: int = MAX_USER_ID_CHARS) -> str:
    cleaned = sanitize_single_line(_ZERO_WIDTH_CHARS.sub("", str(raw or "")), max_chars=max_chars)
    cleaned = _SPOOFED_YOU_TAG.sub("(YOU)", cleaned)
    cleaned = cleaned.replace(" ", "_")
    return escape_conversation_tags(cleaned)


def sanitize_message_id(raw: Any) -> str:
    """Sanitize a message or reply ID, preserving full IDs up to 128 characters."""
    return _sanitize_token(raw, max_chars=MAX_MESSAGE_ID_CHARS)


def sanitize_user_id(raw: Any) -> str:
    """Sanitize a speaker user ID consistently for both <conversation> and <context>."""
    return _sanitize_token(raw, max_chars=MAX_USER_ID_CHARS)


def _encode_transcript_text(text: str) -> str:
    """Encode message text as one JSON-quoted string safe against multiline/tag injection."""
    encoded = (
        json.dumps(text, ensure_ascii=False)
        .replace("\u0085", "\\u0085")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )
    return escape_conversation_tags(encoded)


def _format_local_date_time(ts: float) -> tuple[str | None, str]:
    if ts <= 0:
        return None, "??:??:??"
    try:
        dt = datetime.fromtimestamp(ts).astimezone()
        return dt.strftime("%Y-%m-%d"), dt.strftime("%H:%M:%S")
    except (OSError, OverflowError, TypeError, ValueError):
        return None, "??:??:??"


def _format_transcript_header(
    entry: dict[str, Any],
    *,
    all_by_id: dict[str, dict[str, Any]],
    speaker_names: dict[str, str],
    unavailable_reply_ids: set[str] | frozenset[str],
) -> tuple[str | None, str, str, str, str]:
    date_str, time_str = _format_local_date_time(entry_timestamp(entry))
    mid = sanitize_message_id(entry.get("msg_id"))
    is_bot = bool(entry.get("is_bot"))
    speaker = sanitize_display_name(str(entry.get("user_name") or ""), is_bot=is_bot)
    raw_uid = entry.get("user_id")
    uid = sanitize_user_id(compact_user_id(raw_uid)) if raw_uid not in (None, "") else ""
    speaker_part = f"{speaker} [u:{uid}]" if uid else speaker

    parts = [time_str, f"#{mid}", speaker_part]

    reply_id = entry.get("reply_to_id")
    if reply_id is not None:
        pid = sanitize_message_id(reply_id)
        if str(reply_id) in unavailable_reply_ids:
            parts.append(f"↳ #{pid} (unavailable)")
        else:
            parent = all_by_id.get(str(reply_id))
            if parent is not None:
                pname = sanitize_display_name(
                    str(parent.get("user_name") or ""),
                    is_bot=bool(parent.get("is_bot")),
                )
            elif entry.get("reply_to_is_bot"):
                pname = "[YOU]"
            elif entry.get("reply_to_user_name"):
                pname = sanitize_display_name(str(entry["reply_to_user_name"]), is_bot=False)
            elif entry.get("reply_to_user_id") not in (None, ""):
                puid = compact_user_id(entry["reply_to_user_id"])
                pname = speaker_names.get(puid) or f"[u:{sanitize_user_id(puid)}]"
            else:
                pname = ""
            parts.append(f"↳ #{pid} {pname}" if pname else f"↳ #{pid}")

    mentions = entry.get("mentioned_users") or ()
    if mentions:
        clean_mentions = [
            _sanitize_token(compact_user_id(item), max_chars=64) for item in mentions[:8] if str(item).strip()
        ]
        if clean_mentions:
            parts.append(f"mentions:{','.join(clean_mentions)}")

    media = entry.get("media_types") or ()
    if media:
        clean_media = [
            escape_conversation_tags(
                _neutralize_you_tag(sanitize_single_line(_ZERO_WIDTH_CHARS.sub("", str(m)), max_chars=40))
            )
            for m in media
            if str(m).strip()
        ]
        clean_media = [m for m in clean_media if m]
        if clean_media:
            parts.append(_neutralize_you_tag(f"[{', '.join(clean_media)}]"))

    return date_str, time_str, mid, speaker_part, " ".join(parts)


def _format_transcript_line(header: str, text: str, *, has_media: bool) -> str:
    if text:
        return f"{header}: {_encode_transcript_text(text)}"
    if has_media:
        return header
    return f'{header}: ""'


@dataclass(slots=True)
class _RenderedEntry:
    order: int
    msg_id: str
    date_str: str | None
    time_str: str
    safe_id: str
    speaker_part: str
    header: str
    line: str
    text: str
    has_media: bool
    excerpted: bool
    entry: dict[str, Any]

    def with_line(
        self,
        *,
        line: str,
        text: str,
        date_str: str | None = ...,  # type: ignore[assignment]
        excerpted: bool = True,
    ) -> _RenderedEntry:
        return _RenderedEntry(
            order=self.order,
            msg_id=self.msg_id,
            date_str=self.date_str if date_str is ... else date_str,
            time_str=self.time_str,
            safe_id=self.safe_id,
            speaker_part=self.speaker_part,
            header=self.header,
            line=line,
            text=text,
            has_media=self.has_media,
            excerpted=excerpted,
            entry=self.entry,
        )


def _assemble_chronological(items: Sequence[_RenderedEntry]) -> str:
    ordered = sorted(items, key=lambda item: item.order)
    lines: list[str] = []
    last_date: str | None = None
    for item in ordered:
        if item.date_str is not None and item.date_str != last_date:
            lines.append(f"[{item.date_str}]")
            last_date = item.date_str
        lines.append(item.line)
    return "\n".join(lines)


def _binary_search_fit(
    low: int,
    high: int,
    build: Callable[[int], _RenderedEntry],
    fits: Callable[[_RenderedEntry], bool],
) -> _RenderedEntry | None:
    best: _RenderedEntry | None = None
    while low <= high:
        mid = (low + high) // 2
        candidate = build(mid)
        if fits(candidate):
            best = candidate
            low = mid + 1
        else:
            high = mid - 1
    return best


def _fit_excerpt_line(
    item: _RenderedEntry,
    selected: Sequence[_RenderedEntry],
    *,
    max_chars: int,
) -> _RenderedEntry | None:
    """Find the longest excerpt of `item` keeping the assembled transcript <= max_chars."""
    if not item.text:
        return None
    return _binary_search_fit(
        1,
        len(item.text) - 1,
        lambda keep: item.with_line(
            line=_format_transcript_line(
                item.header, text_excerpt(item.text, keep), has_media=item.has_media
            ),
            text=text_excerpt(item.text, keep),
            excerpted=True,
        ),
        lambda cand: len(_assemble_chronological([*selected, cand])) <= max_chars,
    )


def _fit_trigger_to_budget(item: _RenderedEntry, *, max_chars: int) -> _RenderedEntry:
    """Fit the trigger line into `max_chars` without silently exceeding budget or losing trigger ID."""
    raw_text = item.text
    total_chars = len(raw_text)

    def _fits(cand: _RenderedEntry) -> bool:
        return len(_assemble_chronological([cand])) <= max_chars

    if total_chars > 0:

        def _marked_body(keep: int) -> str:
            omitted = max(1, total_chars - keep)
            marker = f" [... truncated {omitted} chars of {total_chars}-char message ...] "
            if keep <= 0:
                return marker.strip()
            head = keep * 3 // 5
            tail = keep - head
            if tail <= 0:
                return f"{raw_text[:head]}{marker.rstrip()}"
            return f"{raw_text[:head]}{marker}{raw_text[-tail:]}"

        fitted = _binary_search_fit(
            0,
            total_chars - 1,
            lambda keep: item.with_line(
                line=_format_transcript_line(item.header, _marked_body(keep), has_media=item.has_media),
                text=_marked_body(keep),
                excerpted=True,
            ),
            _fits,
        )
        if fitted is not None:
            return fitted

        for date_override in (item.date_str, None):
            fitted = _binary_search_fit(
                1,
                total_chars - 1,
                lambda keep, _d=date_override: item.with_line(
                    line=_format_transcript_line(
                        item.header, text_excerpt(raw_text, keep), has_media=item.has_media
                    ),
                    text=text_excerpt(raw_text, keep),
                    date_str=_d,
                    excerpted=True,
                ),
                _fits,
            )
            if fitted is not None:
                return fitted

    # Tiny-budget fallbacks: drop date / verbose metadata while preserving trigger ID.
    id_token = f"#{item.safe_id}"
    fallbacks = (
        (item.header, None),
        (f"{item.time_str} {id_token} {item.speaker_part}", None),
        (f"{item.time_str} {id_token}", None),
        (id_token, None),
    )
    for compact_line, compact_date in fallbacks:
        candidate = item.with_line(line=compact_line, text="", date_str=compact_date, excerpted=True)
        if _fits(candidate):
            return candidate
    return item.with_line(line=id_token, text="", date_str=None, excerpted=True)


def render_conversation_transcript(
    scoped_entries: Sequence[dict[str, Any]],
    trigger_entry: dict[str, Any],
    *,
    ancestors: Sequence[dict[str, Any]] = (),
    unavailable_reply_ids: set[str] | frozenset[str] = frozenset(),
    max_recent_messages: int | None = None,
    max_chars: int | None = None,
    historical_max_chars: int | None = None,
) -> ConversationTranscriptStats:
    """Build one chronological <conversation> transcript prioritizing trigger, ancestors, then newest."""
    runtime = get_settings().runtime
    window_limit = (
        runtime.context_prompt_messages if max_recent_messages is None else max(1, max_recent_messages)
    )
    budget = runtime.context_prompt_max_chars if max_chars is None else max(1, max_chars)
    hist_cap = runtime.context_message_chars if historical_max_chars is None else max(1, historical_max_chars)

    trigger_id = str(trigger_entry["msg_id"])
    trigger_original_text = str(trigger_entry.get("text") or "")
    trigger_original_chars = len(trigger_original_text)

    # Full scoped lookup table (all retained messages + ancestors + trigger) for ID-only reply name resolution.
    all_by_id: dict[str, dict[str, Any]] = {}
    for entry in scoped_entries:
        if entry.get("msg_id") is not None:
            all_by_id[str(entry["msg_id"])] = entry
    for anc in ancestors:
        if anc.get("msg_id") is not None:
            all_by_id.setdefault(str(anc["msg_id"]), anc)
    all_by_id[trigger_id] = trigger_entry

    speaker_names: dict[str, str] = {}
    for entry in all_by_id.values():
        uid = entry.get("user_id")
        if uid not in (None, ""):
            speaker_names[compact_user_id(uid)] = sanitize_display_name(
                str(entry.get("user_name") or ""),
                is_bot=bool(entry.get("is_bot")),
            )

    # Deduplicated sliding window of up to `window_limit` recent messages, always including trigger.
    recent_map: dict[str, dict[str, Any]] = {}
    for entry in scoped_entries:
        if entry.get("msg_id") is not None:
            recent_map[str(entry["msg_id"])] = entry
    recent_map[trigger_id] = trigger_entry

    recent_sorted = sorted(recent_map.values(), key=chronological_sort_key)
    if len(recent_sorted) > window_limit:
        window = recent_sorted[-window_limit:]
        if not any(str(e["msg_id"]) == trigger_id for e in window):
            if window_limit <= 1:
                window = [trigger_entry]
            else:
                others = [e for e in recent_sorted if str(e["msg_id"]) != trigger_id]
                window = sorted([*others[-(window_limit - 1) :], trigger_entry], key=chronological_sort_key)
    else:
        window = recent_sorted

    window_ids = {str(e["msg_id"]) for e in window}
    missing_ancestors: list[dict[str, Any]] = []
    seen_anc: set[str] = set()
    for anc in ancestors:
        anc_id = str(anc["msg_id"])
        if anc_id == trigger_id or anc_id in window_ids or anc_id in seen_anc:
            continue
        seen_anc.add(anc_id)
        missing_ancestors.append(anc)

    # Put ancestors (oldest-first) before window before stable-sorting chronologically.
    combined = [*reversed(missing_ancestors), *window]
    combined.sort(key=chronological_sort_key)

    rendered_by_id: dict[str, _RenderedEntry] = {}
    for order, entry in enumerate(combined):
        mid = str(entry["msg_id"])
        is_trigger = mid == trigger_id
        raw_text = trigger_original_text if is_trigger else str(entry.get("text") or "")
        if not is_trigger and len(raw_text) > hist_cap:
            display_text = text_excerpt(raw_text, hist_cap)
            excerpted = True
        else:
            display_text = raw_text
            excerpted = False
        has_media = bool(entry.get("media_types"))
        date_str, time_str, safe_id, speaker_part, header = _format_transcript_header(
            entry,
            all_by_id=all_by_id,
            speaker_names=speaker_names,
            unavailable_reply_ids=unavailable_reply_ids,
        )
        line = _format_transcript_line(header, display_text, has_media=has_media)
        rendered_by_id[mid] = _RenderedEntry(
            order=order,
            msg_id=mid,
            date_str=date_str,
            time_str=time_str,
            safe_id=safe_id,
            speaker_part=speaker_part,
            header=header,
            line=line,
            text=display_text,
            has_media=has_media,
            excerpted=excerpted,
            entry=entry,
        )

    # Tier 0: Full original trigger prioritized; fit explicitly if it exceeds budget.
    trigger_item = rendered_by_id[trigger_id]
    trigger_truncated = False
    if len(_assemble_chronological([trigger_item])) <= budget:
        selected: list[_RenderedEntry] = [trigger_item]
    else:
        trigger_truncated = True
        selected = [_fit_trigger_to_budget(trigger_item, max_chars=budget)]
    selected_ids = {trigger_id}

    # Tier 1 & 2: Direct parent first, then older ancestors (closest first).
    ancestor_priority_ids: list[str] = []
    for anc in ancestors:
        aid = str(anc["msg_id"])
        if aid != trigger_id and aid in rendered_by_id and aid not in ancestor_priority_ids:
            ancestor_priority_ids.append(aid)
    if not ancestor_priority_ids and trigger_entry.get("reply_to_id") is not None:
        direct_pid = str(trigger_entry["reply_to_id"])
        if direct_pid != trigger_id and direct_pid in rendered_by_id:
            ancestor_priority_ids.append(direct_pid)

    for aid in ancestor_priority_ids:
        cand = rendered_by_id[aid]
        if len(_assemble_chronological([*selected, cand])) <= budget:
            selected.append(cand)
            selected_ids.add(aid)
        else:
            fitted = _fit_excerpt_line(cand, selected, max_chars=budget)
            if fitted is not None:
                selected.append(fitted)
                selected_ids.add(aid)

    # Tier 3: Remaining recent window messages, newest first (contiguous suffix).
    for entry in reversed(window):
        mid = str(entry["msg_id"])
        if mid in selected_ids:
            continue
        cand = rendered_by_id[mid]
        if len(_assemble_chronological([*selected, cand])) <= budget:
            selected.append(cand)
            selected_ids.add(mid)
        else:
            break

    rendered = _assemble_chronological(selected)
    missing_anc_ids = {str(anc["msg_id"]) for anc in missing_ancestors}
    ancestors_added = len(selected_ids & missing_anc_ids)
    excerpted_messages = sum(1 for item in selected if item.excerpted)
    included_entries = tuple(item.entry for item in sorted(selected, key=lambda item: item.order))

    return ConversationTranscriptStats(
        rendered=rendered,
        included_ids=selected_ids,
        included_messages=len(selected),
        scoped_messages=len(scoped_entries),
        ancestors_added=ancestors_added,
        excerpted_messages=excerpted_messages,
        trigger_truncated=trigger_truncated,
        trigger_original_chars=trigger_original_chars,
        chars=len(rendered),
        included_entries=included_entries,
    )
