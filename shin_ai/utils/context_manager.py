"""Bounded, process-local short-term conversation context."""

from __future__ import annotations

import json
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from shin_ai.platforms.models import UnifiedMessage, UnifiedUser
from shin_ai.services.context_store import load_persisted_chat_entries, persist_chat_entries
from shin_ai.settings import get_settings
from shin_ai.utils.chat_identity import chat_scope_key


@dataclass(slots=True)
class _ChatContext:
    messages: deque[tuple[int, dict]]
    last_access: float
    next_seq: int = 0
    render_anchor: int = 0
    hydrated: bool = False
    store_loaded: bool = False


@dataclass(frozen=True, slots=True)
class RecentContextStats:
    rendered: str
    complete_ids: set[str]
    included_messages: int
    buffered_messages: int
    excerpted_messages: int
    render_anchor: int
    chars: int


def _numeric_msg_id(entry: dict) -> int | None:
    if entry.get("platform") == "whatsapp":
        return None
    msg_id = entry.get("msg_id")
    if isinstance(msg_id, bool) or msg_id is None:
        return None
    if isinstance(msg_id, int):
        return msg_id
    if isinstance(msg_id, str) and msg_id.isdigit():
        return int(msg_id)
    return None


def _entry_timestamp(entry: dict) -> float:
    raw = entry.get("timestamp")
    try:
        return float(raw) if raw is not None else 0.0
    except (TypeError, ValueError):
        return 0.0


class ContextBuffer:
    """LRU/TTL bounded message history keyed by platform and chat."""

    def __init__(
        self,
        *,
        max_chats: int,
        messages_per_chat: int,
        ttl_seconds: float,
        max_text_chars: int = 4_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_chats = max_chats
        self.messages_per_chat = messages_per_chat
        self.ttl_seconds = ttl_seconds
        self.max_text_chars = max_text_chars
        self._clock = clock
        self._chats: OrderedDict[str, _ChatContext] = OrderedDict()

    def __len__(self) -> int:
        return len(self._chats)

    def _prune(self, now: float) -> None:
        while self._chats:
            first_key = next(iter(self._chats))
            if now - self._chats[first_key].last_access <= self.ttl_seconds:
                break
            self._chats.popitem(last=False)
        while len(self._chats) > self.max_chats:
            self._chats.popitem(last=False)

    def append(self, chat_key: str, entry: dict) -> None:
        now = self._clock()
        self._prune(now)
        context = self._chats.get(chat_key)
        if context is None:
            context = _ChatContext(deque(maxlen=self.messages_per_chat), now)
            self._chats[chat_key] = context
        stored_entry = dict(entry)
        text = stored_entry.get("text")
        if isinstance(text, str) and len(text) > self.max_text_chars:
            stored_entry["text"] = text[: self.max_text_chars]
        msg_id = stored_entry.get("msg_id")
        if msg_id is not None:
            target_id = str(msg_id)
            for idx, (existing_seq, existing_entry) in enumerate(context.messages):
                existing_id = existing_entry.get("msg_id")
                if existing_id is not None and str(existing_id) == target_id:
                    context.messages[idx] = (existing_seq, stored_entry)
                    context.last_access = now
                    self._chats.move_to_end(chat_key)
                    self._prune(now)
                    return
        seq = context.next_seq
        context.next_seq += 1
        context.messages.append((seq, stored_entry))
        context.last_access = now
        self._chats.move_to_end(chat_key)
        self._prune(now)

    def snapshot(self, chat_key: str) -> list[dict]:
        now = self._clock()
        self._prune(now)
        context = self._chats.get(chat_key)
        if context is None:
            return []
        context.last_access = now
        self._chats.move_to_end(chat_key)
        return [entry for _, entry in context.messages]

    def snapshot_for_render(self, chat_key: str) -> tuple[list[tuple[int, dict]], int]:
        now = self._clock()
        self._prune(now)
        context = self._chats.get(chat_key)
        if context is None:
            return [], 0
        context.last_access = now
        self._chats.move_to_end(chat_key)
        return list(context.messages), context.render_anchor

    def set_render_anchor(self, chat_key: str, anchor: int) -> None:
        context = self._chats.get(chat_key)
        if context is not None:
            context.render_anchor = anchor

    def is_hydrated(self, chat_key: str) -> bool:
        now = self._clock()
        self._prune(now)
        context = self._chats.get(chat_key)
        return bool(context and context.hydrated)

    def mark_hydrated(self, chat_key: str) -> None:
        now = self._clock()
        self._prune(now)
        context = self._chats.get(chat_key)
        if context is None:
            context = _ChatContext(deque(maxlen=self.messages_per_chat), now, hydrated=True)
            self._chats[chat_key] = context
        else:
            context.hydrated = True
            context.last_access = now
        self._chats.move_to_end(chat_key)
        self._prune(now)

    def is_store_loaded(self, chat_key: str) -> bool:
        now = self._clock()
        self._prune(now)
        context = self._chats.get(chat_key)
        return bool(context and context.store_loaded)

    def mark_store_loaded(self, chat_key: str) -> None:
        now = self._clock()
        self._prune(now)
        context = self._chats.get(chat_key)
        if context is None:
            context = _ChatContext(deque(maxlen=self.messages_per_chat), now, store_loaded=True)
            self._chats[chat_key] = context
        else:
            context.store_loaded = True
            context.last_access = now
        self._chats.move_to_end(chat_key)
        self._prune(now)

    def merge_history(self, chat_key: str, entries: list[dict]) -> int:
        """Merge chronological backfilled/restored entries with live items without losing live content."""
        if not entries:
            return 0
        now = self._clock()
        self._prune(now)
        context = self._chats.get(chat_key)
        if context is None:
            context = _ChatContext(deque(maxlen=self.messages_per_chat), now)
            self._chats[chat_key] = context

        existing_sequenced = list(context.messages)
        existing_items = [entry for _, entry in existing_sequenced]
        existing_by_id: dict[str, tuple[int, dict]] = {}
        for idx, entry in enumerate(existing_items):
            msg_id = entry.get("msg_id")
            if msg_id is not None and str(msg_id) not in existing_by_id:
                existing_by_id[str(msg_id)] = (idx, entry)

        incoming_dedup: list[tuple[int, dict]] = []
        incoming_pos_by_id: dict[str, int] = {}
        seen_incoming_ids: set[str] = set()
        for inc_idx, entry in enumerate(entries):
            msg_id = entry.get("msg_id")
            id_key = str(msg_id) if msg_id is not None else None
            if id_key is not None:
                if id_key in seen_incoming_ids:
                    continue
                seen_incoming_ids.add(id_key)
                incoming_pos_by_id[id_key] = inc_idx
                if id_key in existing_by_id:
                    continue
            stored = dict(entry)
            text = stored.get("text")
            if isinstance(text, str) and len(text) > self.max_text_chars:
                stored["text"] = text[: self.max_text_chars]
            incoming_dedup.append((inc_idx, stored))

        if not incoming_dedup:
            context.last_access = now
            self._chats.move_to_end(chat_key)
            self._prune(now)
            return 0

        # Build tagged candidate pool: (entry, is_new, rank_group, rank_index)
        candidates: list[tuple[dict, bool, int, int]] = []
        for inc_idx, stored in incoming_dedup:
            candidates.append((stored, True, 0, inc_idx))
        for exist_idx, entry in enumerate(existing_items):
            msg_id = entry.get("msg_id")
            id_key = str(msg_id) if msg_id is not None else None
            if id_key is not None and id_key in incoming_pos_by_id:
                candidates.append((entry, False, 0, incoming_pos_by_id[id_key]))
            else:
                candidates.append((entry, False, 1, exist_idx))

        numeric_ids = [_numeric_msg_id(item[0]) for item in candidates]
        if all(num is not None for num in numeric_ids):
            ordered = [
                candidate
                for _, candidate in sorted(
                    zip(numeric_ids, candidates, strict=True),
                    key=lambda pair: (pair[0], pair[1][2], pair[1][3]),
                )
            ]
        else:
            ordered = sorted(
                candidates,
                key=lambda item: (_entry_timestamp(item[0]), item[2], item[3]),
            )

        retained = ordered[-self.messages_per_chat :]
        added_count = sum(1 for _, is_new, _, _ in retained if is_new)
        combined = [entry for entry, _, _, _ in retained]

        if added_count == 0 and combined == existing_items:
            context.last_access = now
            self._chats.move_to_end(chat_key)
            self._prune(now)
            return 0

        new_anchor = 0
        if context.render_anchor > 0 and existing_sequenced:
            anchor_entry = next(
                (entry for seq, entry in existing_sequenced if seq >= context.render_anchor),
                None,
            )
            if anchor_entry is not None:
                anchor_id = anchor_entry.get("msg_id")
                anchor_id_key = str(anchor_id) if anchor_id is not None else None
                for idx, entry in enumerate(combined):
                    if entry is anchor_entry or (
                        anchor_id_key is not None
                        and entry.get("msg_id") is not None
                        and str(entry.get("msg_id")) == anchor_id_key
                    ):
                        new_anchor = idx
                        break

        context.messages = deque(
            ((idx, item) for idx, item in enumerate(combined)),
            maxlen=self.messages_per_chat,
        )
        context.next_seq = len(combined)
        context.render_anchor = new_anchor
        context.last_access = now
        self._chats.move_to_end(chat_key)
        self._prune(now)
        return added_count

    def prepend_missing(self, chat_key: str, entries: list[dict]) -> int:
        return self.merge_history(chat_key, entries)


_context_buffer: ContextBuffer | None = None
RECENT_CONTEXT_MAX_CHARS = 12_000
_OLDER_EXCERPT_CHARS = 140
_RECENT_EXPAND_COUNT = 6


def _get_buffer() -> ContextBuffer:
    """Build the buffer on first use so importing this module reads no config."""
    global _context_buffer
    if _context_buffer is None:
        runtime = get_settings().runtime
        _context_buffer = ContextBuffer(
            max_chats=runtime.context_max_chats,
            messages_per_chat=runtime.context_messages_per_chat,
            ttl_seconds=runtime.context_ttl_seconds,
            max_text_chars=runtime.context_message_chars,
        )
    return _context_buffer


def reset_context_buffer() -> None:
    """Drop the buffer; used by tests and by settings reloads."""
    global _context_buffer
    _context_buffer = None


def _get_chat_key(platform: str, chat_id: int | str, coordination_scope: str | None) -> str:
    return chat_scope_key(coordination_scope or platform, platform, chat_id)


def compact_user_id(user_id: int | str) -> str:
    """Shorten standard WhatsApp JIDs while preserving unique user identity."""
    raw = str(user_id)
    if raw.endswith("@s.whatsapp.net"):
        return raw.removesuffix("@s.whatsapp.net")
    return raw


def _slice_utf16(text: str, offset: int, length: int) -> str:
    if not text or offset < 0 or length <= 0:
        return ""
    encoded = text.encode("utf-16-le")
    chunk = encoded[offset * 2 : (offset + length) * 2]
    return chunk.decode("utf-16-le", errors="ignore")


def mentioned_users(msg: UnifiedMessage) -> list[str]:
    extracted: list[str] = []
    for entities, source in ((msg.entities, msg.text or ""), (msg.caption_entities, msg.caption or "")):
        for entity in entities:
            if entity.type not in {"MENTION", "TEXT_MENTION"}:
                continue
            if entity.user is not None:
                extracted.append(compact_user_id(entity.user.id))
            elif entity.type == "MENTION":
                handle = _slice_utf16(source, entity.offset, entity.length).strip()
                if handle.startswith("@") and len(handle) > 1:
                    extracted.append(handle)
    return list(dict.fromkeys(extracted))


def mentioned_user_labels(msg: UnifiedMessage) -> list[str]:
    """Return human-readable mention labels (with speaker names and [u:id]) for <target_options>."""
    labels: list[str] = []
    for entities, source in ((msg.entities, msg.text or ""), (msg.caption_entities, msg.caption or "")):
        for entity in entities:
            if entity.type not in {"MENTION", "TEXT_MENTION"}:
                continue
            if entity.user is not None:
                uid = compact_user_id(entity.user.id)
                if entity.user.is_self:
                    labels.append(f"you [u:{uid}]")
                else:
                    name = (entity.user.full_name or entity.user.first_name or "").strip()
                    if name and name != uid and name != str(entity.user.id):
                        labels.append(f"{' '.join(name.split())[:80]} [u:{uid}]")
                    else:
                        labels.append(f"[u:{uid}]")
            elif entity.type == "MENTION":
                handle = _slice_utf16(source, entity.offset, entity.length).strip()
                if handle.startswith("@") and len(handle) > 1:
                    labels.append(handle)
    return list(dict.fromkeys(labels))


def reply_parent_id(msg: UnifiedMessage) -> int | str | None:
    if msg.reply_to_message_id is not None:
        return msg.reply_to_message_id
    return msg.reply_to_message.id if msg.reply_to_message else None


_IMAGE_DOCUMENT_MIME_TYPES = frozenset({"image/jpeg", "image/png", "image/webp"})


def _build_message_entry(msg: UnifiedMessage) -> dict | None:
    if not msg.chat or not msg.from_user:
        return None

    compact_uid = compact_user_id(msg.from_user.id)
    user_name = msg.from_user.full_name or msg.from_user.first_name
    if msg.from_user.username and msg.from_user.username.lstrip("@") != compact_uid:
        user_name += f" (@{msg.from_user.username})"

    is_image_doc = bool(msg.document and (msg.document.mime_type or "").lower() in _IMAGE_DOCUMENT_MIME_TYPES)
    sticker = f"sticker {msg.sticker.emoji or ''}".strip() if msg.sticker else None
    media_types = tuple(
        label
        for label, present in (
            ("photo", msg.photo or is_image_doc),
            (sticker, msg.sticker),
            ("video", msg.video),
            ("animation", msg.animation),
            ("voice", msg.voice),
            ("audio", msg.audio),
            ("document", msg.document and not is_image_doc),
        )
        if present
    )
    parent = msg.reply_to_message
    parent_id = reply_parent_id(msg)
    parent_author = parent.from_user if parent else None

    entry = {
        "platform": msg.platform,
        "msg_id": msg.id,
        "user_id": msg.from_user.id,
        "user_name": user_name,
        "text": msg.text or msg.caption or "",
        "media_types": media_types,
        "reply_to_id": parent_id,
        "reply_to_user_id": parent_author.id if parent_author else None,
        "mentioned_users": mentioned_users(msg),
        "timestamp": msg.date or time.time(),
    }
    if msg.from_user.is_self:
        entry["is_bot"] = True
    return entry


def add_message_to_context(msg: UnifiedMessage, *, coordination_scope: str | None = None) -> None:
    entry = _build_message_entry(msg)
    if entry is None:
        return
    chat_key = _get_chat_key(msg.platform, msg.chat.id, coordination_scope)
    _get_buffer().append(chat_key, entry)
    persist_chat_entries(platform=msg.platform, chat_key=chat_key, entries=(entry,), overwrite=True)


def is_chat_history_hydrated(
    platform: str, chat_id: int | str, *, coordination_scope: str | None = None
) -> bool:
    return _get_buffer().is_hydrated(_get_chat_key(platform, chat_id, coordination_scope))


def mark_chat_history_hydrated(
    platform: str, chat_id: int | str, *, coordination_scope: str | None = None
) -> None:
    _get_buffer().mark_hydrated(_get_chat_key(platform, chat_id, coordination_scope))


def is_chat_store_loaded(platform: str, chat_id: int | str, *, coordination_scope: str | None = None) -> bool:
    return _get_buffer().is_store_loaded(_get_chat_key(platform, chat_id, coordination_scope))


async def restore_chat_history(
    platform: str, chat_id: int | str, *, coordination_scope: str | None = None
) -> int:
    """Restore persisted SQLite entries into RAM once per cold/evicted chat without losing live entries."""
    buffer = _get_buffer()
    chat_key = _get_chat_key(platform, chat_id, coordination_scope)
    if buffer.is_store_loaded(chat_key):
        return 0
    persisted = await load_persisted_chat_entries(platform, chat_key)
    buffer.mark_store_loaded(chat_key)
    if not persisted:
        return 0
    return buffer.merge_history(chat_key, persisted)


def seed_chat_history(
    platform: str,
    chat_id: int | str,
    messages: list[UnifiedMessage],
    *,
    coordination_scope: str | None = None,
) -> int:
    """Merge backfilled/synced chronological messages into RAM and persistent store."""
    entries = [entry for item in messages if (entry := _build_message_entry(item)) is not None]
    if not entries:
        return 0
    chat_key = _get_chat_key(platform, chat_id, coordination_scope)
    merged = _get_buffer().merge_history(chat_key, entries)
    persist_chat_entries(platform=platform, chat_key=chat_key, entries=entries, overwrite=False)
    return merged


def add_bot_message_to_context(
    *,
    platform: str,
    chat_id: int | str,
    msg_id: int | str,
    text: str | None,
    bot_user: UnifiedUser,
    reply_to_id: int | str | None = None,
    reply_to_user_id: int | str | None = None,
    media_type: str | None = None,
    timestamp: float | None = None,
    coordination_scope: str | None = None,
) -> None:
    if not bot_user:
        return

    compact_uid = compact_user_id(bot_user.id)
    user_name = bot_user.full_name or bot_user.first_name or "Bot"
    if bot_user.username and bot_user.username.lstrip("@") != compact_uid:
        user_name += f" (@{bot_user.username})"
    chat_key = _get_chat_key(platform, chat_id, coordination_scope)
    entry = {
        "platform": platform,
        "msg_id": msg_id,
        "user_id": bot_user.id,
        "user_name": user_name,
        "text": text or "",
        "media_types": (media_type,) if media_type else (),
        "is_bot": True,
        "reply_to_id": reply_to_id,
        "reply_to_user_id": reply_to_user_id,
        "timestamp": timestamp or time.time(),
    }
    _get_buffer().append(chat_key, entry)
    persist_chat_entries(platform=platform, chat_key=chat_key, entries=(entry,), overwrite=True)


def buffered_chat_messages(
    platform: str, chat_id: int | str, *, coordination_scope: str | None = None
) -> list[dict]:
    return _get_buffer().snapshot(_get_chat_key(platform, chat_id, coordination_scope))


def text_excerpt(text: str, limit: int) -> str:
    """Keep the opening and the end, with an explicit gap between them."""
    if len(text) <= limit:
        return text
    if limit <= 1:
        return "…" if limit == 1 else ""
    head = (limit - 1) * 3 // 5
    tail = limit - 1 - head
    return f"{text[:head]}…{text[-tail:]}"


def _history_header(message: dict) -> str:
    try:
        time_string = datetime.fromtimestamp(message["timestamp"]).strftime("%H:%M:%S")
    except (OSError, OverflowError, TypeError, ValueError):
        time_string = "?"
    name = "you" if message.get("is_bot") else " ".join(message["user_name"].split())[:80]
    uid = compact_user_id(message["user_id"])
    fields = [time_string, f"(id:{message['msg_id']})", f"{name} [u:{uid}]"]
    if message["reply_to_id"] is not None:
        fields.append(f"reply:{message['reply_to_id']}")
    if message.get("reply_to_user_id") is not None:
        fields.append(f"to:u:{compact_user_id(message['reply_to_user_id'])}")
    if mentions := message.get("mentioned_users"):
        fields.append(f"mentions:{','.join(compact_user_id(item) for item in mentions[:8])}")
    if media := message["media_types"]:
        fields.append(f"[{', '.join(media)}]")
    return " ".join(fields)


def _history_line(header: str, text: str, limit: int) -> str:
    return f"{header} {json.dumps(text_excerpt(text, limit), ensure_ascii=False)}" if text else header


def get_recent_context_with_stats(
    platform: str,
    chat_id: int | str,
    current_msg_id: int | str | None = None,
    *,
    coordination_scope: str | None = None,
    max_chars: int = RECENT_CONTEXT_MAX_CHARS,
    max_messages: int | None = None,
) -> RecentContextStats:
    """Render chronological history with cache-stable windowing and return render stats."""
    buffer = _get_buffer()
    chat_key = _get_chat_key(platform, chat_id, coordination_scope)
    sequenced, anchor = buffer.snapshot_for_render(chat_key)
    buffered_count = len(sequenced)

    if max_messages is None and sequenced:
        oldest_seq = sequenced[0][0]
        if oldest_seq > anchor:
            # Advance the rendered window in fixed strides so consecutive turns share
            # a stable prefix instead of shifting line 1 on every rollover message.
            stride = max(1, min(16, buffer.messages_per_chat // 3))
            anchor = ((oldest_seq + stride - 1) // stride) * stride
            max_anchor = sequenced[-1][0]
            if anchor > max_anchor:
                anchor = oldest_seq
            buffer.set_render_anchor(chat_key, anchor)
        messages = [entry for seq, entry in sequenced if seq >= anchor]
    else:
        messages = [entry for _, entry in sequenced]

    rows = []
    seen = {str(current_msg_id)} if current_msg_id is not None else set()
    remaining = max_chars
    for message in reversed(messages):
        if max_messages is not None and len(rows) == max_messages:
            break
        message_id = str(message["msg_id"])
        if message_id in seen:
            continue
        seen.add(message_id)
        header = _history_header(message)
        text = message["text"]
        base_limit = 120 if len(rows) < _RECENT_EXPAND_COUNT else _OLDER_EXCERPT_CHARS
        limit = min(len(text), base_limit)
        line = _history_line(header, text, limit)
        if len(line) + 1 > remaining:
            break
        rows.append((message_id, header, text, limit, line))
        remaining -= len(line) + 1

    if sum(len(text) - limit for _, _, text, limit, _ in rows) <= remaining:
        full_lines = [_history_line(header, text, len(text)) for _, header, text, _, _ in reversed(rows)]
        full_history = "\n".join(full_lines)
        if len(full_history) <= max_chars:
            return RecentContextStats(
                rendered=full_history,
                complete_ids={message_id for message_id, *_ in rows},
                included_messages=len(rows),
                buffered_messages=buffered_count,
                excerpted_messages=0,
                render_anchor=anchor,
                chars=len(full_history),
            )

    lines = []
    complete_ids = set()
    recent_count = min(_RECENT_EXPAND_COUNT, len(rows))
    for index, (message_id, header, text, limit, line) in enumerate(rows):
        # Keep older turns at a fixed deterministic excerpt so their bytes stay
        # identical across turns; spend remaining budget on the newest turns only.
        if index < recent_count:
            allowance = remaining // max(1, recent_count - index)
            target = min(len(text), 1_200, limit + allowance)
            if target > limit:
                expanded = _history_line(header, text, target)
                growth = len(expanded) - len(line)
                if growth > allowance:
                    target = limit + (target - limit) * allowance // growth
                    expanded = _history_line(header, text, target)
                if len(expanded) - len(line) <= allowance:
                    remaining -= len(expanded) - len(line)
                    limit, line = target, expanded
        if limit == len(text):
            complete_ids.add(message_id)
        lines.append(line)

    rendered = "\n".join(reversed(lines))
    return RecentContextStats(
        rendered=rendered,
        complete_ids=complete_ids,
        included_messages=len(rows),
        buffered_messages=buffered_count,
        excerpted_messages=len(rows) - len(complete_ids),
        render_anchor=anchor,
        chars=len(rendered),
    )


def get_recent_context(
    platform: str,
    chat_id: int | str,
    current_msg_id: int | str | None = None,
    *,
    coordination_scope: str | None = None,
    max_chars: int = RECENT_CONTEXT_MAX_CHARS,
    max_messages: int | None = None,
) -> tuple[str, set[str]]:
    """Render chronological history and return the IDs whose text appears in full."""
    stats = get_recent_context_with_stats(
        platform,
        chat_id,
        current_msg_id,
        coordination_scope=coordination_scope,
        max_chars=max_chars,
        max_messages=max_messages,
    )
    return stats.rendered, stats.complete_ids


def _recent_media(
    platform: str,
    chat_id: int | str,
    *,
    allowed: Callable[[str | None], bool],
    max_count: int,
    coordination_scope: str | None,
) -> list[dict]:
    result = []
    for message in reversed(_get_buffer().snapshot(_get_chat_key(platform, chat_id, coordination_scope))):
        media_type = next((label for label in message["media_types"] if allowed(label)), None)
        if media_type:
            result.append(
                {
                    "msg_id": message["msg_id"],
                    "user_name": message["user_name"],
                    "media_type": media_type,
                    "timestamp": message["timestamp"],
                }
            )
            if len(result) >= max_count:
                break
    return result


def get_recent_media_messages(
    platform: str, chat_id: int | str, max_count: int = 10, *, coordination_scope: str | None = None
) -> list[dict]:
    return _recent_media(
        platform,
        chat_id,
        allowed=lambda media_type: (
            media_type == "photo" or bool(media_type and media_type.startswith("sticker"))
        ),
        max_count=max_count,
        coordination_scope=coordination_scope,
    )


def get_recent_audio_messages(
    platform: str, chat_id: int | str, max_count: int = 10, *, coordination_scope: str | None = None
) -> list[dict]:
    return _recent_media(
        platform,
        chat_id,
        allowed=lambda media_type: media_type in {"voice", "audio"},
        max_count=max_count,
        coordination_scope=coordination_scope,
    )


def _history_match(entry: dict, text: str) -> dict:
    return {
        "message_id": str(entry["msg_id"]),
        "sender": entry["user_name"],
        "timestamp": datetime.fromtimestamp(entry["timestamp"]).astimezone().isoformat(),
        "text": text,
        "media_types": list(entry["media_types"]),
    }


def search_chat_history(
    msg: UnifiedMessage,
    query: str = "",
    *,
    coordination_scope: str,
    sender: str | None = None,
    media_type: str | None = None,
    limit: int = 5,
) -> list[dict]:
    """Find recent literal matches within the triggering chat's context."""
    messages = buffered_chat_messages(msg.platform, msg.chat.id, coordination_scope=coordination_scope)
    query = query.casefold()
    sender_filter = sender.casefold() if sender else None
    seen = {str(msg.id)}
    results = []
    for entry in reversed(messages):
        message_id = str(entry["msg_id"])
        if message_id in seen:
            continue
        seen.add(message_id)
        if media_type and not any(label.split(" ", 1)[0] == media_type for label in entry["media_types"]):
            continue
        text = entry["text"]
        position = text.casefold().find(query)
        if position == -1:
            continue
        if sender_filter:
            sender_text = f"{entry['user_name']} {compact_user_id(entry['user_id'])}".casefold()
            if sender_filter not in sender_text:
                continue
        snippet_start = max(0, min(position - 80, len(text) - 600))
        results.append(_history_match(entry, text[snippet_start : snippet_start + 600]))
        if len(results) == limit:
            break
    return results


def get_chat_history_message(msg: UnifiedMessage, message_id: str, *, coordination_scope: str) -> list[dict]:
    """Return the retained text for one message from this chat without a platform fetch."""
    messages = buffered_chat_messages(msg.platform, msg.chat.id, coordination_scope=coordination_scope)
    for entry in reversed(messages):
        if str(entry["msg_id"]) == message_id:
            return [_history_match(entry, entry["text"])]
    return []
