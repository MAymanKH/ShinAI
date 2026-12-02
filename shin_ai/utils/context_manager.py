"""Bounded, process-local short-term conversation context."""

from __future__ import annotations

import json
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from shin_ai.platforms.models import UnifiedMessage, UnifiedUser
from shin_ai.settings import get_settings
from shin_ai.utils.chat_identity import chat_scope_key


@dataclass(slots=True)
class _ChatContext:
    messages: deque[dict]
    last_access: float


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
        context.messages.append(stored_entry)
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
        return list(context.messages)


_context_buffer: ContextBuffer | None = None
RECENT_CONTEXT_MAX_CHARS = 12_000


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


def mentioned_users(msg: UnifiedMessage) -> list[str]:
    return list(
        dict.fromkeys(
            str(entity.user.id)
            for entity in msg.entities + msg.caption_entities
            if entity.type in {"MENTION", "TEXT_MENTION"} and entity.user is not None
        )
    )


def reply_parent_id(msg: UnifiedMessage) -> int | str | None:
    if msg.reply_to_message_id is not None:
        return msg.reply_to_message_id
    return msg.reply_to_message.id if msg.reply_to_message else None


def add_message_to_context(msg: UnifiedMessage, *, coordination_scope: str | None = None) -> None:
    if not msg.chat or not msg.from_user:
        return

    user_name = msg.from_user.first_name
    if msg.from_user.username:
        user_name += f" (@{msg.from_user.username})"

    sticker = f"sticker {msg.sticker.emoji or ''}".strip() if msg.sticker else None
    media_types = tuple(
        label
        for label, present in (
            ("photo", msg.photo),
            (sticker, msg.sticker),
            ("video", msg.video),
            ("animation", msg.animation),
            ("voice", msg.voice),
            ("audio", msg.audio),
            ("document", msg.document),
        )
        if present
    )
    parent = msg.reply_to_message
    parent_id = reply_parent_id(msg)
    parent_author = parent.from_user if parent else None

    _get_buffer().append(
        _get_chat_key(msg.platform, msg.chat.id, coordination_scope),
        {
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
        },
    )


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

    user_name = bot_user.first_name or "Bot"
    if bot_user.username:
        user_name += f" (@{bot_user.username})"
    _get_buffer().append(
        _get_chat_key(platform, chat_id, coordination_scope),
        {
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
        },
    )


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
    fields = [time_string, f"(id:{message['msg_id']})", f"{name} [u:{message['user_id']}]"]
    if message["reply_to_id"] is not None:
        fields.append(f"reply:{message['reply_to_id']}")
    if message.get("reply_to_user_id") is not None:
        fields.append(f"to:u:{message['reply_to_user_id']}")
    if mentions := message.get("mentioned_users"):
        fields.append(f"mentions:{','.join(mentions[:8])}")
    if media := message["media_types"]:
        fields.append(f"[{', '.join(media)}]")
    return " ".join(fields)


def _history_line(header: str, text: str, limit: int) -> str:
    return f"{header} {json.dumps(text_excerpt(text, limit), ensure_ascii=False)}" if text else header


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
    messages = buffered_chat_messages(platform, chat_id, coordination_scope=coordination_scope)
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
        limit = min(len(text), 120)
        line = _history_line(header, text, limit)
        if len(line) + 1 > remaining:
            break
        rows.append((message_id, header, text, limit, line))
        remaining -= len(line) + 1

    if sum(len(text) - limit for _, _, text, limit, _ in rows) <= remaining:
        full_lines = [_history_line(header, text, len(text)) for _, header, text, _, _ in reversed(rows)]
        full_history = "\n".join(full_lines)
        if len(full_history) <= max_chars:
            return full_history, {message_id for message_id, *_ in rows}

    lines = []
    complete_ids = set()
    recent_count = min(6, len(rows))
    for index, (message_id, header, text, limit, line) in enumerate(rows):
        # Reserve a place for older turns before giving more room to recent ones.
        allowance = remaining // max(1, recent_count - index)
        target = min(len(text), 1_200 if index < recent_count else 400, limit + allowance)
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
    return "\n".join(reversed(lines)), complete_ids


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
    }


def search_chat_history(
    msg: UnifiedMessage,
    query: str,
    *,
    coordination_scope: str,
    sender: str | None = None,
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
        text = entry["text"]
        position = text.casefold().find(query)
        if position == -1:
            continue
        if sender_filter and sender_filter not in entry["user_name"].casefold():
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
