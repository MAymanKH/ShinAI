"""Scoped chat-context entry construction, persistence helpers, and history search."""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable, Sequence
from datetime import datetime
from typing import Any

from shin_ai.core.request_context import get_matching_interaction_history
from shin_ai.core.transcript import entry_timestamp, sanitize_display_name
from shin_ai.platforms.models import UnifiedMessage, UnifiedUser, is_inline_image
from shin_ai.services.history_store import (
    ChatHistoryStore,
    close_chat_context_store,
    get_history_store,
    is_expired_relative,
    preserve_reply_hints,
    reset_context_buffer,
)
from shin_ai.settings import get_settings
from shin_ai.utils.chat_identity import (
    chat_scope_key,
    compact_user_id,
    normalize_chat_id,
    normalize_thread_id,
    user_id_local_part,
)
from shin_ai.utils.logger_config import logger

__all__ = [
    "ChatHistoryStore",
    "_get_store",
    "add_bot_message_to_context_async",
    "add_message_to_context",
    "add_message_to_context_async",
    "buffered_chat_messages",
    "build_message_entry",
    "close_chat_context_store",
    "get_chat_history_message",
    "get_recent_audio_messages",
    "get_recent_media_messages",
    "is_expired_relative",
    "load_chat_history_async",
    "load_chat_media_descriptor_async",
    "mentioned_users",
    "preserve_reply_hints",
    "reconcile_and_load_history_async",
    "reply_parent_id",
    "reset_context_buffer",
    "same_message_scope",
    "save_chat_media_descriptors",
    "save_chat_media_descriptors_async",
    "scoped_chat_messages",
    "search_chat_history",
    "seed_chat_history",
    "valid_reply_parent",
]


def _get_store() -> ChatHistoryStore:
    """Return the active ChatHistoryStore using current runtime settings."""
    return get_history_store(runtime=get_settings().runtime)


def _get_chat_key(
    platform: str,
    chat_id: int | str,
    coordination_scope: str | None,
    *,
    thread_id: int | str | None = None,
) -> str:
    return chat_scope_key(coordination_scope or platform, platform, chat_id, thread_id=thread_id)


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


def _matches_chat_scope(
    msg: UnifiedMessage,
    *,
    platform: str,
    chat_id: int | str,
    thread_id: int | str | None,
) -> bool:
    norm_platform = str(platform or "").strip().lower()
    if not norm_platform or str(msg.platform or "").strip().lower() != norm_platform or not msg.chat:
        return False
    if normalize_chat_id(norm_platform, msg.chat.id) != normalize_chat_id(norm_platform, chat_id):
        return False
    return normalize_thread_id(msg.chat.thread_id) == normalize_thread_id(thread_id)


def same_message_scope(candidate: UnifiedMessage, target: UnifiedMessage) -> bool:
    """Return True when `candidate` shares `target`'s normalized platform, chat, and topic/thread."""
    if not target.chat:
        return False
    return _matches_chat_scope(
        candidate,
        platform=target.platform,
        chat_id=target.chat.id,
        thread_id=target.chat.thread_id,
    )


def _declared_reply_id(msg: UnifiedMessage) -> int | str | None:
    raw = msg.reply_to_message_id
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, str) and not raw.strip():
        return None
    return raw


def valid_reply_parent(
    msg: UnifiedMessage,
    *,
    deleted_ids: set[str] | frozenset[str] = frozenset(),
) -> UnifiedMessage | None:
    """Return `msg.reply_to_message` only when scope, declared reply ID (if any), and deletion state match."""
    parent = msg.reply_to_message
    if parent is None or parent.id is None or isinstance(parent.id, bool):
        return None
    declared_id = _declared_reply_id(msg)
    if declared_id is not None and str(parent.id) != str(declared_id):
        return None
    if not same_message_scope(parent, msg):
        return None
    if str(parent.id) in deleted_ids:
        return None
    return parent


def reply_parent_id(msg: UnifiedMessage) -> int | str | None:
    if msg.reply_to_message is not None:
        parent = valid_reply_parent(msg)
        return parent.id if parent is not None else None
    return _declared_reply_id(msg)


def _is_redundant_handle(username: str, user_id: int | str) -> bool:
    if not username:
        return False
    return username in {compact_user_id(user_id), user_id_local_part(user_id)}


def build_message_entry(
    msg: UnifiedMessage,
    *,
    max_text_chars: int | None = None,
    deleted_ids: set[str] | frozenset[str] = frozenset(),
) -> dict[str, Any] | None:
    """Convert a UnifiedMessage into a JSON-safe history entry dict."""
    if not msg.chat or not msg.from_user:
        return None

    user_name = (msg.from_user.full_name or msg.from_user.first_name or "").strip()
    username = (msg.from_user.username or "").strip().lstrip("@")
    if _is_redundant_handle(username, msg.from_user.id):
        username = ""

    is_image_doc = is_inline_image(msg.document)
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
    parent = valid_reply_parent(msg, deleted_ids=deleted_ids)
    parent_id = reply_parent_id(msg)
    parent_author = parent.from_user if parent is not None else None

    text = msg.text or msg.caption or ""
    if max_text_chars is not None and len(text) > max_text_chars:
        text = text[:max_text_chars]

    entry: dict[str, Any] = {
        "platform": msg.platform,
        "msg_id": msg.id,
        "user_id": msg.from_user.id,
        "user_name": user_name,
        "text": text,
        "media_types": media_types,
        "reply_to_id": parent_id,
        "reply_to_user_id": parent_author.id if parent_author else None,
        "mentioned_users": mentioned_users(msg),
        "timestamp": msg.date if msg.date > 0 else 0.0,
    }
    if username:
        entry["username"] = username
    if parent_author is not None:
        if parent_author.is_self:
            entry["reply_to_is_bot"] = True
        else:
            raw_parent_name = (parent_author.full_name or parent_author.first_name or "").strip()
            if raw_parent_name:
                entry["reply_to_user_name"] = sanitize_display_name(raw_parent_name, is_bot=False)
    if msg.from_user.is_self:
        entry["is_bot"] = True
    return entry


def _build_timestamped_entry(
    msg: UnifiedMessage, *, deleted_ids: set[str] | frozenset[str] = frozenset()
) -> dict[str, Any] | None:
    entry = build_message_entry(msg, deleted_ids=deleted_ids)
    if entry is not None and entry["timestamp"] <= 0:
        entry["timestamp"] = time.time()
    return entry


def _write_entries_sync(
    chat_key: str,
    entries: Sequence[dict[str, Any]],
    *,
    overwrite: bool,
    label: str,
    reference_timestamp: float | None = None,
    uses_integer_message_ids: bool = True,
) -> int:
    try:
        return _get_store().upsert(
            chat_key,
            entries,
            overwrite=overwrite,
            reference_timestamp=reference_timestamp,
            uses_integer_message_ids=uses_integer_message_ids,
        )
    except (OSError, sqlite3.Error):
        logger.warning(
            "Could not persist %s",
            label,
            exc_info=True,
            extra={"event_name": "context_store.write_failed"},
        )
        return 0


async def _write_entries_async(
    chat_key: str,
    entries: Sequence[dict[str, Any]],
    *,
    overwrite: bool,
    label: str,
    uses_integer_message_ids: bool = True,
) -> None:
    store = _get_store()
    try:
        await store.run_async(
            store.upsert,
            chat_key,
            entries,
            overwrite=overwrite,
            uses_integer_message_ids=uses_integer_message_ids,
        )
    except (OSError, sqlite3.Error):
        logger.warning(
            "Could not persist %s",
            label,
            exc_info=True,
            extra={"event_name": "context_store.write_failed"},
        )


def add_message_to_context(
    msg: UnifiedMessage,
    *,
    coordination_scope: str | None = None,
    uses_integer_message_ids: bool = True,
) -> None:
    entry = _build_timestamped_entry(msg)
    if entry is None:
        return
    chat_key = _get_chat_key(msg.platform, msg.chat.id, coordination_scope, thread_id=msg.chat.thread_id)
    _write_entries_sync(
        chat_key,
        (entry,),
        overwrite=True,
        label="incoming chat context",
        uses_integer_message_ids=uses_integer_message_ids,
    )


async def add_message_to_context_async(
    msg: UnifiedMessage,
    *,
    coordination_scope: str | None = None,
    uses_integer_message_ids: bool = True,
) -> None:
    """Persist an incoming message off the asyncio event loop."""
    entry = _build_timestamped_entry(msg)
    if entry is None:
        return
    chat_key = _get_chat_key(msg.platform, msg.chat.id, coordination_scope, thread_id=msg.chat.thread_id)
    await _write_entries_async(
        chat_key,
        (entry,),
        overwrite=True,
        label="incoming chat context",
        uses_integer_message_ids=uses_integer_message_ids,
    )


async def add_bot_message_to_context_async(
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
    thread_id: int | str | None = None,
    uses_integer_message_ids: bool = True,
) -> None:
    """Persist an outgoing bot message off the asyncio event loop."""
    if not bot_user:
        return
    user_name = (bot_user.full_name or bot_user.first_name or "Bot").strip()
    username = (bot_user.username or "").strip().lstrip("@")
    if _is_redundant_handle(username, bot_user.id):
        username = ""
    entry: dict[str, Any] = {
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
    if username:
        entry["username"] = username
    chat_key = _get_chat_key(platform, chat_id, coordination_scope, thread_id=thread_id)
    await _write_entries_async(
        chat_key,
        (entry,),
        overwrite=True,
        label="outgoing bot context",
        uses_integer_message_ids=uses_integer_message_ids,
    )


def seed_chat_history(
    platform: str,
    chat_id: int | str,
    messages: list[UnifiedMessage],
    *,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
    reference_timestamp: float | None = None,
    uses_integer_message_ids: bool = True,
) -> int:
    """Insert missing backfilled or synced messages without overwriting live entries."""
    entries: list[dict[str, Any]] = []
    for item in messages:
        if not _matches_chat_scope(item, platform=platform, chat_id=chat_id, thread_id=thread_id):
            continue
        entry = _build_timestamped_entry(item)
        if entry is not None:
            entries.append(entry)
    if not entries:
        return 0
    chat_key = _get_chat_key(platform, chat_id, coordination_scope, thread_id=thread_id)
    return _write_entries_sync(
        chat_key,
        entries,
        overwrite=False,
        label="seeded chat history",
        reference_timestamp=reference_timestamp,
        uses_integer_message_ids=uses_integer_message_ids,
    )


def save_chat_media_descriptors(
    platform: str,
    chat_id: int | str,
    descriptors: Sequence[tuple[int | str, bytes]],
    *,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
    overwrite: bool = True,
) -> int:
    """Persist bounded platform media descriptors synchronously (for SDK callback threads)."""
    if not descriptors:
        return 0
    chat_key = _get_chat_key(platform, chat_id, coordination_scope, thread_id=thread_id)
    try:
        return _get_store().save_media_descriptors(chat_key, descriptors, overwrite=overwrite)
    except (OSError, sqlite3.Error):
        logger.warning(
            "Could not persist chat media descriptors",
            exc_info=True,
            extra={"event_name": "context_store.write_failed"},
        )
        return 0


async def save_chat_media_descriptors_async(
    platform: str,
    chat_id: int | str,
    descriptors: Sequence[tuple[int | str, bytes]],
    *,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
    overwrite: bool = True,
) -> None:
    """Persist bounded platform media descriptors off the asyncio event loop."""
    if not descriptors:
        return
    chat_key = _get_chat_key(platform, chat_id, coordination_scope, thread_id=thread_id)
    store = _get_store()
    try:
        await store.run_async(store.save_media_descriptors, chat_key, descriptors, overwrite=overwrite)
    except (OSError, sqlite3.Error):
        logger.warning(
            "Could not persist chat media descriptors",
            exc_info=True,
            extra={"event_name": "context_store.write_failed"},
        )


async def load_chat_media_descriptor_async(
    platform: str,
    chat_id: int | str,
    msg_id: int | str,
    *,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
) -> bytes | None:
    """Load one non-expired persisted media descriptor off the asyncio event loop."""
    chat_key = _get_chat_key(platform, chat_id, coordination_scope, thread_id=thread_id)
    store = _get_store()
    try:
        result = await store.run_async(store.load_media_descriptor, chat_key, msg_id)
        return bytes(result) if result is not None else None
    except (OSError, sqlite3.Error):
        logger.warning(
            "Could not load persisted chat media descriptor",
            exc_info=True,
            extra={"event_name": "context_store.read_failed"},
        )
        return None


async def reconcile_and_load_history_async(
    platform: str,
    chat_id: int | str,
    messages: Sequence[UnifiedMessage],
    *,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
    delete_ids: Sequence[int | str] = (),
    limit: int | None = None,
    reference_timestamp: float | None = None,
    uses_integer_message_ids: bool = True,
) -> tuple[list[dict[str, Any]], bool]:
    """Reconcile fresh entries + confirmed deletions and load scoped snapshot in one worker call."""
    deleted_set = frozenset(str(mid) for mid in delete_ids if mid is not None and not isinstance(mid, bool))
    entries: list[dict[str, Any]] = []
    for item in messages:
        if not _matches_chat_scope(item, platform=platform, chat_id=chat_id, thread_id=thread_id):
            continue
        entry = _build_timestamped_entry(item, deleted_ids=deleted_set)
        if entry is not None:
            entries.append(entry)
    chat_key = _get_chat_key(platform, chat_id, coordination_scope, thread_id=thread_id)
    store = _get_store()
    try:
        loaded = await store.run_async(
            store.reconcile_and_load,
            chat_key,
            entries,
            delete_ids=delete_ids,
            limit=limit,
            reference_timestamp=reference_timestamp,
            uses_integer_message_ids=uses_integer_message_ids,
        )
        return ([], False) if loaded is None else (list(loaded), True)
    except (OSError, sqlite3.Error):
        logger.warning(
            "Could not reconcile chat history",
            exc_info=True,
            extra={"event_name": "context_store.write_failed"},
        )
        fallback = await load_chat_history_async(
            platform,
            chat_id,
            coordination_scope=coordination_scope,
            thread_id=thread_id,
            limit=limit,
        )
        return fallback, False


async def load_chat_history_async(
    platform: str,
    chat_id: int | str,
    *,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load non-expired scoped messages from SQLite off the asyncio event loop."""
    chat_key = _get_chat_key(platform, chat_id, coordination_scope, thread_id=thread_id)
    store = _get_store()
    try:
        result = await store.run_async(store.load_messages, chat_key, limit=limit)
        return list(result) if result is not None else []
    except (OSError, sqlite3.Error):
        logger.warning(
            "Could not load persisted chat history",
            exc_info=True,
            extra={"event_name": "context_store.read_failed"},
        )
        return []


def buffered_chat_messages(
    platform: str,
    chat_id: int | str,
    *,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
) -> list[dict[str, Any]]:
    chat_key = _get_chat_key(platform, chat_id, coordination_scope, thread_id=thread_id)
    return _get_store().load_messages(chat_key)


async def scoped_chat_messages(
    msg: UnifiedMessage, *, coordination_scope: str | None
) -> list[dict[str, Any]]:
    """Use the interaction snapshot, falling back to a single off-loop read."""
    active = get_matching_interaction_history(
        platform=msg.platform,
        chat_id=msg.chat.id,
        coordination_scope=coordination_scope,
        thread_id=msg.chat.thread_id,
    )
    if active is not None:
        return active.entries
    return await load_chat_history_async(
        msg.platform,
        msg.chat.id,
        coordination_scope=coordination_scope,
        thread_id=msg.chat.thread_id,
    )


def _recent_media(
    messages: Sequence[dict[str, Any]],
    *,
    allowed: Callable[[str | None], bool],
    max_count: int,
) -> list[dict[str, Any]]:
    result = []
    for message in reversed(messages):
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
    messages: Sequence[dict[str, Any]], max_count: int = 10
) -> list[dict[str, Any]]:
    return _recent_media(
        messages,
        allowed=lambda media_type: (
            media_type == "photo" or bool(media_type and media_type.startswith("sticker"))
        ),
        max_count=max_count,
    )


def get_recent_audio_messages(
    messages: Sequence[dict[str, Any]], max_count: int = 10
) -> list[dict[str, Any]]:
    return _recent_media(
        messages,
        allowed=lambda media_type: media_type in {"voice", "audio"},
        max_count=max_count,
    )


def _history_match(entry: dict[str, Any], text: str) -> dict[str, Any]:
    display_name = str(entry.get("user_name") or "").strip()
    username = str(entry.get("username") or "").strip().lstrip("@")
    sender = f"{display_name} (@{username})" if username else display_name
    ts = entry_timestamp(entry)
    ts_str = datetime.fromtimestamp(ts).astimezone().isoformat() if ts > 0 else "unknown"
    return {
        "message_id": str(entry["msg_id"]),
        "sender": sender,
        "timestamp": ts_str,
        "text": text,
        "media_types": list(entry["media_types"]),
    }


def search_chat_history(
    msg: UnifiedMessage,
    query: str = "",
    *,
    messages: Sequence[dict[str, Any]],
    sender: str | None = None,
    media_type: str | None = None,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Find recent literal matches within the triggering chat (and topic/thread) context."""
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
            uname = entry.get("username", "")
            uname_part = f"@{uname} {uname}" if uname else ""
            sender_text = f"{entry['user_name']} {uname_part} {compact_user_id(entry['user_id'])}".casefold()
            if sender_filter.lstrip("@") not in sender_text:
                continue
        snippet_start = max(0, min(position - 80, len(text) - 600))
        results.append(_history_match(entry, text[snippet_start : snippet_start + 600]))
        if len(results) == limit:
            break
    return results


def get_chat_history_message(
    msg: UnifiedMessage, message_id: str, *, coordination_scope: str, messages: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Return retained text for one message from this interaction (including injected ancestors)."""
    active = get_matching_interaction_history(
        platform=msg.platform,
        chat_id=msg.chat.id,
        coordination_scope=coordination_scope,
        thread_id=msg.chat.thread_id,
    )
    if active is not None and message_id in active.deleted_ids:
        return []
    for entry in reversed(messages):
        if str(entry["msg_id"]) == message_id:
            return [_history_match(entry, entry["text"])]
    if active is not None:
        extra = active.extra_entries_by_id.get(message_id)
        if extra is not None:
            return [_history_match(extra, extra["text"])]
    return []
