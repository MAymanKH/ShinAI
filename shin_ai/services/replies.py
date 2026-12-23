"""
Replies Service

Tracks bot replies for reply chain detection.
"""

import asyncio
import hashlib
import json
import os
import threading
import uuid
from collections import OrderedDict
from typing import TYPE_CHECKING

from shin_ai.coordination.runtime import get_coordination_store
from shin_ai.paths import DATA_DIR
from shin_ai.platforms.base import PlatformAdapter
from shin_ai.platforms.models import UnifiedMessage
from shin_ai.services.media import extract_prompt
from shin_ai.settings import get_settings
from shin_ai.utils.chat_identity import chat_scope_key, normalize_chat_id, normalize_thread_id
from shin_ai.utils.context_manager import (
    buffered_chat_messages,
    compact_user_id,
    reply_parent_id,
    text_excerpt,
)
from shin_ai.utils.logger_config import logger

if TYPE_CHECKING:
    from shin_ai.coordination.store import CoordinationStore

REPLIES_FILE = DATA_DIR / "bot_replies.json"
_next_message_watch: OrderedDict[str, bool] = OrderedDict()

# In-memory cache of the replies file. Loaded lazily on first access.
_replies_cache: dict[str, list[str]] | None = None
_replies_dirty: bool = False
_replies_revision: int = 0

_FLUSH_INTERVAL_SECONDS = 30.0
_flush_task: asyncio.Task | None = None
_flush_file_lock = threading.Lock()


def set_next_message_watch(
    platform: str,
    chat_id: int | str,
    coordination_scope: str | None = None,
    *,
    thread_id: int | str | None = None,
) -> None:
    key = _reply_key(platform, chat_id, coordination_scope, thread_id=thread_id)
    if key not in _next_message_watch:
        while len(_next_message_watch) >= get_settings().runtime.context_max_chats:
            _next_message_watch.popitem(last=False)
    _next_message_watch[key] = True
    # Re-arming an existing watch must also refresh its recency, otherwise an
    # active chat can be evicted ahead of a dormant one.
    _next_message_watch.move_to_end(key)


async def check_and_clear_next_message_watch(
    platform: str,
    chat_id: int | str,
    *,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
    store: "CoordinationStore | None" = None,
) -> bool:
    key = _reply_key(platform, chat_id, coordination_scope, thread_id=thread_id)
    local_watch = _next_message_watch.pop(key, False)
    if not coordination_scope:
        return local_watch

    try:
        shared_watch = await (store or get_coordination_store()).delete(
            _shared_state_key("next", coordination_scope, chat_id, thread_id=thread_id)
        )
        return shared_watch or local_watch
    except Exception:
        logger.exception("Shared next-message marker lookup failed")
        return local_watch


def _reply_key(
    platform: str,
    chat_id: int | str,
    coordination_scope: str | None = None,
    *,
    thread_id: int | str | None = None,
) -> str:
    return chat_scope_key(coordination_scope or platform, platform, chat_id, thread_id=thread_id)


def _shared_state_key(
    kind: str,
    coordination_scope: str,
    chat_id: int | str,
    message_id: int | str | None = None,
    *,
    thread_id: int | str | None = None,
) -> str:
    identity = f"{coordination_scope}|{chat_id}"
    norm_thread = normalize_thread_id(thread_id)
    if norm_thread is not None:
        identity += f"|thread:{norm_thread}"
    if message_id is not None:
        identity += f"|{message_id}"
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    return f"reply-state:{kind}:{digest}"


def _load_cache_from_disk() -> dict[str, list[str]]:
    """Load saved bot replies from file. Called once at first access."""
    global _replies_cache
    if _replies_cache is not None:
        return _replies_cache

    if not REPLIES_FILE.exists():
        _replies_cache = {}
        return _replies_cache

    try:
        with open(REPLIES_FILE) as f:
            _replies_cache = json.load(f)
    except Exception:
        _replies_cache = {}

    if not isinstance(_replies_cache, dict):
        _replies_cache = {}
    while len(_replies_cache) > get_settings().runtime.context_max_chats:
        oldest_chat = next(iter(_replies_cache))
        _replies_cache.pop(oldest_chat, None)
    for chat_id, reply_ids in tuple(_replies_cache.items()):
        if not isinstance(reply_ids, list):
            _replies_cache.pop(chat_id, None)
        elif len(reply_ids) > 100:
            _replies_cache[chat_id] = reply_ids[-100:]

    return _replies_cache


async def _flush_to_disk() -> None:
    """Write the in-memory replies cache to disk asynchronously."""
    global _replies_dirty
    if not _replies_dirty or _replies_cache is None:
        return

    revision = _replies_revision
    snapshot = {chat_id: list(reply_ids) for chat_id, reply_ids in _replies_cache.items()}

    def _sync_write() -> None:
        with _flush_file_lock:
            if revision != _replies_revision:
                return
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            temporary_file = REPLIES_FILE.with_name(
                f".{REPLIES_FILE.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
            )
            try:
                with open(temporary_file, "w", encoding="utf-8") as file:
                    json.dump(snapshot, file)
                os.replace(temporary_file, REPLIES_FILE)
            finally:
                temporary_file.unlink(missing_ok=True)

    await asyncio.to_thread(_sync_write)
    if revision == _replies_revision:
        _replies_dirty = False


async def _flush_periodically() -> None:
    """Background task: flush to disk every _FLUSH_INTERVAL_SECONDS."""
    while True:
        await asyncio.sleep(_FLUSH_INTERVAL_SECONDS)
        try:
            await _flush_to_disk()
        except Exception as e:
            logger.error("Failed to flush replies cache to disk: %s", e)


def _ensure_flush_task() -> None:
    """Start the periodic flush task if not already running."""
    global _flush_task
    if _flush_task is None or _flush_task.done():
        _flush_task = asyncio.create_task(_flush_periodically())


async def save_reply(
    chat_id: int | str,
    message_id: int | str,
    platform: str | None = None,
    *,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
    store: "CoordinationStore | None" = None,
) -> None:
    """Save a bot reply for future chain detection.

    Writes to an in-memory cache and marks it dirty; a background task
    flushes to disk periodically to avoid blocking the event loop.
    """
    global _replies_dirty, _replies_revision
    _load_cache_from_disk()
    assert _replies_cache is not None

    scoped_chat_id = (
        _reply_key(platform, chat_id, coordination_scope, thread_id=thread_id) if platform else str(chat_id)
    )

    if scoped_chat_id not in _replies_cache:
        while len(_replies_cache) >= get_settings().runtime.context_max_chats:
            oldest_chat = next(iter(_replies_cache))
            _replies_cache.pop(oldest_chat, None)
        _replies_cache[scoped_chat_id] = []

    _replies_cache[scoped_chat_id].append(str(message_id))
    if platform:
        set_next_message_watch(platform, chat_id, coordination_scope, thread_id=thread_id)

    # Keep only last 100 replies per chat
    if len(_replies_cache[scoped_chat_id]) > 100:
        _replies_cache[scoped_chat_id] = _replies_cache[scoped_chat_id][-100:]

    _replies_dirty = True
    _replies_revision += 1
    _ensure_flush_task()

    if coordination_scope:
        try:
            shared_store = store or get_coordination_store()
            await shared_store.set(
                _shared_state_key("message", coordination_scope, chat_id, message_id, thread_id=thread_id),
                "1",
                ttl_seconds=get_settings().coordination.reply_state_ttl_seconds,
            )
            await shared_store.set(
                _shared_state_key("next", coordination_scope, chat_id, thread_id=thread_id),
                "1",
                ttl_seconds=get_settings().coordination.reply_state_ttl_seconds,
            )
        except Exception:
            logger.exception("Shared bot-reply marker update failed")


async def shutdown_replies_service() -> None:
    """Stop background work, persist pending replies, and release caches."""
    global _flush_task, _replies_cache, _replies_dirty, _replies_revision

    flush_task = _flush_task
    _flush_task = None
    if flush_task is not None:
        flush_task.cancel()
        await asyncio.gather(flush_task, return_exceptions=True)

    try:
        await _flush_to_disk()
    except Exception:
        logger.exception("Failed to flush replies cache during shutdown")
    finally:
        _replies_cache = None
        _replies_dirty = False
        _replies_revision = 0
        _next_message_watch.clear()


async def check_reply_chain(
    msg: UnifiedMessage,
    *,
    coordination_scope: str | None = None,
    store: "CoordinationStore | None" = None,
) -> bool:
    if msg.reply_to_message and msg.reply_to_message.from_user and msg.reply_to_message.from_user.is_self:
        return True

    if msg.reply_to_message_id:
        _load_cache_from_disk()
        assert _replies_cache is not None

        scoped_chat_id = _reply_key(
            msg.platform,
            msg.chat.id,
            coordination_scope,
            thread_id=msg.chat.thread_id,
        )
        candidate_keys = (scoped_chat_id,)
        if not coordination_scope:
            candidate_keys += (str(msg.chat.id),)

        for key in candidate_keys:
            if key in _replies_cache and str(msg.reply_to_message_id) in _replies_cache[key]:
                return True
        if coordination_scope:
            try:
                marker = await (store or get_coordination_store()).get(
                    _shared_state_key(
                        "message",
                        coordination_scope,
                        msg.chat.id,
                        msg.reply_to_message_id,
                        thread_id=msg.chat.thread_id,
                    )
                )
                return marker is not None
            except Exception:
                logger.exception("Shared bot-reply marker lookup failed")
    return False


async def fetch_reply_chain(
    msg: UnifiedMessage, platform: PlatformAdapter | None = None
) -> tuple[list[tuple[str, str, str]], int]:
    """Resolve up to ten ancestors, with at most four lookups outside the local buffer."""
    parent_id = reply_parent_id(msg)
    if parent_id is None:
        return [], 0

    buffered = {
        str(entry["msg_id"]): entry
        for entry in buffered_chat_messages(
            msg.platform,
            msg.chat.id,
            coordination_scope=platform.coordination_scope if platform else None,
            thread_id=msg.chat.thread_id,
        )
    }
    visited = {str(msg.id)}
    chat_id = normalize_chat_id(msg.platform, msg.chat.id)
    thread_id = normalize_thread_id(msg.chat.thread_id)
    parent = msg.reply_to_message
    remote_lookups = 0
    resolved: list[tuple[str, str, str]] = []

    for _depth in range(10):
        if parent_id is None or str(parent_id) in visited:
            break
        parent_key = str(parent_id)
        visited.add(parent_key)
        entry = buffered.get(parent_key)
        if entry is not None:
            name = "you" if entry.get("is_bot") else entry["user_name"]
            speaker_id = f" [u:{compact_user_id(entry['user_id'])}]"
            content = entry["text"]
            if media := entry["media_types"]:
                content = f"[{', '.join(media)}] {content}".rstrip()
            parent_id = entry["reply_to_id"]
            parent = None
        else:
            if parent is None and platform and remote_lookups < 4:
                remote_lookups += 1
                timeout = get_settings().runtime.context_lookup_timeout_seconds
                try:
                    async with asyncio.timeout(timeout):
                        parent = await platform.get_message(msg.chat.id, parent_id)
                except TimeoutError:
                    logger.warning(
                        "Timed out fetching parent message %s for reply chain after %.1fs",
                        parent_id,
                        timeout,
                        extra={
                            "event_name": "reply_chain.timeout",
                            "event_fields": {"remote_lookups": remote_lookups, "timeout_seconds": timeout},
                        },
                    )
                    break
                except Exception as error:
                    logger.warning("Failed to fetch parent message %s for reply chain: %s", parent_id, error)
                    break
            if (
                parent is None
                or str(parent.id) != parent_key
                or parent.platform != msg.platform
                or normalize_chat_id(msg.platform, parent.chat.id) != chat_id
                or normalize_thread_id(parent.chat.thread_id) != thread_id
            ):
                break
            sender = parent.from_user
            name = (
                ("you" if sender.is_self else (sender.full_name or sender.first_name))
                if sender
                else "Unknown"
            )
            speaker_id = f" [u:{compact_user_id(sender.id)}]" if sender else ""
            content = extract_prompt(parent).strip()
            parent_id = reply_parent_id(parent)
            parent = parent.reply_to_message

        name = " ".join(name.split())[:80]
        header = f"(id:{parent_key}) {name}{speaker_id}: "
        resolved.append((parent_key, header, content or "[Media]"))

    return resolved, remote_lookups


def format_reply_chain(
    resolved: list[tuple[str, str, str]], *, included_ids: set[str], remote_lookups: int = 0
) -> list[str]:
    """Format the direct parent quote plus any older ancestors absent from <chat_history>."""
    chain = [
        (header, content)
        for depth, (parent_key, header, content) in enumerate(resolved)
        if depth == 0 or parent_key not in included_ids
    ]
    if not chain:
        return []

    # Keep the direct parent and oldest available ancestor richer than the links between them.
    remaining = 5_000 - sum(len(header) + 3 for header, _ in chain)
    first_size = min(len(chain[0][1]), 1_600, remaining // 2)
    last_size = min(len(chain[-1][1]), 800, remaining - first_size) if len(chain) > 1 else 0
    middle_size = min(230, (remaining - first_size - last_size) // max(1, len(chain) - 2))
    limits = [middle_size] * len(chain)
    limits[0] = first_size
    if len(chain) > 1:
        limits[-1] = last_size
    rendered = [
        header + text_excerpt(content, limit) for (header, content), limit in zip(chain, limits, strict=True)
    ]
    total_chars = sum(len(line) for line in rendered)
    logger.debug(
        "Reply chain built — ancestors=%d remote_lookups=%d chars=%d",
        len(rendered),
        remote_lookups,
        total_chars,
        extra={
            "event_name": "reply_chain.built",
            "event_fields": {
                "ancestors": len(rendered),
                "remote_lookups": remote_lookups,
                "chars": total_chars,
            },
        },
    )
    return rendered


async def get_reply_chain(
    msg: UnifiedMessage, platform: PlatformAdapter | None = None, *, included_ids: set[str]
) -> list[str]:
    """Resolve and format up to ten ancestors, skipping older ones already in <chat_history>."""
    resolved, remote_lookups = await fetch_reply_chain(msg, platform)
    return format_reply_chain(resolved, included_ids=included_ids, remote_lookups=remote_lookups)
