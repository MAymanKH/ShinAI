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
from collections import OrderedDict, deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from shin_ai.coordination.runtime import get_coordination_store
from shin_ai.core.request_context import get_matching_interaction_history
from shin_ai.core.transcript import sanitize_display_name, sanitize_single_line, text_excerpt
from shin_ai.paths import DATA_DIR
from shin_ai.platforms.base import PlatformAdapter
from shin_ai.platforms.models import UnifiedMessage
from shin_ai.settings import get_settings
from shin_ai.utils.chat_identity import chat_scope_key, normalize_thread_id
from shin_ai.utils.context_manager import (
    build_message_entry,
    reply_parent_id,
    same_message_scope,
    scoped_chat_messages,
    valid_reply_parent,
)
from shin_ai.utils.logger_config import logger

if TYPE_CHECKING:
    from shin_ai.coordination.store import CoordinationStore

REPLIES_FILE = DATA_DIR / "bot_replies.json"
_next_message_watch: OrderedDict[str, bool] = OrderedDict()
_chat_activity_seq: OrderedDict[str, int] = OrderedDict()
_outgoing_reply_seq: OrderedDict[str, int] = OrderedDict()
_replied_targets: OrderedDict[str, deque[tuple[int, str]]] = OrderedDict()

# In-memory cache of the replies file. Loaded lazily on first access.
_replies_cache: dict[str, list[str]] | None = None
_replies_dirty: bool = False
_replies_revision: int = 0

_FLUSH_INTERVAL_SECONDS = 30.0
_flush_task: asyncio.Task | None = None
_flush_file_lock = threading.Lock()


def record_incoming_chat_activity(
    platform: str,
    chat_id: int | str,
    *,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
) -> int:
    """Advance the per-chat incoming activity counter used to detect interleaved replies."""
    key = _reply_key(platform, chat_id, coordination_scope, thread_id=thread_id)
    if key not in _chat_activity_seq:
        while len(_chat_activity_seq) >= get_settings().runtime.context_max_chats:
            _chat_activity_seq.popitem(last=False)
    next_seq = _chat_activity_seq.get(key, 0) + 1
    _chat_activity_seq[key] = next_seq
    _chat_activity_seq.move_to_end(key)
    return next_seq


def get_incoming_chat_activity(
    platform: str,
    chat_id: int | str,
    *,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
) -> int:
    """Return the latest incoming activity sequence number for one scoped chat/thread."""
    key = _reply_key(platform, chat_id, coordination_scope, thread_id=thread_id)
    return _chat_activity_seq.get(key, 0)


def get_outgoing_bot_reply_seq(
    platform: str,
    chat_id: int | str,
    *,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
) -> int:
    """Return the monotonic count of delivered bot replies for one scoped chat/thread."""
    key = _reply_key(platform, chat_id, coordination_scope, thread_id=thread_id)
    return _outgoing_reply_seq.get(key, 0)


def get_recent_replied_targets(
    platform: str,
    chat_id: int | str,
    *,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
    after_seq: int | None = None,
) -> frozenset[str]:
    """Return message IDs recently replied to by the bot in one scoped chat/thread.

    When ``after_seq`` is given, return only targets replied to strictly after that
    outgoing-reply sequence number.
    """
    key = _reply_key(platform, chat_id, coordination_scope, thread_id=thread_id)
    targets = _replied_targets.get(key)
    if not targets:
        return frozenset()
    if after_seq is None:
        return frozenset(target_id for _, target_id in targets)
    return frozenset(target_id for seq, target_id in targets if seq > after_seq)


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
    reply_to_id: int | str | None = None,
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
        max_chats = get_settings().runtime.context_max_chats
        if scoped_chat_id not in _outgoing_reply_seq:
            while len(_outgoing_reply_seq) >= max_chats:
                _outgoing_reply_seq.popitem(last=False)
        next_seq = _outgoing_reply_seq.get(scoped_chat_id, 0) + 1
        _outgoing_reply_seq[scoped_chat_id] = next_seq
        _outgoing_reply_seq.move_to_end(scoped_chat_id)
        if reply_to_id is not None:
            target_str = str(reply_to_id)
            if scoped_chat_id not in _replied_targets:
                while len(_replied_targets) >= max_chats:
                    _replied_targets.popitem(last=False)
                _replied_targets[scoped_chat_id] = deque(maxlen=100)
            _replied_targets[scoped_chat_id].append((next_seq, target_str))
            _replied_targets.move_to_end(scoped_chat_id)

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
        _chat_activity_seq.clear()
        _outgoing_reply_seq.clear()
        _replied_targets.clear()


async def check_reply_chain(
    msg: UnifiedMessage,
    *,
    coordination_scope: str | None = None,
    store: "CoordinationStore | None" = None,
) -> bool:
    inline_parent = valid_reply_parent(msg)
    if inline_parent and inline_parent.from_user and inline_parent.from_user.is_self:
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


@dataclass(frozen=True, slots=True)
class ReplyChainResult:
    """Resolved reply ancestors (closest-first) plus IDs that could not be loaded."""

    ancestors: list[dict[str, Any]]
    unavailable_ids: set[str]
    remote_lookups: int = 0


def _entry_from_unified_parent(
    parent: UnifiedMessage,
    *,
    deleted_ids: set[str] | frozenset[str] = frozenset(),
) -> dict[str, Any]:
    max_chars = get_settings().runtime.context_message_chars
    entry = build_message_entry(parent, max_text_chars=max_chars, deleted_ids=deleted_ids)
    if entry is not None:
        return entry
    return {
        "platform": parent.platform,
        "msg_id": parent.id,
        "user_id": "",
        "user_name": "Unknown",
        "text": (parent.text or parent.caption or "")[:max_chars],
        "media_types": (),
        "reply_to_id": reply_parent_id(parent),
        "reply_to_user_id": None,
        "mentioned_users": [],
        "timestamp": parent.date if parent.date > 0 else 0.0,
    }


async def resolve_reply_chain(
    msg: UnifiedMessage,
    platform: PlatformAdapter | None = None,
    *,
    scoped_entries: Sequence[dict[str, Any]] | None = None,
    messages_by_id: dict[str, UnifiedMessage] | None = None,
    deleted_ids: set[str] | frozenset[str] | None = None,
) -> ReplyChainResult:
    """Resolve up to 10 ancestors using scoped history first, then at most 4 remote lookups."""
    parent_id = reply_parent_id(msg)
    if parent_id is None:
        return ReplyChainResult([], set(), 0)

    scope = platform.coordination_scope if platform else None
    active_history = get_matching_interaction_history(
        platform=msg.platform,
        chat_id=msg.chat.id,
        coordination_scope=scope,
        thread_id=msg.chat.thread_id,
    )

    if scoped_entries is None:
        scoped_entries = await scoped_chat_messages(msg, coordination_scope=scope)

    if messages_by_id is None:
        messages_by_id = active_history.messages_by_id if active_history is not None else {}

    confirmed_deleted = (
        frozenset(str(mid) for mid in deleted_ids)
        if deleted_ids is not None
        else (active_history.deleted_ids if active_history is not None else frozenset())
    )

    known_entries = {
        str(entry["msg_id"]): entry
        for entry in scoped_entries
        if entry.get("msg_id") is not None and str(entry["msg_id"]) not in confirmed_deleted
    }
    visited = {str(msg.id)}
    inline_parent = valid_reply_parent(msg, deleted_ids=confirmed_deleted)
    remote_lookups = 0
    ancestors: list[dict[str, Any]] = []
    unavailable_ids: set[str] = set()

    for _depth in range(10):
        if parent_id is None:
            break
        parent_key = str(parent_id)
        if parent_key in visited:
            break
        visited.add(parent_key)

        if parent_key in confirmed_deleted:
            unavailable_ids.add(parent_key)
            break

        entry = known_entries.get(parent_key)
        if entry is not None:
            ancestors.append(entry)
            parent_id = entry.get("reply_to_id")
            inline_parent = None
            continue

        candidate = (
            inline_parent if inline_parent is not None and str(inline_parent.id) == parent_key else None
        )
        if candidate is None:
            cached = messages_by_id.get(parent_key)
            if cached is not None and str(cached.id) == parent_key and same_message_scope(cached, msg):
                candidate = cached

        if candidate is None and platform is not None and remote_lookups < 4:
            remote_lookups += 1
            timeout = get_settings().runtime.context_lookup_timeout_seconds
            try:
                async with asyncio.timeout(timeout):
                    candidate = await platform.get_message(msg.chat.id, parent_id)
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
                unavailable_ids.add(parent_key)
                break
            except Exception as error:
                logger.warning("Failed to fetch parent message %s for reply chain: %s", parent_id, error)
                unavailable_ids.add(parent_key)
                break

        if candidate is None or str(candidate.id) != parent_key or not same_message_scope(candidate, msg):
            unavailable_ids.add(parent_key)
            break

        resolved_entry = _entry_from_unified_parent(candidate, deleted_ids=confirmed_deleted)
        if active_history is not None:
            active_history.messages_by_id.setdefault(parent_key, candidate)
            active_history.extra_entries_by_id.setdefault(parent_key, resolved_entry)

        ancestors.append(resolved_entry)
        parent_id = resolved_entry.get("reply_to_id")
        inline_parent = valid_reply_parent(candidate, deleted_ids=confirmed_deleted)

    if parent_id is not None:
        tail_key = str(parent_id)
        if tail_key in confirmed_deleted or (tail_key not in visited and tail_key not in known_entries):
            unavailable_ids.add(tail_key)

    logger.debug(
        "Reply chain resolved — ancestors=%d unavailable=%d remote_lookups=%d",
        len(ancestors),
        len(unavailable_ids),
        remote_lookups,
        extra={
            "event_name": "reply_chain.built",
            "event_fields": {
                "ancestors": len(ancestors),
                "unavailable": len(unavailable_ids),
                "remote_lookups": remote_lookups,
            },
        },
    )
    return ReplyChainResult(
        ancestors=ancestors,
        unavailable_ids=unavailable_ids,
        remote_lookups=remote_lookups,
    )


def format_reply_summary(ancestors: Sequence[dict[str, Any]], *, max_chars: int = 400) -> str:
    """Build a concise one-line direct-parent summary for long-term memory records."""
    if not ancestors:
        return ""
    parent = ancestors[0]
    name = sanitize_display_name(str(parent.get("user_name") or ""), is_bot=bool(parent.get("is_bot")))
    media = parent.get("media_types") or ()
    body = sanitize_single_line(str(parent.get("text") or ""), max_chars=0)
    if media:
        media_prefix = f"[{', '.join(str(m) for m in media)}]"
        body = f"{media_prefix} {body}".strip() if body else media_prefix
    if not body:
        body = "[Media]"
    return f"Replying to #{parent['msg_id']} {name}: {text_excerpt(body, max_chars)}"
