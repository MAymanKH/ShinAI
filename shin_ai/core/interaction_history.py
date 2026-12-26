"""Per-interaction history acquisition, in-memory merge, refresh, and participant selection."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterable, Sequence
from typing import Any

from shin_ai.core.request_context import InteractionHistory
from shin_ai.core.transcript import (
    chronological_sort_key,
    compact_user_id,
    entry_timestamp,
    split_legacy_user_name,
)
from shin_ai.platforms.base import PlatformAdapter
from shin_ai.platforms.models import UnifiedMessage, UnifiedUser
from shin_ai.services.social import resolve_preferred_name
from shin_ai.settings import get_settings
from shin_ai.utils.chat_identity import normalize_chat_id, normalize_thread_id
from shin_ai.utils.context_manager import (
    build_message_entry,
    is_expired_relative,
    load_chat_history_async,
    mentioned_users,
    preserve_reply_hints,
    reconcile_and_load_history_async,
    reply_parent_id,
)
from shin_ai.utils.logger_config import logger


def same_message_scope(candidate: UnifiedMessage, target: UnifiedMessage) -> bool:
    return (
        candidate.platform == target.platform
        and candidate.chat is not None
        and normalize_chat_id(target.platform, candidate.chat.id)
        == normalize_chat_id(target.platform, target.chat.id)
        and normalize_thread_id(candidate.chat.thread_id) == normalize_thread_id(target.chat.thread_id)
    )


def merge_scoped_entries(
    local_entries: Iterable[dict[str, Any]],
    fresh_entries: Iterable[dict[str, Any]],
    *,
    deleted_ids: set[str] | frozenset[str] = frozenset(),
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Merge fresh entries over stale local entries, honoring confirmed deletions and bounds."""
    merged: dict[str, dict[str, Any]] = {}
    for entry in local_entries:
        mid = entry.get("msg_id")
        if mid is None:
            continue
        mid_str = str(mid)
        if mid_str in deleted_ids:
            continue
        merged[mid_str] = entry

    for raw in fresh_entries:
        mid = raw.get("msg_id")
        if mid is None:
            continue
        mid_str = str(mid)
        if mid_str in deleted_ids:
            continue
        fresh = dict(raw)
        preserve_reply_hints(fresh, merged.get(mid_str))
        merged[mid_str] = fresh

    ordered = sorted(merged.values(), key=chronological_sort_key)
    if limit is not None and limit > 0 and len(ordered) > limit:
        return ordered[-limit:]
    return ordered


def build_trigger_entry(
    msg: UnifiedMessage,
    *,
    live_override: UnifiedMessage | None = None,
    deleted_ids: set[str] | frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Build the trigger entry without silently truncating the user's original input text."""
    source = live_override if live_override is not None else msg
    entry = build_message_entry(source, max_text_chars=None, deleted_ids=deleted_ids)
    if entry is None:
        entry = {
            "platform": msg.platform,
            "msg_id": msg.id,
            "user_id": "",
            "user_name": "User",
            "text": source.text or source.caption or "",
            "media_types": (),
            "reply_to_id": reply_parent_id(source),
            "reply_to_user_id": None,
            "mentioned_users": [],
            "timestamp": source.date if source.date > 0 else time.time(),
        }
    elif entry["timestamp"] <= 0:
        entry["timestamp"] = time.time()
    return entry


def _seed_inline_messages(
    msg: UnifiedMessage,
    messages_by_id: dict[str, UnifiedMessage],
    *,
    deleted_ids: frozenset[str] = frozenset(),
) -> None:
    messages_by_id.setdefault(str(msg.id), msg)
    parent = msg.reply_to_message
    if parent is not None and same_message_scope(parent, msg) and str(parent.id) not in deleted_ids:
        messages_by_id.setdefault(str(parent.id), parent)


async def acquire_interaction_history(platform: PlatformAdapter, msg: UnifiedMessage) -> InteractionHistory:
    """Acquire one scoped snapshot for the active interaction (shared by prompt and tools)."""
    runtime = get_settings().runtime
    fetch_limit = runtime.context_messages_per_chat
    max_text_chars = runtime.context_message_chars
    retention_seconds = runtime.context_retention_seconds
    timeout = runtime.context_lookup_timeout_seconds
    scope = getattr(platform, "coordination_scope", platform.platform_name)
    persists = bool(getattr(platform, "persists_chat_history", True))
    norm_chat = normalize_chat_id(msg.platform, msg.chat.id)
    norm_thread = normalize_thread_id(msg.chat.thread_id)
    ref_ts = msg.date if msg.date > 0 else None

    fetcher = getattr(platform, "fetch_interaction_history", None)
    fetched_result = None
    fetch_failed = False

    if callable(fetcher):
        try:
            async with asyncio.timeout(timeout):
                fetched_result = await fetcher(msg, limit=fetch_limit)
        except TimeoutError:
            fetch_failed = True
            logger.warning(
                "History fetch timed out after %.1fs; using fallback",
                timeout,
                extra={
                    "event_name": "context.history_fetch_timeout",
                    "event_fields": {"timeout_seconds": timeout},
                },
            )
        except Exception as error:
            fetch_failed = True
            logger.warning(
                "History fetch failed (%s); using fallback",
                type(error).__name__,
                extra={
                    "event_name": "context.history_fetch_failed",
                    "event_fields": {"error_type": type(error).__name__},
                },
            )

    deleted_ids = (
        frozenset(
            str(mid) for mid in fetched_result.deleted_ids if mid is not None and not isinstance(mid, bool)
        )
        if fetched_result is not None
        else frozenset()
    )
    messages_by_id: dict[str, UnifiedMessage] = {}
    extra_entries_by_id: dict[str, dict[str, Any]] = {}

    if not persists:
        # Live-only platform (Discord): no SQLite recording or reads; enforce fetch_limit strictly.
        entries: list[dict[str, Any]] = []
        if fetched_result is not None:
            for item in fetched_result.messages:
                if not same_message_scope(item, msg) or str(item.id) in deleted_ids:
                    continue
                messages_by_id[str(item.id)] = item
                entry = build_message_entry(item, max_text_chars=max_text_chars, deleted_ids=deleted_ids)
                if entry is not None:
                    entries.append(entry)
            _seed_inline_messages(msg, messages_by_id, deleted_ids=deleted_ids)
            trig_entry = build_message_entry(msg, max_text_chars=max_text_chars, deleted_ids=deleted_ids)
            if trig_entry is not None and not any(str(e["msg_id"]) == str(msg.id) for e in entries):
                entries.append(trig_entry)
            entries = merge_scoped_entries(entries, (), deleted_ids=deleted_ids, limit=fetch_limit)
            if trig_entry is not None and not any(str(e["msg_id"]) == str(msg.id) for e in entries):
                extra_entries_by_id[str(msg.id)] = trig_entry
            source = "live"
        else:
            _seed_inline_messages(msg, messages_by_id, deleted_ids=deleted_ids)
            trig_entry = build_message_entry(msg, max_text_chars=max_text_chars, deleted_ids=deleted_ids)
            if trig_entry is not None:
                entries.append(trig_entry)
            source = "live_fallback"
        return InteractionHistory(
            platform=msg.platform,
            chat_id=norm_chat,
            coordination_scope=scope,
            thread_id=norm_thread,
            entries=entries,
            messages_by_id=messages_by_id,
            deleted_ids=deleted_ids,
            extra_entries_by_id=extra_entries_by_id,
            source=source,
        )

    # Persisted platforms (Telegram on-demand + SQLite reconcile/fallback; WhatsApp SQLite + HistorySync).
    fresh_overrides: dict[str, dict[str, Any]] = {}
    if fetched_result is not None:
        fresh_entries: list[dict[str, Any]] = []
        for item in fetched_result.messages:
            if not same_message_scope(item, msg) or str(item.id) in deleted_ids:
                continue
            messages_by_id[str(item.id)] = item
            entry = build_message_entry(item, max_text_chars=max_text_chars, deleted_ids=deleted_ids)
            if entry is not None:
                if entry["timestamp"] <= 0:
                    entry["timestamp"] = time.time()
                fresh_entries.append(entry)

        _seed_inline_messages(msg, messages_by_id, deleted_ids=deleted_ids)
        entries, persisted = await reconcile_and_load_history_async(
            msg.platform,
            msg.chat.id,
            fetched_result.messages,
            coordination_scope=scope,
            thread_id=msg.chat.thread_id,
            delete_ids=fetched_result.deleted_ids,
            limit=fetch_limit,
            reference_timestamp=ref_ts,
        )
        if not persisted:
            # SQLite write failed: merge non-expired fresh results over stale local rows in memory.
            retainable_fresh = [
                entry
                for entry in fresh_entries
                if not is_expired_relative(entry_timestamp(entry), ref_ts, retention_seconds)
            ]
            fresh_overrides = {str(entry["msg_id"]): entry for entry in retainable_fresh}
            entries = merge_scoped_entries(
                entries,
                retainable_fresh,
                deleted_ids=deleted_ids,
                limit=fetch_limit,
            )
        source = "live_merged"
    else:
        _seed_inline_messages(msg, messages_by_id, deleted_ids=deleted_ids)
        entries = await load_chat_history_async(
            msg.platform,
            msg.chat.id,
            coordination_scope=scope,
            thread_id=msg.chat.thread_id,
            limit=fetch_limit,
        )
        source = "sqlite_fallback" if fetch_failed else "sqlite"

    return InteractionHistory(
        platform=msg.platform,
        chat_id=norm_chat,
        coordination_scope=scope,
        thread_id=norm_thread,
        entries=entries,
        messages_by_id=messages_by_id,
        deleted_ids=deleted_ids,
        extra_entries_by_id=extra_entries_by_id,
        fresh_overrides=fresh_overrides,
        source=source,
    )


async def refresh_persisted_history(
    platform: PlatformAdapter, msg: UnifiedMessage, history: InteractionHistory
) -> None:
    """Reload SQLite snapshot after intervening async work while preserving fresh overrides & deletions."""
    if not getattr(platform, "persists_chat_history", True):
        return
    fetch_limit = get_settings().runtime.context_messages_per_chat
    refreshed = await load_chat_history_async(
        msg.platform,
        msg.chat.id,
        coordination_scope=history.coordination_scope,
        thread_id=msg.chat.thread_id,
        limit=fetch_limit,
    )
    if history.fresh_overrides or history.deleted_ids:
        base = refreshed if refreshed else history.entries
        history.entries = merge_scoped_entries(
            base,
            history.fresh_overrides.values(),
            deleted_ids=history.deleted_ids,
            limit=fetch_limit,
        )
    elif refreshed:
        history.entries = refreshed


def collect_context_participants(
    msg: UnifiedMessage,
    *,
    ancestors: Sequence[dict[str, Any]] = (),
    rendered_entries: Sequence[dict[str, Any]] = (),
    deleted_ids: set[str] | frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    """Select only relevant <context> participants: trigger, reply target, mentioned, and known members."""
    people: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _add_record(
        raw_uid: Any,
        *,
        display_name: str,
        username: str,
        is_bot: bool,
        require_known: bool,
    ) -> None:
        if is_bot or raw_uid in (None, ""):
            return
        uid = compact_user_id(raw_uid)
        if not uid or uid in seen:
            return
        clean_name, parsed_username = split_legacy_user_name(display_name, username)
        clean_username = "" if parsed_username == uid else parsed_username
        first_name = clean_name.split()[0] if clean_name else None
        preferred = resolve_preferred_name(
            username=clean_username or None,
            first_name=first_name,
            platform=msg.platform,
        )
        if require_known and not preferred:
            return
        seen.add(uid)
        people.append(
            {
                "user_id": uid,
                "user_name": clean_name,
                "username": clean_username,
                "preferred_name": preferred or "",
            }
        )

    def _add_user(user: UnifiedUser | None, *, require_known: bool = False) -> None:
        if user is None:
            return
        _add_record(
            user.id,
            display_name=(user.full_name or user.first_name or "").strip(),
            username=(user.username or "").strip(),
            is_bot=bool(user.is_self),
            require_known=require_known,
        )

    # 1. Trigger sender.
    _add_user(msg.from_user)

    # 2. Direct reply target (unless confirmed deleted).
    direct_parent_id = reply_parent_id(msg)
    parent_deleted = direct_parent_id is not None and str(direct_parent_id) in deleted_ids
    if not parent_deleted:
        if ancestors:
            direct = ancestors[0]
            _add_record(
                direct.get("user_id"),
                display_name=str(direct.get("user_name") or ""),
                username=str(direct.get("username") or ""),
                is_bot=bool(direct.get("is_bot")),
                require_known=False,
            )
        elif msg.reply_to_message is not None:
            _add_user(msg.reply_to_message.from_user)

    # 3. Users directly mentioned in the triggering message.
    for ent in msg.entities + msg.caption_entities:
        if ent.type in {"MENTION", "TEXT_MENTION"} and ent.user is not None:
            _add_user(ent.user)
    mentioned_handles = {
        token.lstrip("@").casefold() for token in mentioned_users(msg) if token.startswith("@")
    }

    # 4. Handle-mentioned speakers or known core-relationship members in ancestors / transcript.
    for entry in (*ancestors[1:], *rendered_entries):
        _, entry_uname = split_legacy_user_name(
            str(entry.get("user_name") or ""),
            str(entry.get("username") or ""),
        )
        is_mentioned_handle = bool(entry_uname and entry_uname.casefold() in mentioned_handles)
        _add_record(
            entry.get("user_id"),
            display_name=str(entry.get("user_name") or ""),
            username=entry_uname,
            is_bot=bool(entry.get("is_bot")),
            require_known=not is_mentioned_handle,
        )

    return people
