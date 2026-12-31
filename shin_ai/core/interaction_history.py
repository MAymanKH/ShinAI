"""Per-interaction history acquisition, in-memory merge, refresh, and participant selection."""

from __future__ import annotations

import asyncio
import dataclasses
import time
from collections.abc import Iterable, Sequence
from typing import Any

from shin_ai.core.request_context import InteractionHistory
from shin_ai.core.transcript import chronological_sort_key, entry_timestamp
from shin_ai.platforms.base import PlatformAdapter
from shin_ai.platforms.models import UnifiedMessage, UnifiedUser
from shin_ai.services.social import resolve_member
from shin_ai.settings import get_settings
from shin_ai.utils.chat_identity import (
    compact_user_id,
    normalize_chat_id,
    normalize_thread_id,
    participant_handle,
    user_id_local_part,
)
from shin_ai.utils.context_manager import (
    build_message_entry,
    is_expired_relative,
    load_chat_history_async,
    mentioned_users,
    preserve_reply_hints,
    reconcile_and_load_history_async,
    reply_parent_id,
    same_message_scope,
    valid_reply_parent,
)
from shin_ai.utils.logger_config import logger


def merge_scoped_entries(
    local_entries: Iterable[dict[str, Any]],
    fresh_entries: Iterable[dict[str, Any]],
    *,
    deleted_ids: set[str] | frozenset[str] = frozenset(),
    limit: int | None = None,
    uses_integer_message_ids: bool = True,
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
        preserve_reply_hints(fresh, merged.get(mid_str), deleted_ids=deleted_ids)
        merged[mid_str] = fresh

    ordered = sorted(
        merged.values(),
        key=lambda item: chronological_sort_key(item, uses_integer_message_ids=uses_integer_message_ids),
    )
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
    parent = valid_reply_parent(msg, deleted_ids=deleted_ids)
    if parent is not None:
        messages_by_id.setdefault(str(parent.id), parent)


async def acquire_interaction_history(platform: PlatformAdapter, msg: UnifiedMessage) -> InteractionHistory:
    """Acquire one scoped snapshot for the active interaction (shared by prompt and tools)."""
    runtime = get_settings().runtime
    fetch_limit = runtime.context_messages_per_chat
    max_text_chars = runtime.context_message_chars
    retention_seconds = runtime.context_retention_seconds
    timeout = runtime.context_lookup_timeout_seconds
    scope = platform.coordination_scope
    persists = platform.persists_chat_history
    uses_int_ids = platform.uses_integer_message_ids
    norm_chat = normalize_chat_id(msg.platform, msg.chat.id)
    norm_thread = normalize_thread_id(msg.chat.thread_id)
    ref_ts = msg.date if msg.date > 0 else None

    fetched_result = None
    fetch_failed = False

    try:
        async with asyncio.timeout(timeout):
            fetched_result = await platform.fetch_interaction_history(msg, limit=fetch_limit)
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
        live_trigger: UnifiedMessage | None = None
        if fetched_result is not None:
            for item in fetched_result.messages:
                if not same_message_scope(item, msg) or str(item.id) in deleted_ids:
                    continue
                messages_by_id[str(item.id)] = item
                entry = build_message_entry(item, max_text_chars=max_text_chars, deleted_ids=deleted_ids)
                if entry is not None:
                    entries.append(entry)
            live_trigger = messages_by_id.get(str(msg.id))
            if live_trigger is None:
                # The trigger may have fallen outside the window. Retain its reply ID
                # for scoped lookup, but never trust the queued quote or mention.
                live_trigger = dataclasses.replace(
                    msg,
                    reply_to_message_id=reply_parent_id(msg),
                    reply_to_message=None,
                    mentioned=False,
                    replies_to_bot=False,
                )
            else:
                parent_id = reply_parent_id(live_trigger)
                same_parent = parent_id is not None and parent_id == reply_parent_id(msg)
                live_trigger = dataclasses.replace(
                    live_trigger,
                    is_speculative_reply=msg.is_speculative_reply,
                    replies_to_bot=live_trigger.replies_to_bot or (same_parent and msg.replies_to_bot),
                )
            messages_by_id[str(msg.id)] = live_trigger
            _seed_inline_messages(live_trigger, messages_by_id, deleted_ids=deleted_ids)
            trig_entry = build_message_entry(
                live_trigger, max_text_chars=max_text_chars, deleted_ids=deleted_ids
            )
            if trig_entry is not None and not any(str(e["msg_id"]) == str(msg.id) for e in entries):
                entries.append(trig_entry)
            entries = merge_scoped_entries(
                entries,
                (),
                deleted_ids=deleted_ids,
                limit=fetch_limit,
                uses_integer_message_ids=uses_int_ids,
            )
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
            live_trigger=live_trigger,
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
            uses_integer_message_ids=uses_int_ids,
        )
        if not persisted:
            # SQLite write failed: merge all fresh results over stale local rows in memory.
            fresh_overrides = {str(entry["msg_id"]): entry for entry in fresh_entries}
            entries = merge_scoped_entries(
                entries,
                fresh_entries,
                deleted_ids=deleted_ids,
                limit=fetch_limit,
                uses_integer_message_ids=uses_int_ids,
            )
        else:
            # Keep freshly fetched >retention messages visible in-memory while SQLite stays bounded.
            loaded_ids = {str(entry["msg_id"]) for entry in entries if entry.get("msg_id") is not None}
            ephemeral_fresh = [
                entry
                for entry in fresh_entries
                if str(entry["msg_id"]) not in loaded_ids
                and is_expired_relative(entry_timestamp(entry), ref_ts, retention_seconds)
            ]
            if ephemeral_fresh:
                fresh_overrides = {str(entry["msg_id"]): entry for entry in ephemeral_fresh}
                entries = merge_scoped_entries(
                    entries,
                    ephemeral_fresh,
                    deleted_ids=deleted_ids,
                    limit=fetch_limit,
                    uses_integer_message_ids=uses_int_ids,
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
    if not platform.persists_chat_history:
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
            uses_integer_message_ids=platform.uses_integer_message_ids,
        )
    elif refreshed:
        history.entries = refreshed


def collect_context_participants(
    msg: UnifiedMessage,
    *,
    ancestors: Sequence[dict[str, Any]] = (),
    rendered_entries: Sequence[dict[str, Any]] = (),
    deleted_ids: set[str] | frozenset[str] = frozenset(),
    unavailable_ids: set[str] | frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    """Select only relevant <context> participants: trigger, reply target, mentioned, and known members."""
    # Resolve the latest identity before choosing whose row gets priority. An old
    # reply target can still be relevant after its author changes or drops a handle.
    speakers: dict[str, UnifiedUser] = {}
    owners: dict[str, str] = {}

    def handle(user: UnifiedUser) -> str:
        username = (user.username or "").strip().lstrip("@")
        return participant_handle(username, user.id).casefold()

    def observe(user: UnifiedUser) -> str:
        uid = compact_user_id(user.id)
        previous = speakers.get(uid)
        if previous and owners.get(old := handle(previous)) == uid:
            del owners[old]
        speakers[uid] = user
        if current := handle(user):
            owners[current] = uid
        return uid

    excluded = frozenset(deleted_ids) | frozenset(unavailable_ids)
    parent_id = reply_parent_id(msg)
    parent_key = str(parent_id) if parent_id is not None else None
    parent_uid = None
    if not rendered_entries:
        inline = valid_reply_parent(msg, deleted_ids=excluded)
        if inline and inline.from_user:
            parent_uid = observe(inline.from_user)

    mentioned = [
        entity.user
        for entity in (*msg.entities, *msg.caption_entities)
        if entity.type in {"MENTION", "TEXT_MENTION"} and entity.user is not None
    ]
    live = [*mentioned, msg.from_user] if msg.from_user else mentioned.copy()
    # Rendered entries are chronological and can extend past the trigger.
    # With only a reply chain, the nearest ancestor is first.
    for entry in rendered_entries or reversed(ancestors):
        mid = str(entry.get("msg_id"))
        if mid == str(msg.id):
            for user in live:
                observe(user)
            live.clear()
            continue
        raw_uid = entry.get("user_id")
        if mid in excluded or raw_uid in (None, ""):
            continue
        uid = observe(
            UnifiedUser(
                id=raw_uid,
                username=entry.get("username"),
                first_name=str(entry.get("user_name") or ""),
                is_self=bool(entry.get("is_bot")),
            )
        )
        if mid == parent_key:
            parent_uid = uid

    for user in live:
        observe(user)

    sender_uid = compact_user_id(msg.from_user.id) if msg.from_user else None
    mention_ids = [compact_user_id(user.id) for user in mentioned]
    for token in mentioned_users(msg):
        if token.startswith("@") and (owner := owners.get(token[1:].casefold())):
            mention_ids.append(owner)

    priority = dict.fromkeys(uid for uid in (sender_uid, parent_uid, *mention_ids) if uid)
    people: list[dict[str, Any]] = []
    for uid in dict.fromkeys((*priority, *speakers)):
        user = speakers[uid]
        if user.is_self:
            continue
        lookup = handle(user)
        owns_handle = bool(lookup and owners.get(lookup) == uid)
        member = resolve_member(username=lookup if owns_handle else None, platform=msg.platform) or {}
        preferred = member.get("preferred_name") or ""
        respect_override = member.get("respect_override") is True
        role = member.get("role") or ""
        if uid not in priority and not (preferred or role or respect_override):
            continue

        uid_local = user_id_local_part(user.id)
        username = (user.username or "").strip().lstrip("@")
        person: dict[str, Any] = {
            "user_id": uid,
            "username": username if owns_handle and username not in {uid, uid_local} else "",
            "preferred_name": preferred,
        }
        display_name = user.full_name
        if member and display_name and display_name not in {preferred, uid, uid_local}:
            person["display_name"] = display_name
        if role:
            person["role"] = role
        if respect_override:
            person["respect_override"] = True
        people.append(person)
    return people
