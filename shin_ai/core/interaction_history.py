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
    people: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _add_record(
        raw_uid: Any,
        *,
        username: str,
        display_name: str,
        is_bot: bool,
        require_known: bool,
    ) -> None:
        if is_bot or raw_uid in (None, ""):
            return
        uid = compact_user_id(raw_uid)
        if not uid or uid in seen:
            return
        uid_local = user_id_local_part(raw_uid)
        raw_username = (username or "").strip().lstrip("@")
        lookup_username = participant_handle(raw_username, raw_uid)
        clean_username = "" if raw_username in {uid, uid_local} else raw_username
        member = resolve_member(username=lookup_username or None, platform=msg.platform) or {}
        preferred = member.get("preferred_name") or ""
        respect_override = member.get("respect_override") is True
        role = member.get("role") or ""
        if require_known and not (preferred or role or respect_override):
            return
        seen.add(uid)
        person: dict[str, Any] = {
            "user_id": uid,
            "username": clean_username,
            "preferred_name": preferred,
        }
        if member and display_name and display_name not in {preferred, uid, uid_local}:
            person["display_name"] = display_name
        if role:
            person["role"] = role
        if respect_override:
            person["respect_override"] = True
        people.append(person)

    def _add_user(user: UnifiedUser | None, *, require_known: bool = False) -> None:
        if user is None:
            return
        _add_record(
            user.id,
            username=(user.username or "").strip(),
            display_name=user.full_name,
            is_bot=bool(user.is_self),
            require_known=require_known,
        )

    # 1. Trigger sender.
    _add_user(msg.from_user)

    rendered_ids = {str(entry["msg_id"]) for entry in rendered_entries if entry.get("msg_id") is not None}
    visible_ancestors = (
        [anc for anc in ancestors if anc.get("msg_id") is not None and str(anc["msg_id"]) in rendered_ids]
        if rendered_ids
        else list(ancestors)
    )

    # 2. Direct reply target (unless confirmed deleted, unavailable, or dropped from transcript).
    excluded_ids = frozenset(deleted_ids) | frozenset(unavailable_ids)
    direct_parent_id = reply_parent_id(msg)
    direct_parent_key = str(direct_parent_id) if direct_parent_id is not None else None
    parent_excluded = direct_parent_key is not None and direct_parent_key in excluded_ids
    parent_visible = not rendered_ids or (direct_parent_key is not None and direct_parent_key in rendered_ids)
    if not parent_excluded and parent_visible:
        if visible_ancestors and (
            direct_parent_key is None or str(visible_ancestors[0].get("msg_id")) == direct_parent_key
        ):
            direct = visible_ancestors[0]
            _add_record(
                direct.get("user_id"),
                username=str(direct.get("username") or ""),
                display_name=str(direct.get("user_name") or ""),
                is_bot=bool(direct.get("is_bot")),
                require_known=False,
            )
        else:
            inline_parent = valid_reply_parent(msg, deleted_ids=excluded_ids)
            if inline_parent is not None:
                _add_user(inline_parent.from_user)

    # 3. Users directly mentioned in the triggering message.
    for ent in msg.entities + msg.caption_entities:
        if ent.type in {"MENTION", "TEXT_MENTION"} and ent.user is not None:
            _add_user(ent.user)
    mentioned_handles = {
        token.lstrip("@").casefold() for token in mentioned_users(msg) if token.startswith("@")
    }

    # 4. Handle-mentioned speakers or known core-relationship members in visible ancestors / transcript.
    for entry in (*visible_ancestors, *rendered_entries):
        entry_uname = str(entry.get("username") or "").strip().lstrip("@")
        entry_lookup = participant_handle(entry_uname, entry.get("user_id") or "")
        is_mentioned_handle = bool(entry_lookup and entry_lookup.casefold() in mentioned_handles)
        _add_record(
            entry.get("user_id"),
            username=entry_uname,
            display_name=str(entry.get("user_name") or ""),
            is_bot=bool(entry.get("is_bot")),
            require_known=not is_mentioned_handle,
        )

    return people
