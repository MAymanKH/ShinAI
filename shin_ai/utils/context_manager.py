"""Bounded, process-local short-term conversation context."""

from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime

from shin_ai.platforms.models import UnifiedMessage, UnifiedUser
from shin_ai.services.context_store import load_persisted_chat_entries, persist_chat_entries
from shin_ai.settings import get_settings
from shin_ai.utils.chat_identity import (
    chat_scope_key,
    normalize_chat_id,
    normalize_thread_id,
)

ORIGIN_SYNC = 1
ORIGIN_PERSISTED = 2
ORIGIN_LIVE = 3


@dataclass(slots=True)
class _ChatContext:
    messages: deque[tuple[int, dict]]
    last_access: float
    next_seq: int = 0
    render_anchor: int = 0
    hydrated: bool = False
    store_loaded: bool = False
    mutation_seq: int = 0
    # msg_id -> (origin_rank, mutated_seq)
    entry_meta: dict[str, tuple[int, int]] = field(default_factory=dict)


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


def _is_expired_relative(
    entry_timestamp: float,
    reference_timestamp: float | None,
    max_age_seconds: float | None,
) -> bool:
    if (
        reference_timestamp is None
        or reference_timestamp <= 0
        or max_age_seconds is None
        or max_age_seconds <= 0
        or entry_timestamp <= 0
    ):
        return False
    return (reference_timestamp - entry_timestamp) > max_age_seconds


class ContextBuffer:
    """Thread-safe LRU/TTL bounded message history keyed by platform, chat, and optional topic."""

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
        self._lock = threading.RLock()
        self._chats: OrderedDict[str, _ChatContext] = OrderedDict()

    def __len__(self) -> int:
        with self._lock:
            return len(self._chats)

    def _prune_locked(self, now: float) -> None:
        while self._chats:
            first_key = next(iter(self._chats))
            if now - self._chats[first_key].last_access <= self.ttl_seconds:
                break
            self._chats.popitem(last=False)
        while len(self._chats) > self.max_chats:
            self._chats.popitem(last=False)

    def _trim_entry_meta_locked(self, context: _ChatContext) -> None:
        active_ids = {
            str(entry["msg_id"]) for _, entry in context.messages if entry.get("msg_id") is not None
        }
        stale_keys = [mid for mid in context.entry_meta if mid not in active_ids]
        for mid in stale_keys:
            context.entry_meta.pop(mid, None)

    @staticmethod
    def _remap_render_anchor(
        existing_sequenced: list[tuple[int, dict]],
        old_anchor: int,
        combined: list[dict],
    ) -> int:
        if old_anchor <= 0 or not existing_sequenced or not combined:
            return 0
        for seq, anchor_entry in existing_sequenced:
            if seq < old_anchor:
                continue
            anchor_id = anchor_entry.get("msg_id")
            anchor_id_key = str(anchor_id) if anchor_id is not None else None
            for idx, entry in enumerate(combined):
                if entry is anchor_entry or (
                    anchor_id_key is not None
                    and entry.get("msg_id") is not None
                    and str(entry.get("msg_id")) == anchor_id_key
                ):
                    return idx
        return 0

    def _truncate_copy(self, entry: dict) -> dict:
        stored = dict(entry)
        text = stored.get("text")
        if isinstance(text, str) and len(text) > self.max_text_chars:
            stored["text"] = text[: self.max_text_chars]
        return stored

    def mutation_seq(self, chat_key: str) -> int:
        with self._lock:
            now = self._clock()
            self._prune_locked(now)
            context = self._chats.get(chat_key)
            if context is None:
                return 0
            return context.mutation_seq

    def append(self, chat_key: str, entry: dict, *, origin: int = ORIGIN_LIVE) -> None:
        with self._lock:
            now = self._clock()
            self._prune_locked(now)
            context = self._chats.get(chat_key)
            if context is None:
                context = _ChatContext(deque(maxlen=self.messages_per_chat), now)
                self._chats[chat_key] = context
            stored_entry = self._truncate_copy(entry)
            msg_id = stored_entry.get("msg_id")
            target_id = str(msg_id) if msg_id is not None else None

            if origin == ORIGIN_LIVE:
                context.mutation_seq += 1
            mseq = context.mutation_seq if origin == ORIGIN_LIVE else 0

            if target_id is not None:
                for idx, (existing_seq, existing_entry) in enumerate(context.messages):
                    existing_id = existing_entry.get("msg_id")
                    if existing_id is not None and str(existing_id) == target_id:
                        existing_rank, _ = context.entry_meta.get(target_id, (ORIGIN_LIVE, 0))
                        if origin < existing_rank:
                            context.last_access = now
                            self._chats.move_to_end(chat_key)
                            self._prune_locked(now)
                            return
                        context.messages[idx] = (existing_seq, stored_entry)
                        context.entry_meta[target_id] = (origin, mseq)
                        context.last_access = now
                        self._chats.move_to_end(chat_key)
                        self._prune_locked(now)
                        return

            seq = context.next_seq
            context.next_seq += 1
            context.messages.append((seq, stored_entry))
            if target_id is not None:
                context.entry_meta[target_id] = (origin, mseq)
                self._trim_entry_meta_locked(context)
            context.last_access = now
            self._chats.move_to_end(chat_key)
            self._prune_locked(now)

    def prune_older_than(
        self,
        chat_key: str,
        *,
        reference_timestamp: float,
        max_age_seconds: float,
    ) -> int:
        if reference_timestamp <= 0 or max_age_seconds <= 0:
            return 0
        with self._lock:
            now = self._clock()
            self._prune_locked(now)
            context = self._chats.get(chat_key)
            if context is None or not context.messages:
                return 0
            existing_sequenced = list(context.messages)
            kept = [
                entry
                for _, entry in existing_sequenced
                if not _is_expired_relative(_entry_timestamp(entry), reference_timestamp, max_age_seconds)
            ]
            removed = len(existing_sequenced) - len(kept)
            if removed:
                new_anchor = self._remap_render_anchor(existing_sequenced, context.render_anchor, kept)
                context.messages = deque(
                    ((idx, item) for idx, item in enumerate(kept)),
                    maxlen=self.messages_per_chat,
                )
                context.next_seq = len(kept)
                context.render_anchor = new_anchor
                self._trim_entry_meta_locked(context)
                context.last_access = now
                self._chats.move_to_end(chat_key)
                self._prune_locked(now)
            return removed

    def snapshot(self, chat_key: str) -> list[dict]:
        with self._lock:
            now = self._clock()
            self._prune_locked(now)
            context = self._chats.get(chat_key)
            if context is None:
                return []
            context.last_access = now
            self._chats.move_to_end(chat_key)
            return [entry for _, entry in context.messages]

    def snapshot_for_render(self, chat_key: str) -> tuple[list[tuple[int, dict]], int]:
        with self._lock:
            now = self._clock()
            self._prune_locked(now)
            context = self._chats.get(chat_key)
            if context is None:
                return [], 0
            context.last_access = now
            self._chats.move_to_end(chat_key)
            return list(context.messages), context.render_anchor

    def set_render_anchor(self, chat_key: str, anchor: int) -> None:
        with self._lock:
            context = self._chats.get(chat_key)
            if context is not None:
                context.render_anchor = anchor

    def is_hydrated(self, chat_key: str) -> bool:
        with self._lock:
            now = self._clock()
            self._prune_locked(now)
            context = self._chats.get(chat_key)
            return bool(context and context.hydrated)

    def mark_hydrated(self, chat_key: str) -> None:
        with self._lock:
            now = self._clock()
            self._prune_locked(now)
            context = self._chats.get(chat_key)
            if context is None:
                context = _ChatContext(deque(maxlen=self.messages_per_chat), now, hydrated=True)
                self._chats[chat_key] = context
            else:
                context.hydrated = True
                context.last_access = now
            self._chats.move_to_end(chat_key)
            self._prune_locked(now)

    def is_store_loaded(self, chat_key: str) -> bool:
        with self._lock:
            now = self._clock()
            self._prune_locked(now)
            context = self._chats.get(chat_key)
            return bool(context and context.store_loaded)

    def mark_store_loaded(self, chat_key: str) -> None:
        with self._lock:
            now = self._clock()
            self._prune_locked(now)
            context = self._chats.get(chat_key)
            if context is None:
                context = _ChatContext(deque(maxlen=self.messages_per_chat), now, store_loaded=True)
                self._chats[chat_key] = context
            else:
                context.store_loaded = True
                context.last_access = now
            self._chats.move_to_end(chat_key)
            self._prune_locked(now)

    @staticmethod
    def _sort_candidates(
        candidates: list[tuple[dict, bool, int, int, int, int]],
    ) -> list[tuple[dict, bool, int, int, int, int]]:
        numeric_ids = [_numeric_msg_id(item[0]) for item in candidates]
        if all(num is not None for num in numeric_ids):
            return [
                candidate
                for _, candidate in sorted(
                    zip(numeric_ids, candidates, strict=True),
                    key=lambda pair: (pair[0], pair[1][2], pair[1][3]),
                )
            ]
        return sorted(
            candidates,
            key=lambda item: (_entry_timestamp(item[0]), item[2], item[3]),
        )

    def merge_history_with_details(
        self,
        chat_key: str,
        entries: list[dict],
        *,
        origin: int = ORIGIN_SYNC,
        overwrite_persisted: bool = False,
        min_mutation_seq: int | None = None,
    ) -> tuple[int, list[dict]]:
        """Merge chronological entries respecting source priority and concurrent arrivals."""
        if not entries:
            return 0, []
        with self._lock:
            now = self._clock()
            self._prune_locked(now)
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
            replacements_by_id: dict[str, tuple[int, dict]] = {}
            accepted_entries: list[dict] = []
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
                        _, existing_entry = existing_by_id[id_key]
                        existing_rank, existing_mseq = context.entry_meta.get(id_key, (ORIGIN_LIVE, 0))
                        should_replace = False
                        if min_mutation_seq is not None and existing_mseq > min_mutation_seq:
                            should_replace = False
                        elif origin > existing_rank:
                            should_replace = True
                        elif overwrite_persisted and existing_rank <= ORIGIN_PERSISTED:
                            should_replace = True
                        if not should_replace:
                            continue
                        stored = self._truncate_copy(entry)
                        existing_ts = _entry_timestamp(existing_entry)
                        if existing_ts > 0 and _entry_timestamp(stored) <= 0:
                            stored["timestamp"] = existing_ts
                        replacements_by_id[id_key] = (inc_idx, stored)
                        accepted_entries.append(stored)
                        continue
                stored = self._truncate_copy(entry)
                incoming_dedup.append((inc_idx, stored))
                accepted_entries.append(stored)

            if not incoming_dedup and not replacements_by_id:
                context.last_access = now
                self._chats.move_to_end(chat_key)
                self._prune_locked(now)
                return 0, []

            # Build tagged candidate pool: (entry, is_changed, rank_group, rank_index, new_origin, new_mseq)
            candidates: list[tuple[dict, bool, int, int, int, int]] = []
            for inc_idx, stored in incoming_dedup:
                candidates.append((stored, True, 0, inc_idx, origin, 0))
            for exist_idx, entry in enumerate(existing_items):
                msg_id = entry.get("msg_id")
                id_key = str(msg_id) if msg_id is not None else None
                if id_key is not None and id_key in replacements_by_id:
                    inc_idx, replacement = replacements_by_id[id_key]
                    old_rank, old_mseq = context.entry_meta.get(id_key, (ORIGIN_LIVE, 0))
                    new_rank = max(old_rank, origin)
                    candidates.append((replacement, True, 0, inc_idx, new_rank, old_mseq))
                elif id_key is not None and id_key in incoming_pos_by_id:
                    old_rank, old_mseq = context.entry_meta.get(id_key, (ORIGIN_LIVE, 0))
                    candidates.append((entry, False, 0, incoming_pos_by_id[id_key], old_rank, old_mseq))
                else:
                    old_rank, old_mseq = (
                        context.entry_meta.get(id_key, (ORIGIN_LIVE, 0))
                        if id_key is not None
                        else (ORIGIN_LIVE, 0)
                    )
                    candidates.append((entry, False, 1, exist_idx, old_rank, old_mseq))

            ordered = self._sort_candidates(candidates)
            retained = ordered[-self.messages_per_chat :]
            changed_count = sum(1 for _, is_changed, _, _, _, _ in retained if is_changed)
            combined = [entry for entry, _, _, _, _, _ in retained]

            if changed_count == 0 and combined == existing_items:
                context.last_access = now
                self._chats.move_to_end(chat_key)
                self._prune_locked(now)
                return 0, []

            new_anchor = self._remap_render_anchor(existing_sequenced, context.render_anchor, combined)
            context.messages = deque(
                ((idx, item) for idx, item in enumerate(combined)),
                maxlen=self.messages_per_chat,
            )
            context.entry_meta = {
                str(entry["msg_id"]): (item_origin, item_mseq)
                for entry, _, _, _, item_origin, item_mseq in retained
                if entry.get("msg_id") is not None
            }
            context.next_seq = len(combined)
            context.render_anchor = new_anchor
            context.last_access = now
            self._chats.move_to_end(chat_key)
            self._prune_locked(now)

            retained_ids = {str(entry["msg_id"]) for entry in combined if entry.get("msg_id") is not None}
            accepted_retained = [
                entry
                for entry in accepted_entries
                if entry.get("msg_id") is None or str(entry["msg_id"]) in retained_ids
            ]
            return changed_count, accepted_retained

    def merge_history(
        self,
        chat_key: str,
        entries: list[dict],
        *,
        origin: int = ORIGIN_SYNC,
        overwrite_persisted: bool = False,
        min_mutation_seq: int | None = None,
    ) -> int:
        """Merge chronological backfilled/restored entries with live items without losing live content."""
        changed, _ = self.merge_history_with_details(
            chat_key,
            entries,
            origin=origin,
            overwrite_persisted=overwrite_persisted,
            min_mutation_seq=min_mutation_seq,
        )
        return changed

    def replace_range(
        self,
        chat_key: str,
        entries: list[dict],
        *,
        before_id: int,
        min_id: int | None,
        min_mutation_seq: int | None = None,
        origin: int = ORIGIN_LIVE,
    ) -> tuple[int, list[dict]]:
        """Authoritatively replace entries in [min_id, before_id) while preserving trigger and concurrent arrivals."""
        with self._lock:
            now = self._clock()
            self._prune_locked(now)
            context = self._chats.get(chat_key)
            if context is None:
                context = _ChatContext(deque(maxlen=self.messages_per_chat), now)
                self._chats[chat_key] = context

            existing_sequenced = list(context.messages)
            existing_items = [entry for _, entry in existing_sequenced]

            def _in_covered_range(entry: dict) -> bool:
                num_id = _numeric_msg_id(entry)
                if num_id is None or num_id >= before_id:
                    return False
                if min_id is not None and num_id < min_id:
                    return False
                return True

            preserved_live_ids: set[str] = set()

            kept_existing: list[tuple[int, dict, int, int]] = []
            for exist_idx, entry in enumerate(existing_items):
                msg_id = entry.get("msg_id")
                id_key = str(msg_id) if msg_id is not None else None
                rank, mseq = (
                    context.entry_meta.get(id_key, (ORIGIN_LIVE, 0))
                    if id_key is not None
                    else (ORIGIN_LIVE, 0)
                )
                if not _in_covered_range(entry):
                    kept_existing.append((exist_idx, entry, rank, mseq))
                    continue
                if min_mutation_seq is not None and mseq > min_mutation_seq and id_key is not None:
                    preserved_live_ids.add(id_key)
                    kept_existing.append((exist_idx, entry, rank, mseq))

            incoming_dedup: list[tuple[int, dict]] = []
            seen_ids: set[str] = set()
            for inc_idx, entry in enumerate(entries):
                msg_id = entry.get("msg_id")
                id_key = str(msg_id) if msg_id is not None else None
                if id_key is not None:
                    if id_key in seen_ids or id_key in preserved_live_ids:
                        continue
                    seen_ids.add(id_key)
                stored = self._truncate_copy(entry)
                incoming_dedup.append((inc_idx, stored))

            candidates: list[tuple[dict, bool, int, int, int, int]] = []
            for inc_idx, stored in incoming_dedup:
                candidates.append((stored, True, 0, inc_idx, origin, 0))
            for exist_idx, entry, rank, mseq in kept_existing:
                candidates.append((entry, False, 1, exist_idx, rank, mseq))

            ordered = self._sort_candidates(candidates)
            retained = ordered[-self.messages_per_chat :]
            combined = [entry for entry, _, _, _, _, _ in retained]
            new_anchor = self._remap_render_anchor(existing_sequenced, context.render_anchor, combined)

            context.messages = deque(
                ((idx, item) for idx, item in enumerate(combined)),
                maxlen=self.messages_per_chat,
            )
            context.entry_meta = {
                str(entry["msg_id"]): (item_origin, item_mseq)
                for entry, _, _, _, item_origin, item_mseq in retained
                if entry.get("msg_id") is not None
            }
            context.next_seq = len(combined)
            context.render_anchor = new_anchor
            context.last_access = now
            self._chats.move_to_end(chat_key)
            self._prune_locked(now)

            accepted_incoming = [stored for _, stored in incoming_dedup]
            accepted_incoming.extend(
                entry for entry in combined if str(entry.get("msg_id")) in preserved_live_ids
            )
            return len(accepted_incoming), accepted_incoming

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


def _get_chat_key(
    platform: str,
    chat_id: int | str,
    coordination_scope: str | None,
    *,
    thread_id: int | str | None = None,
) -> str:
    return chat_scope_key(coordination_scope or platform, platform, chat_id, thread_id=thread_id)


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


def _matches_chat_scope(
    msg: UnifiedMessage,
    *,
    platform: str,
    chat_id: int | str,
    thread_id: int | str | None,
) -> bool:
    if msg.platform != platform or not msg.chat:
        return False
    if normalize_chat_id(platform, msg.chat.id) != normalize_chat_id(platform, chat_id):
        return False
    return normalize_thread_id(msg.chat.thread_id) == normalize_thread_id(thread_id)


def add_message_to_context(msg: UnifiedMessage, *, coordination_scope: str | None = None) -> None:
    entry = _build_message_entry(msg)
    if entry is None:
        return
    chat_key = _get_chat_key(msg.platform, msg.chat.id, coordination_scope, thread_id=msg.chat.thread_id)
    _get_buffer().append(chat_key, entry, origin=ORIGIN_LIVE)
    persist_chat_entries(
        platform=msg.platform,
        chat_key=chat_key,
        entries=(entry,),
        overwrite=True,
    )


def context_mutation_seq(
    platform: str,
    chat_id: int | str,
    *,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
) -> int:
    chat_key = _get_chat_key(platform, chat_id, coordination_scope, thread_id=thread_id)
    return _get_buffer().mutation_seq(chat_key)


def is_chat_history_hydrated(
    platform: str,
    chat_id: int | str,
    *,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
) -> bool:
    return _get_buffer().is_hydrated(
        _get_chat_key(platform, chat_id, coordination_scope, thread_id=thread_id)
    )


def mark_chat_history_hydrated(
    platform: str,
    chat_id: int | str,
    *,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
) -> None:
    _get_buffer().mark_hydrated(_get_chat_key(platform, chat_id, coordination_scope, thread_id=thread_id))


def is_chat_store_loaded(
    platform: str,
    chat_id: int | str,
    *,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
) -> bool:
    return _get_buffer().is_store_loaded(
        _get_chat_key(platform, chat_id, coordination_scope, thread_id=thread_id)
    )


def mark_chat_store_loaded(
    platform: str,
    chat_id: int | str,
    *,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
) -> None:
    _get_buffer().mark_store_loaded(_get_chat_key(platform, chat_id, coordination_scope, thread_id=thread_id))


async def restore_chat_history(
    platform: str,
    chat_id: int | str,
    *,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
    reference_timestamp: float | None = None,
) -> int:
    """Restore persisted SQLite entries into RAM once per cold/evicted chat."""
    buffer = _get_buffer()
    chat_key = _get_chat_key(platform, chat_id, coordination_scope, thread_id=thread_id)
    if buffer.is_store_loaded(chat_key):
        return 0
    start_seq = buffer.mutation_seq(chat_key)
    persisted = await load_persisted_chat_entries(platform, chat_key)
    buffer.mark_store_loaded(chat_key)
    retention_seconds = get_settings().runtime.context_retention_seconds
    if reference_timestamp is not None and reference_timestamp > 0:
        persisted = [
            entry
            for entry in persisted
            if not _is_expired_relative(_entry_timestamp(entry), reference_timestamp, retention_seconds)
        ]
        buffer.prune_older_than(
            chat_key,
            reference_timestamp=reference_timestamp,
            max_age_seconds=retention_seconds,
        )
    if not persisted:
        return 0
    return buffer.merge_history(
        chat_key,
        persisted,
        origin=ORIGIN_PERSISTED,
        overwrite_persisted=False,
        min_mutation_seq=start_seq,
    )


def seed_chat_history(
    platform: str,
    chat_id: int | str,
    messages: list[UnifiedMessage],
    *,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
    origin: int = ORIGIN_SYNC,
    overwrite_persisted: bool = False,
    min_mutation_seq: int | None = None,
    reference_timestamp: float | None = None,
) -> int:
    """Merge chronological backfilled/synced messages into RAM and persistent store."""
    retention_seconds = get_settings().runtime.context_retention_seconds
    entries: list[dict] = []
    for item in messages:
        if not _matches_chat_scope(item, platform=platform, chat_id=chat_id, thread_id=thread_id):
            continue
        entry = _build_message_entry(item)
        if entry is None:
            continue
        if _is_expired_relative(_entry_timestamp(entry), reference_timestamp, retention_seconds):
            continue
        entries.append(entry)
    if not entries:
        return 0
    chat_key = _get_chat_key(platform, chat_id, coordination_scope, thread_id=thread_id)
    changed, accepted = _get_buffer().merge_history_with_details(
        chat_key,
        entries,
        origin=origin,
        overwrite_persisted=overwrite_persisted,
        min_mutation_seq=min_mutation_seq,
    )
    if accepted:
        persist_chat_entries(
            platform=platform,
            chat_key=chat_key,
            entries=accepted,
            overwrite=overwrite_persisted,
        )
    return changed


def reconcile_authoritative_history(
    platform: str,
    chat_id: int | str,
    messages: list[UnifiedMessage],
    *,
    before_id: int,
    requested_limit: int,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
    min_mutation_seq: int | None = None,
    reference_timestamp: float | None = None,
) -> int:
    """Replace stale RAM and SQLite entries in Discord's covered range while preserving trigger & live turns."""
    retention_seconds = get_settings().runtime.context_retention_seconds
    scoped_before: list[tuple[int, dict]] = []
    for item in messages:
        if not _matches_chat_scope(item, platform=platform, chat_id=chat_id, thread_id=thread_id):
            continue
        entry = _build_message_entry(item)
        if entry is None:
            continue
        num_id = _numeric_msg_id(entry)
        if num_id is None or num_id >= before_id:
            continue
        scoped_before.append((num_id, entry))

    # Covered range comes from the raw authoritative page before age filtering:
    # fewer than requested_limit results (including empty) proves no other messages exist < before_id.
    if len(scoped_before) < requested_limit:
        min_id: int | None = None
    else:
        min_id = min(num_id for num_id, _ in scoped_before)

    fresh_entries = [
        entry
        for _, entry in scoped_before
        if not _is_expired_relative(_entry_timestamp(entry), reference_timestamp, retention_seconds)
    ]

    chat_key = _get_chat_key(platform, chat_id, coordination_scope, thread_id=thread_id)
    buffer = _get_buffer()
    changed, accepted_incoming = buffer.replace_range(
        chat_key,
        fresh_entries,
        before_id=before_id,
        min_id=min_id,
        min_mutation_seq=min_mutation_seq,
        origin=ORIGIN_LIVE,
    )
    if reference_timestamp is not None and reference_timestamp > 0:
        buffer.prune_older_than(
            chat_key,
            reference_timestamp=reference_timestamp,
            max_age_seconds=retention_seconds,
        )
    persist_chat_entries(
        platform=platform,
        chat_key=chat_key,
        entries=accepted_incoming,
        overwrite=True,
        replace_range=(min_id, before_id),
    )
    return changed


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
    thread_id: int | str | None = None,
) -> None:
    if not bot_user:
        return

    compact_uid = compact_user_id(bot_user.id)
    user_name = bot_user.full_name or bot_user.first_name or "Bot"
    if bot_user.username and bot_user.username.lstrip("@") != compact_uid:
        user_name += f" (@{bot_user.username})"
    chat_key = _get_chat_key(platform, chat_id, coordination_scope, thread_id=thread_id)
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
    _get_buffer().append(chat_key, entry, origin=ORIGIN_LIVE)
    persist_chat_entries(
        platform=platform,
        chat_key=chat_key,
        entries=(entry,),
        overwrite=True,
    )


def buffered_chat_messages(
    platform: str,
    chat_id: int | str,
    *,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
) -> list[dict]:
    return _get_buffer().snapshot(_get_chat_key(platform, chat_id, coordination_scope, thread_id=thread_id))


def text_excerpt(text: str, limit: int) -> str:
    """Keep the opening and the end, with an explicit gap between them."""
    if len(text) <= limit:
        return text
    if limit <= 1:
        return "…" if limit == 1 else ""
    head = (limit - 1) * 3 // 5
    tail = limit - 1 - head
    return f"{text[:head]}…{text[-tail:]}"


def _history_header(message: dict, speaker_names: dict[str, str] | None = None) -> str:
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
        reply_uid = compact_user_id(message["reply_to_user_id"])
        reply_name = speaker_names.get(reply_uid) if speaker_names else None
        if reply_name:
            fields.append(f"to {reply_name} [u:{reply_uid}]")
        else:
            fields.append(f"to:u:{reply_uid}")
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
    thread_id: int | str | None = None,
    max_chars: int = RECENT_CONTEXT_MAX_CHARS,
    max_messages: int | None = None,
    reference_timestamp: float | None = None,
    max_gap_seconds: float | None = None,
    max_age_seconds: float | None = None,
) -> RecentContextStats:
    """Render chronological history with cache-stable windowing, gap cutoff, and return render stats."""
    buffer = _get_buffer()
    chat_key = _get_chat_key(platform, chat_id, coordination_scope, thread_id=thread_id)
    sequenced, anchor = buffer.snapshot_for_render(chat_key)
    buffered_count = len(sequenced)

    effective_max_gap = buffer.ttl_seconds if max_gap_seconds is None else max_gap_seconds
    effective_max_age = (
        get_settings().runtime.context_retention_seconds if max_age_seconds is None else max_age_seconds
    )

    effective_ref_ts: float | None = None
    if reference_timestamp is not None and reference_timestamp > 0:
        effective_ref_ts = float(reference_timestamp)
    elif current_msg_id is not None:
        current_id_str = str(current_msg_id)
        for _, entry in reversed(sequenced):
            if str(entry.get("msg_id")) == current_id_str:
                ts = _entry_timestamp(entry)
                if ts > 0:
                    effective_ref_ts = ts
                break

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

    speaker_names = {
        compact_user_id(entry["user_id"]): (
            "you" if entry.get("is_bot") else " ".join(entry["user_name"].split())[:80]
        )
        for entry in messages
        if entry.get("user_id") is not None
    }

    rows = []
    seen = {str(current_msg_id)} if current_msg_id is not None else set()
    remaining = max_chars
    gap_anchor_ts: float | None = effective_ref_ts
    for message in reversed(messages):
        if max_messages is not None and len(rows) == max_messages:
            break
        message_id = str(message["msg_id"])
        if message_id in seen:
            continue
        seen.add(message_id)

        msg_ts = _entry_timestamp(message)
        if _is_expired_relative(msg_ts, effective_ref_ts, effective_max_age):
            break
        if msg_ts > 0 and effective_max_gap > 0:
            if effective_ref_ts is not None and msg_ts > effective_ref_ts:
                # Message arrived after the trigger (e.g. during retrieval); keep it without advancing anchor.
                pass
            elif gap_anchor_ts is not None:
                if (gap_anchor_ts - msg_ts) > effective_max_gap:
                    break
                gap_anchor_ts = min(gap_anchor_ts, msg_ts)
            else:
                gap_anchor_ts = msg_ts

        header = _history_header(message, speaker_names)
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
    thread_id: int | str | None = None,
    max_chars: int = RECENT_CONTEXT_MAX_CHARS,
    max_messages: int | None = None,
    reference_timestamp: float | None = None,
    max_gap_seconds: float | None = None,
    max_age_seconds: float | None = None,
) -> tuple[str, set[str]]:
    """Render chronological history and return the IDs whose text appears in full."""
    stats = get_recent_context_with_stats(
        platform,
        chat_id,
        current_msg_id,
        coordination_scope=coordination_scope,
        thread_id=thread_id,
        max_chars=max_chars,
        max_messages=max_messages,
        reference_timestamp=reference_timestamp,
        max_gap_seconds=max_gap_seconds,
        max_age_seconds=max_age_seconds,
    )
    return stats.rendered, stats.complete_ids


def _recent_media(
    platform: str,
    chat_id: int | str,
    *,
    allowed: Callable[[str | None], bool],
    max_count: int,
    coordination_scope: str | None,
    thread_id: int | str | None = None,
) -> list[dict]:
    result = []
    for message in reversed(
        _get_buffer().snapshot(_get_chat_key(platform, chat_id, coordination_scope, thread_id=thread_id))
    ):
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
    platform: str,
    chat_id: int | str,
    max_count: int = 10,
    *,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
) -> list[dict]:
    return _recent_media(
        platform,
        chat_id,
        allowed=lambda media_type: (
            media_type == "photo" or bool(media_type and media_type.startswith("sticker"))
        ),
        max_count=max_count,
        coordination_scope=coordination_scope,
        thread_id=thread_id,
    )


def get_recent_audio_messages(
    platform: str,
    chat_id: int | str,
    max_count: int = 10,
    *,
    coordination_scope: str | None = None,
    thread_id: int | str | None = None,
) -> list[dict]:
    return _recent_media(
        platform,
        chat_id,
        allowed=lambda media_type: media_type in {"voice", "audio"},
        max_count=max_count,
        coordination_scope=coordination_scope,
        thread_id=thread_id,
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
    """Find recent literal matches within the triggering chat (and topic/thread) context."""
    messages = buffered_chat_messages(
        msg.platform,
        msg.chat.id,
        coordination_scope=coordination_scope,
        thread_id=msg.chat.thread_id,
    )
    retention_seconds = get_settings().runtime.context_retention_seconds
    ref_ts = msg.date if msg.date > 0 else None
    query = query.casefold()
    sender_filter = sender.casefold() if sender else None
    seen = {str(msg.id)}
    results = []
    for entry in reversed(messages):
        if _is_expired_relative(_entry_timestamp(entry), ref_ts, retention_seconds):
            continue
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
    """Return the retained text for one message from this chat (and topic/thread) without a platform fetch."""
    messages = buffered_chat_messages(
        msg.platform,
        msg.chat.id,
        coordination_scope=coordination_scope,
        thread_id=msg.chat.thread_id,
    )
    retention_seconds = get_settings().runtime.context_retention_seconds
    ref_ts = msg.date if msg.date > 0 else None
    for entry in reversed(messages):
        if _is_expired_relative(_entry_timestamp(entry), ref_ts, retention_seconds):
            continue
        if str(entry["msg_id"]) == message_id:
            return [_history_match(entry, entry["text"])]
    return []
