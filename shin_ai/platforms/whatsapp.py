from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from collections.abc import Iterable
from pathlib import Path
from threading import RLock
from typing import Any

from shin_ai.data.loader import DATA_DIR
from shin_ai.platforms.base import PlatformAdapter
from shin_ai.platforms.models import (
    UnifiedChat,
    UnifiedMedia,
    UnifiedMessage,
    UnifiedUser,
    is_inline_image,
)
from shin_ai.platforms.whatsapp_helpers import (
    collect_mentioned_identity_tokens,
    extract_local_user_id,
    find_cache_key,
    is_same_chat_identity,
    jid_to_user_id,
    jid_to_username,
    normalize_jid_identity,
    normalize_message_timestamp,
)
from shin_ai.platforms.whatsapp_mentions import (
    WhatsAppParticipantDirectory,
    contains_bot_text_mention,
    prepare_outgoing_mentions,
)
from shin_ai.platforms.whatsapp_message import (
    apply_media,
    deserialize_media_descriptor,
    extract_context_info,
    extract_text_and_caption,
    resolve_mentions_and_text,
    serialize_media_descriptor,
    unwrap_message,
)
from shin_ai.platforms.whatsapp_runtime import (
    ChatPresence,
    ChatPresenceMedia,
    ContextInfoType,
    Jid2String,
    JIDType,
    MessageEvent,
    MessageEventType,
    NewClient,
    ParticipantChange,
    SendResponseType,
    WaMessage,
    build_jid,
)
from shin_ai.services.native_work import NativeWorkLimiter
from shin_ai.settings import get_settings
from shin_ai.utils.context_manager import (
    load_chat_media_descriptor_async,
    save_chat_media_descriptors,
    save_chat_media_descriptors_async,
    seed_chat_history,
)
from shin_ai.utils.identity_links import (
    load_whatsapp_pn_links,
    record_whatsapp_links,
    resolve_identity,
)
from shin_ai.utils.logger_config import logger

WHATSAPP_STICKERS_DIR = DATA_DIR / "whatsapp_stickers"
_GROUP_INFO_CACHE_TTL_SECONDS = 30.0
_MAX_PERSISTED_IDENTITY_LINKS = 2_048


class WhatsAppPlatform(PlatformAdapter):
    def __init__(self, session_name: str):
        self.client = NewClient(session_name)
        self._session_name = session_name
        self._loop: asyncio.AbstractEventLoop | None = None
        self._connect_task: asyncio.Task | None = None
        self._bot_user_cache: UnifiedUser | None = None
        self._cache_lock = RLock()
        self._raw_message_cache: OrderedDict[tuple[str, str], MessageEventType] = OrderedDict()
        self._unified_message_cache: OrderedDict[tuple[str, str], UnifiedMessage] = OrderedDict()
        self._cache_limit = get_settings().runtime.platform_message_cache_size
        self._group_title_cache: OrderedDict[str, str] = OrderedDict()
        self._group_info_cache: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._group_info_inflight: dict[str, asyncio.Task[Any]] = {}
        self._participant_directory = WhatsAppParticipantDirectory()
        self._persisted_identity_links: OrderedDict[tuple[str, str], None] = OrderedDict()
        self._identity_links_hydrated = False
        self._media_downloads = NativeWorkLimiter(1, task_name="shinai-whatsapp-media")

    def _lock(self) -> RLock:
        lock = getattr(self, "_cache_lock", None)
        if lock is None:
            lock = RLock()
            self._cache_lock = lock
        return lock

    def _group_info_store(self) -> OrderedDict[str, tuple[float, Any]]:
        cache = getattr(self, "_group_info_cache", None)
        if cache is None:
            cache = OrderedDict()
            self._group_info_cache = cache
        return cache

    def _group_info_tasks(self) -> dict[str, asyncio.Task[Any]]:
        inflight = getattr(self, "_group_info_inflight", None)
        if inflight is None:
            inflight = {}
            self._group_info_inflight = inflight
        return inflight

    def _cache_group_info(self, chat_id: str, group_info: Any) -> None:
        if group_info is None:
            return
        cache = self._group_info_store()
        limit = getattr(self, "_cache_limit", 500)
        with self._lock():
            cache[chat_id] = (time.monotonic(), group_info)
            cache.move_to_end(chat_id)
            while len(cache) > limit:
                cache.popitem(last=False)

    def _get_cached_group_info(self, chat_id: str) -> Any | None:
        cache = self._group_info_store()
        now = time.monotonic()
        with self._lock():
            entry = cache.get(chat_id)
            if entry is None:
                return None
            cached_at, group_info = entry
            if now - cached_at > _GROUP_INFO_CACHE_TTL_SECONDS:
                cache.pop(chat_id, None)
                return None
            cache.move_to_end(chat_id)
            return group_info

    def _invalidate_group_info(self, chat_id: str) -> None:
        cache = getattr(self, "_group_info_cache", None)
        if cache is not None:
            with self._lock():
                cache.pop(chat_id, None)

    async def _fetch_group_info(self, chat_jid: JIDType, chat_id: str, *, force: bool = False) -> Any | None:
        if not force:
            cached = self._get_cached_group_info(chat_id)
            if cached is not None:
                return cached

        inflight = self._group_info_tasks()
        existing = inflight.get(chat_id) if not force else None
        if existing is not None and not existing.done():
            return await asyncio.shield(existing)

        client = getattr(self, "client", None)
        get_info = getattr(client, "get_group_info", None) if client else None
        if get_info is None:
            return None

        timeout = get_settings().runtime.context_lookup_timeout_seconds

        async def _load() -> Any:
            async with asyncio.timeout(timeout):
                info = await self._run_sync(get_info, chat_jid)
            if info is not None and inflight.get(chat_id) is asyncio.current_task():
                self._cache_group_info(chat_id, info)
            return info

        task = asyncio.create_task(_load(), name="shinai-whatsapp-group-info")
        inflight[chat_id] = task

        def _cleanup(done_task: asyncio.Task[Any]) -> None:
            if inflight.get(chat_id) is done_task:
                inflight.pop(chat_id, None)
            if not done_task.cancelled():
                done_task.exception()

        task.add_done_callback(_cleanup)
        return await asyncio.shield(task)

    def _participants(self) -> WhatsAppParticipantDirectory:
        directory = getattr(self, "_participant_directory", None)
        if directory is None:
            directory = WhatsAppParticipantDirectory()
            self._participant_directory = directory
        return directory

    def _persisted_links(self) -> OrderedDict[tuple[str, str], None]:
        cache = getattr(self, "_persisted_identity_links", None)
        if cache is None:
            cache = OrderedDict()
            self._persisted_identity_links = cache
        return cache

    def _hydrate_persisted_identities_sync(self) -> int:
        if getattr(self, "_identity_links_hydrated", False):
            return 0
        try:
            links = load_whatsapp_pn_links(limit=_MAX_PERSISTED_IDENTITY_LINKS)
        except Exception as error:
            logger.warning("Failed to hydrate persisted WhatsApp identity links: %s", error)
            return 0
        directory = self._participants()
        persisted = self._persisted_links()
        with self._lock():
            for lid_jid, pn_jid in links:
                directory.record(pn_jid=pn_jid, lid_jid=lid_jid)
                persisted[(lid_jid, pn_jid)] = None
                persisted.move_to_end((lid_jid, pn_jid))
            while len(persisted) > _MAX_PERSISTED_IDENTITY_LINKS * 2:
                persisted.popitem(last=False)
            self._identity_links_hydrated = True
        return len(links)

    async def _ensure_persisted_identities_loaded(self) -> None:
        if getattr(self, "_identity_links_hydrated", False):
            return
        await asyncio.to_thread(self._hydrate_persisted_identities_sync)

    def _collect_new_identity_pairs(
        self, pairs: Iterable[tuple[str | None, str | None]]
    ) -> list[tuple[str, str]]:
        persisted = self._persisted_links()
        pending: dict[tuple[str, str], None] = {}
        with self._lock():
            for first, second in pairs:
                a = normalize_jid_identity(first or "")
                b = normalize_jid_identity(second or "")
                if not a or not b or a == b:
                    continue
                if a.endswith("@lid") and b.endswith("@s.whatsapp.net"):
                    pair = (a, b)
                elif a.endswith("@s.whatsapp.net") and b.endswith("@lid"):
                    pair = (b, a)
                else:
                    continue
                if pair not in persisted:
                    pending[pair] = None
        return list(pending)

    def _mark_identity_pairs_persisted(self, pairs: list[tuple[str, str]]) -> None:
        if not pairs:
            return
        persisted = self._persisted_links()
        with self._lock():
            for pair in pairs:
                persisted[pair] = None
                persisted.move_to_end(pair)
            while len(persisted) > _MAX_PERSISTED_IDENTITY_LINKS * 2:
                persisted.popitem(last=False)

    def _persist_identity_pairs_sync(self, pairs: Iterable[tuple[str | None, str | None]]) -> int:
        pending = self._collect_new_identity_pairs(pairs)
        if not pending:
            return 0
        try:
            changed = record_whatsapp_links(pending)
        except Exception as error:
            logger.warning("Failed to persist WhatsApp identity links: %s", error)
            return 0
        self._mark_identity_pairs_persisted(pending)
        return changed

    async def _persist_identity_pairs_async(self, pairs: Iterable[tuple[str | None, str | None]]) -> int:
        pending = self._collect_new_identity_pairs(pairs)
        if not pending:
            return 0
        try:
            changed = await asyncio.to_thread(record_whatsapp_links, pending)
        except Exception as error:
            logger.warning("Failed to persist WhatsApp identity links: %s", error)
            return 0
        self._mark_identity_pairs_persisted(pending)
        return changed

    def _record_bot_identity(self, *, chat_id: str | None = None) -> tuple[str | None, str | None]:
        client = getattr(self, "client", None)
        me = getattr(client, "me", None) if client else None
        if not me:
            return None, None
        pn_jid = Jid2String(me.JID) if me.JID.ListFields() else None
        lid_obj = getattr(me, "LID", None)
        lid_jid = Jid2String(lid_obj) if lid_obj and lid_obj.ListFields() else None
        push_name = getattr(me, "PushName", None) or None
        if pn_jid or lid_jid:
            self._participants().record(
                chat_id=chat_id,
                pn_jid=pn_jid,
                lid_jid=lid_jid,
                display_name=push_name,
                is_self=True,
            )
        return lid_jid, pn_jid

    def _index_group_info(
        self,
        chat_id: str,
        group_info,
        *,
        discovered_pairs: list[tuple[str, str]] | None = None,
    ) -> str | None:
        if not group_info:
            return None
        title = None
        if getattr(group_info, "GroupName", None) and group_info.GroupName.Name:
            title = group_info.GroupName.Name
            cache = getattr(self, "_group_title_cache", None)
            if cache is not None:
                with self._lock():
                    cache[chat_id] = title
                    cache.move_to_end(chat_id)
                self._trim_cache_if_needed()

        directory = self._participants()
        bot_tokens = self._collect_bot_identity_tokens()
        for participant in getattr(group_info, "Participants", ()) or ():
            jid_str = Jid2String(participant.JID) if participant.JID.ListFields() else None
            lid_str = Jid2String(participant.LID) if participant.LID.ListFields() else None
            pn_str = Jid2String(participant.PhoneNumber) if participant.PhoneNumber.ListFields() else None
            display_name = getattr(participant, "DisplayName", None) or None
            candidate_tokens = collect_mentioned_identity_tokens(
                [val for val in (jid_str, lid_str, pn_str) if val]
            )
            contact = directory.record(
                chat_id=chat_id,
                routing_jid=jid_str,
                pn_jid=pn_str,
                lid_jid=lid_str,
                display_name=display_name,
                is_self=bool(bot_tokens & candidate_tokens),
            )
            if discovered_pairs is not None and contact and contact.lid_jid and contact.pn_jid:
                discovered_pairs.append((contact.lid_jid, contact.pn_jid))
        directory.mark_group_indexed(chat_id)
        return title

    async def _ensure_group_participants(
        self, chat_jid: JIDType, chat_id: str, *, force: bool = False
    ) -> str | None:
        directory = self._participants()
        if not force and directory.is_group_indexed(chat_id):
            cache = getattr(self, "_group_title_cache", None)
            if cache is not None and chat_id in cache:
                cache.move_to_end(chat_id)
                return cache[chat_id]
            return None
        client = getattr(self, "client", None)
        get_info = getattr(client, "get_group_info", None) if client else None
        if not callable(get_info):
            return None
        try:
            group_info = await self._fetch_group_info(chat_jid, chat_id, force=force)
            discovered_pairs: list[tuple[str, str]] = []
            title = self._index_group_info(chat_id, group_info, discovered_pairs=discovered_pairs)
            if discovered_pairs:
                await self._persist_identity_pairs_async(discovered_pairs)
            return title
        except TimeoutError:
            logger.warning(
                "Timed out fetching WhatsApp group info",
                extra={"event_name": "whatsapp.group_info_timeout"},
            )
            return None
        except Exception as e:
            logger.debug("Failed to fetch group info for %s: %s", chat_id, e)
            return None

    def _resolve_participant_user(self, raw_jid: str, *, chat_id: str | None = None) -> UnifiedUser | None:
        self._record_bot_identity(chat_id=chat_id)
        contact = self._participants().lookup(raw_jid, chat_id=chat_id)
        if contact is not None:
            return contact.to_unified_user(fallback_jid=raw_jid)
        bot_tokens = self._collect_bot_identity_tokens()
        raw_tokens = collect_mentioned_identity_tokens([raw_jid]) if raw_jid else set()
        if bot_tokens & raw_tokens:
            norm = normalize_jid_identity(raw_jid) or raw_jid
            local = extract_local_user_id(norm)
            return UnifiedUser(id=norm, username=local or None, first_name=local or norm, is_self=True)
        return None

    @property
    def platform_name(self) -> str:
        return "whatsapp"

    @property
    def supports_stickers(self) -> bool:
        # WhatsApp stickers are supported through Neonize when the sticker source is
        # a valid URL/path (optionally prefixed with `wa:`).
        return True

    @property
    def supports_member_restrictions(self) -> bool:
        return False

    @property
    def supported_moderation_actions(self) -> frozenset[str]:
        # ban and kick both resolve to removing the participant, so advertising
        # "ban" would promise a permanent block the platform never applies.
        # mute/unmute raise; unban/add have no faithful WhatsApp equivalent.
        return frozenset({"kick"})

    @property
    def uses_integer_message_ids(self) -> bool:
        # Stanza ids are opaque strings such as "3EB0C767D..."; coercing them
        # to int would silently discard every reply target.
        return False

    @property
    def sticker_id_prefix(self) -> str:
        return "wa:"

    @property
    def prefers_native_reply(self) -> bool:
        return True

    @property
    def coordination_scope(self) -> str:
        me = self.client.me
        if me and me.JID.ListFields():
            identity = normalize_jid_identity(Jid2String(me.JID))
        else:
            identity = self._session_name
        return f"whatsapp:{self.credential_fingerprint(identity)}"

    @property
    def event_loop(self) -> asyncio.AbstractEventLoop | None:
        return self._loop

    async def _run_sync(self, func, *args, **kwargs):
        return await asyncio.to_thread(func, *args, **kwargs)

    def _trim_cache_if_needed(self) -> None:
        with self._cache_lock:
            while len(self._raw_message_cache) > self._cache_limit:
                self._raw_message_cache.popitem(last=False)
            while len(self._unified_message_cache) > self._cache_limit:
                self._unified_message_cache.popitem(last=False)
            while len(self._group_title_cache) > self._cache_limit:
                self._group_title_cache.popitem(last=False)

    def _chat_id_to_jid(self, chat_id: int | str) -> JIDType:
        chat = str(chat_id)
        if "@" in chat:
            user, server = chat.split("@", 1)
            return build_jid(user, server)
        if "-" in chat:
            return build_jid(chat, "g.us")
        return build_jid(chat, "s.whatsapp.net")

    def _user_id_to_jid(self, user_id: int | str) -> JIDType:
        user = str(user_id)
        if "@" in user:
            raw_user, server = user.split("@", 1)
            return build_jid(raw_user, server)
        return build_jid(user, "s.whatsapp.net")

    def _build_quoted_message(
        self, context_info: ContextInfoType, chat: UnifiedChat
    ) -> UnifiedMessage | None:
        if not context_info.stanzaID:
            return None
        if not context_info.quotedMessage.ListFields():
            return None

        participant = context_info.participant or ""
        resolved_user = (
            self._resolve_participant_user(participant, chat_id=str(chat.id)) if participant else None
        )
        if resolved_user is not None:
            quoted_user = resolved_user
        else:
            participant_id = normalize_jid_identity(participant)
            participant_user = extract_local_user_id(participant)
            display_name = participant_user or participant_id or "unknown"

            bot_tokens = self._collect_bot_identity_tokens()
            participant_tokens = collect_mentioned_identity_tokens([participant]) if participant else set()

            quoted_user = UnifiedUser(
                id=participant_id or display_name,
                username=participant_user if participant_user != "unknown" else None,
                first_name=display_name,
                is_self=bool(bot_tokens & participant_tokens),
            )

        quoted_body = unwrap_message(context_info.quotedMessage)
        quoted_text, quoted_caption = extract_text_and_caption(quoted_body)

        quoted = UnifiedMessage(
            platform=self.platform_name,
            id=str(context_info.stanzaID),
            chat=chat,
            from_user=quoted_user,
            text=quoted_text,
            caption=quoted_caption,
            date=0.0,
            native_msg=context_info.quotedMessage,
        )
        apply_media(quoted, quoted_body)
        return quoted

    def _cache_unified_message(self, unified: UnifiedMessage, *, overwrite: bool = True) -> None:
        cache_key = (str(unified.chat.id), str(unified.id))
        with self._lock():
            if (
                not overwrite
                and find_cache_key(self._unified_message_cache, unified.chat.id, unified.id) is not None
            ):
                return
            self._unified_message_cache[cache_key] = unified
            self._unified_message_cache.move_to_end(cache_key)
        self._trim_cache_if_needed()

    def _cache_message(self, unified: UnifiedMessage, event_msg: MessageEventType) -> None:
        cache_key = (str(unified.chat.id), str(unified.id))
        with self._cache_lock:
            self._raw_message_cache[cache_key] = event_msg
            self._unified_message_cache[cache_key] = unified
            self._raw_message_cache.move_to_end(cache_key)
            self._unified_message_cache.move_to_end(cache_key)
        self._trim_cache_if_needed()

    def _get_cached_unified_message(self, chat_id: int | str, message_id: int | str) -> UnifiedMessage | None:
        with self._cache_lock:
            cache_key = find_cache_key(self._unified_message_cache, chat_id, message_id)
            if not cache_key:
                return None
            self._unified_message_cache.move_to_end(cache_key)
            return self._unified_message_cache.get(cache_key)

    def get_cached_raw_message(self, chat_id: int | str, message_id: int | str) -> MessageEventType | None:
        with self._cache_lock:
            cache_key = find_cache_key(self._raw_message_cache, chat_id, message_id)
            if not cache_key:
                return None
            self._raw_message_cache.move_to_end(cache_key)
            return self._raw_message_cache.get(cache_key)

    async def ingest_event_message(self, event_msg: MessageEventType) -> UnifiedMessage:
        unified = await self.to_unified_message(event_msg)
        self._cache_message(unified, event_msg)
        quoted = unified.reply_to_message
        if quoted is not None:
            self._cache_unified_message(quoted, overwrite=False)
        if str(unified.chat.id).lower() != "status@broadcast":
            own_descriptor = serialize_media_descriptor(unified)
            if own_descriptor is not None:
                await save_chat_media_descriptors_async(
                    self.platform_name,
                    unified.chat.id,
                    [(unified.id, own_descriptor)],
                    coordination_scope=self.coordination_scope,
                    overwrite=True,
                )
            if quoted is not None:
                quoted_descriptor = serialize_media_descriptor(quoted)
                if quoted_descriptor is not None:
                    await save_chat_media_descriptors_async(
                        self.platform_name,
                        unified.chat.id,
                        [(quoted.id, quoted_descriptor)],
                        coordination_scope=self.coordination_scope,
                        overwrite=False,
                    )
        return unified

    def ingest_history_sync(self, event: Any, *, max_per_chat: int | None = None) -> dict[str, int]:
        """Warm in-memory participant mappings and recent chat buffers from WhatsApp HistorySyncEv."""
        data = getattr(event, "Data", None)
        if data is None:
            return {"mappings": 0, "pushnames": 0, "chats": 0, "messages": 0}

        configured_limit = get_settings().runtime.context_messages_per_chat
        effective_limit = configured_limit if max_per_chat is None else min(max_per_chat, configured_limit)
        max_per_chat = max(1, effective_limit)
        directory = self._participants()
        self._hydrate_persisted_identities_sync()
        discovered_pairs: list[tuple[str | None, str | None]] = [self._record_bot_identity()]
        mappings_count = 0
        for mapping in getattr(data, "phoneNumberToLidMappings", ()) or ():
            pn_jid = getattr(mapping, "pnJID", "") or None
            lid_jid = getattr(mapping, "lidJID", "") or None
            if pn_jid or lid_jid:
                contact = directory.record(pn_jid=pn_jid, lid_jid=lid_jid)
                if contact and contact.lid_jid and contact.pn_jid:
                    discovered_pairs.append((contact.lid_jid, contact.pn_jid))
                mappings_count += 1
        self._persist_identity_pairs_sync(discovered_pairs)

        pushnames_count = 0
        for entry in getattr(data, "pushnames", ()) or ():
            raw_id = getattr(entry, "ID", "") or ""
            pushname = getattr(entry, "pushname", "") or ""
            if raw_id and pushname:
                directory.record(routing_jid=raw_id, display_name=pushname)
                pushnames_count += 1

        chats_seeded = 0
        messages_seeded = 0
        scope = self.coordination_scope
        for conv in getattr(data, "conversations", ()) or ():
            raw_chat_id = getattr(conv, "ID", "") or ""
            chat_id = normalize_jid_identity(raw_chat_id) or raw_chat_id
            if not chat_id or chat_id.lower() == "status@broadcast":
                continue

            is_group = chat_id.endswith("@g.us")
            chat_type = "GROUP" if is_group else "PRIVATE"
            chat_title = (getattr(conv, "name", "") or getattr(conv, "displayName", "") or "").strip() or None
            if is_group and chat_title:
                with self._cache_lock:
                    self._group_title_cache[chat_id] = chat_title
                    self._group_title_cache.move_to_end(chat_id)
                self._trim_cache_if_needed()

            chat = UnifiedChat(id=chat_id, title=chat_title, type=chat_type)
            raw_items = list(getattr(conv, "messages", ()) or ())
            if not raw_items:
                continue

            ordered: list[tuple[float, UnifiedMessage]] = []
            for item in raw_items:
                web_msg = getattr(item, "message", None)
                if web_msg is None:
                    continue
                key = getattr(web_msg, "key", None)
                msg_id = getattr(key, "ID", "") if key is not None else ""
                remote = getattr(key, "remoteJID", "")
                if remote and not is_same_chat_identity(remote, chat_id):
                    continue
                wa_payload = getattr(web_msg, "message", None)
                if not msg_id or wa_payload is None or not wa_payload.ListFields():
                    continue

                is_from_me = bool(getattr(key, "fromMe", False))
                sender_raw = (
                    (getattr(key, "participant", "") or getattr(web_msg, "participant", "") or "")
                    if is_group
                    else ("" if is_from_me else chat_id)
                )
                if (
                    is_from_me
                    and getattr(self, "client", None)
                    and self.client.me
                    and self.client.me.JID.ListFields()
                ):
                    sender_raw = Jid2String(self.client.me.JID)
                push_name = getattr(web_msg, "pushName", "") or None

                contact = (
                    directory.record(
                        chat_id=chat_id,
                        routing_jid=sender_raw or None,
                        display_name=push_name,
                        is_self=is_from_me,
                    )
                    if sender_raw
                    else None
                )
                if contact is not None:
                    from_user = contact.to_unified_user(fallback_jid=sender_raw)
                    from_user.is_self = is_from_me
                elif sender_raw:
                    norm_sender = normalize_jid_identity(sender_raw) or sender_raw
                    local = extract_local_user_id(norm_sender)
                    from_user = UnifiedUser(
                        id=norm_sender,
                        username=local or None,
                        first_name=push_name or local or norm_sender,
                        is_self=is_from_me,
                    )
                else:
                    continue

                body = unwrap_message(wa_payload)
                text, caption = extract_text_and_caption(body)
                context_info = extract_context_info(body)
                entities = []
                caption_entities = []
                if context_info:

                    def _resolve(jid: str, _cid: str = chat_id) -> UnifiedUser | None:
                        return self._resolve_participant_user(jid, chat_id=_cid)

                    if text:
                        text, entities = resolve_mentions_and_text(context_info, text, resolve_user=_resolve)
                    elif caption:
                        caption, caption_entities = resolve_mentions_and_text(
                            context_info, caption, resolve_user=_resolve
                        )

                ts = normalize_message_timestamp(getattr(web_msg, "messageTimestamp", 0))
                unified = UnifiedMessage(
                    platform=self.platform_name,
                    id=str(msg_id),
                    chat=chat,
                    from_user=from_user,
                    text=text,
                    caption=caption,
                    date=ts,
                    entities=entities,
                    caption_entities=caption_entities,
                    reply_to_message_id=str(context_info.stanzaID)
                    if context_info and context_info.stanzaID
                    else None,
                )
                apply_media(unified, body)
                if context_info and context_info.stanzaID and context_info.quotedMessage.ListFields():
                    unified.reply_to_message = self._build_quoted_message(context_info, chat)
                if not (
                    unified.text
                    or unified.caption
                    or unified.photo
                    or unified.sticker
                    or unified.voice
                    or unified.audio
                    or unified.video
                    or unified.document
                ):
                    continue
                ordered.append((ts, unified))

            if not ordered:
                continue
            ordered.sort(key=lambda pair: pair[0])
            recent_msgs = [msg for _, msg in ordered[-max_per_chat:]]
            media_descriptors: dict[str, bytes] = {}
            with self._cache_lock:
                for unified in recent_msgs:
                    own_desc = serialize_media_descriptor(unified)
                    if own_desc is not None:
                        media_descriptors[str(unified.id)] = own_desc
                    quoted = unified.reply_to_message
                    if quoted is not None and str(quoted.id) not in media_descriptors:
                        quoted_desc = serialize_media_descriptor(quoted)
                        if quoted_desc is not None:
                            media_descriptors[str(quoted.id)] = quoted_desc
                    if find_cache_key(self._unified_message_cache, unified.chat.id, unified.id) is not None:
                        continue
                    cache_key = (str(unified.chat.id), str(unified.id))
                    self._unified_message_cache[cache_key] = unified
                    self._unified_message_cache.move_to_end(cache_key)
            self._trim_cache_if_needed()

            if media_descriptors:
                save_chat_media_descriptors(
                    self.platform_name,
                    chat_id,
                    list(media_descriptors.items()),
                    coordination_scope=scope,
                    overwrite=False,
                )

            seeded = seed_chat_history(
                self.platform_name,
                chat_id,
                recent_msgs,
                coordination_scope=scope,
                uses_integer_message_ids=self.uses_integer_message_ids,
            )
            if seeded:
                chats_seeded += 1
                messages_seeded += seeded

        summary = {
            "mappings": mappings_count,
            "pushnames": pushnames_count,
            "chats": chats_seeded,
            "messages": messages_seeded,
        }
        if any(summary.values()):
            logger.info(
                "WhatsApp history synced — mappings=%d pushnames=%d chats=%d messages=%d",
                mappings_count,
                pushnames_count,
                chats_seeded,
                messages_seeded,
                extra={"event_name": "whatsapp.history_synced", "event_fields": summary},
            )
        return summary

    def _collect_bot_identity_tokens(self) -> set[str]:
        """Build a set of ALL possible identity strings for the bot.

        This includes full JID, normalized JID, local user part, LID (Linked
        Identity), and alternate representations.  We use this set to test
        against mentionedJID entries with a single set-intersection.
        """
        tokens: set[str] = set()
        me = self.client.me
        if not me:
            return tokens

        # --- Phone-based JID (e.g. 201234567890@s.whatsapp.net) ---
        if me.JID.ListFields():
            jid = me.JID

            if jid.User:
                tokens.add(jid.User.lower())

            full_jid = Jid2String(jid)
            if full_jid:
                tokens.add(full_jid.lower())

            normalized = normalize_jid_identity(full_jid)
            if normalized:
                tokens.add(normalized.lower())

            local = extract_local_user_id(full_jid)
            if local:
                tokens.add(local.lower())

            raw_user = str(jid.User).split(":", 1)[0] if jid.User else ""
            if raw_user:
                tokens.add(raw_user.lower())

        # --- LID (Linked Identity, e.g. 45776516415716@lid) ---
        # WhatsApp now uses LIDs in group mentionedJID instead of phone JIDs.
        try:
            lid = me.LID
            if lid and lid.ListFields():
                if lid.User:
                    tokens.add(lid.User.lower())

                lid_full = Jid2String(lid)
                if lid_full:
                    tokens.add(lid_full.lower())

                lid_normalized = normalize_jid_identity(lid_full)
                if lid_normalized:
                    tokens.add(lid_normalized.lower())

                lid_local = extract_local_user_id(lid_full)
                if lid_local:
                    tokens.add(lid_local.lower())
        except AttributeError as error:
            # Older neonize builds expose no LID field; phone-JID tokens still
            # cover mention detection on those.
            logger.debug("WhatsApp LID unavailable for mention matching: %s", error)

        return tokens

    async def to_unified_message(self, event_msg: MessageEventType) -> UnifiedMessage:
        source = event_msg.Info.MessageSource
        chat_jid = source.Chat
        raw_chat_id = Jid2String(chat_jid)
        chat_id = normalize_jid_identity(raw_chat_id) or raw_chat_id
        chat_type = "GROUP" if (chat_jid.Server == "g.us" or bool(source.IsGroup)) else "PRIVATE"

        await self._ensure_persisted_identities_loaded()
        bot_pair = self._record_bot_identity(chat_id=chat_id)

        chat_title = None
        if chat_type == "GROUP":
            cache = getattr(self, "_group_title_cache", None)
            if cache is not None and chat_id in cache and self._participants().is_group_indexed(chat_id):
                chat_title = cache[chat_id]
                cache.move_to_end(chat_id)
            else:
                fetched_title = await self._ensure_group_participants(chat_jid, chat_id)
                chat_title = fetched_title or (cache.get(chat_id) if cache is not None else None)

        chat = UnifiedChat(
            id=chat_id,
            title=chat_title,
            type=chat_type,
        )

        raw_sender_jid = Jid2String(source.Sender) if source.Sender.ListFields() else None
        raw_alt_jid = Jid2String(source.SenderAlt) if source.SenderAlt.ListFields() else None
        if source.IsFromMe and self.client.me and self.client.me.JID.ListFields():
            me_pn = Jid2String(self.client.me.JID)
            raw_alt_jid = raw_alt_jid or me_pn

        push_name = event_msg.Info.Pushname or None
        sender_contact = self._participants().record(
            chat_id=chat_id,
            routing_jid=raw_sender_jid,
            alt_jid=raw_alt_jid,
            display_name=push_name,
            is_self=bool(source.IsFromMe),
        )
        # If an incoming LID has no PN in memory yet, check SQLite so newly linked CLI mappings apply live.
        if sender_contact is not None and sender_contact.pn_jid is None and sender_contact.lid_jid:
            try:
                resolved = await asyncio.to_thread(resolve_identity, "whatsapp", sender_contact.lid_jid)
            except Exception as error:
                logger.debug("WhatsApp persisted identity lookup failed: %s", error)
                resolved = ""
            if resolved.endswith("@s.whatsapp.net"):
                sender_contact = self._participants().record(
                    chat_id=chat_id,
                    routing_jid=raw_sender_jid,
                    pn_jid=resolved,
                    lid_jid=sender_contact.lid_jid,
                    display_name=push_name,
                    is_self=bool(source.IsFromMe),
                )
        pairs_to_persist: list[tuple[str | None, str | None]] = [bot_pair]
        if sender_contact is not None and sender_contact.lid_jid and sender_contact.pn_jid:
            pairs_to_persist.append((sender_contact.lid_jid, sender_contact.pn_jid))
        await self._persist_identity_pairs_async(pairs_to_persist)

        if sender_contact is not None:
            from_user = sender_contact.to_unified_user(fallback_jid=raw_alt_jid or raw_sender_jid or "")
            from_user.is_self = bool(source.IsFromMe)
        else:
            sender_jid = source.SenderAlt if source.SenderAlt.ListFields() else source.Sender
            if source.IsFromMe and self.client.me and self.client.me.JID.ListFields():
                sender_jid = self.client.me.JID
            sender_id = jid_to_user_id(sender_jid)
            sender_username = jid_to_username(sender_jid)
            sender_name = push_name or sender_username or sender_id
            from_user = UnifiedUser(
                id=sender_id,
                username=sender_username,
                first_name=sender_name,
                is_self=bool(source.IsFromMe),
            )

        body = unwrap_message(event_msg.Message)
        text, caption = extract_text_and_caption(body)
        context_info = extract_context_info(body)

        entities = []
        caption_entities = []
        mentioned = False

        if context_info:
            raw_mentioned = list(context_info.mentionedJID)
            if raw_mentioned and chat_type == "GROUP":
                if any(self._participants().lookup(jid, chat_id=chat_id) is None for jid in raw_mentioned):
                    await self._ensure_group_participants(chat_jid, chat_id, force=True)

            def _resolve(jid: str) -> UnifiedUser | None:
                return self._resolve_participant_user(jid, chat_id=chat_id)

            if text:
                text, entities = resolve_mentions_and_text(context_info, text, resolve_user=_resolve)
            elif caption:
                caption, caption_entities = resolve_mentions_and_text(
                    context_info, caption, resolve_user=_resolve
                )
            else:
                _, entities = resolve_mentions_and_text(context_info, "", resolve_user=_resolve)

            if raw_mentioned:
                bot_tokens = self._collect_bot_identity_tokens()
                mention_tokens = collect_mentioned_identity_tokens(raw_mentioned)
                if (bot_tokens & mention_tokens) or any(
                    ent.user and ent.user.is_self for ent in entities + caption_entities
                ):
                    mentioned = True
                logger.debug(
                    "WhatsApp mentions resolved — chat=%s raw=%s resolved=%s bot_mentioned=%s",
                    chat_id,
                    raw_mentioned,
                    [
                        f"{ent.user.first_name}[{ent.user.id}]"
                        for ent in entities + caption_entities
                        if ent.user is not None
                    ],
                    mentioned,
                    extra={
                        "event_name": "whatsapp.mentions_resolved",
                        "event_fields": {
                            "raw_count": len(raw_mentioned),
                            "bot_mentioned": mentioned,
                        },
                    },
                )

        source_text = text or caption or ""
        if not mentioned and source_text and getattr(self, "client", None) and self.client.me:
            bot_tokens = self._collect_bot_identity_tokens()
            if contains_bot_text_mention(source_text, bot_tokens):
                mentioned = True

        unified_msg = UnifiedMessage(
            platform=self.platform_name,
            id=event_msg.Info.ID,
            chat=chat,
            from_user=from_user,
            text=text,
            caption=caption,
            date=normalize_message_timestamp(event_msg.Info.Timestamp),
            entities=entities,
            caption_entities=caption_entities,
            mentioned=mentioned,
            native_msg=event_msg,
        )

        apply_media(unified_msg, body)

        if context_info and context_info.stanzaID:
            unified_msg.reply_to_message_id = str(context_info.stanzaID)

            cached_parent = self._get_cached_unified_message(chat.id, unified_msg.reply_to_message_id)
            if cached_parent:
                unified_msg.reply_to_message = cached_parent
            else:
                unified_msg.reply_to_message = self._build_quoted_message(context_info, chat)

        return unified_msg

    async def get_bot_user(self) -> UnifiedUser:
        if self._bot_user_cache:
            return self._bot_user_cache

        me = self.client.me
        if me and me.JID.ListFields():
            user_id = jid_to_user_id(me.JID)
            username = jid_to_username(me.JID)
            first_name = me.PushName or username or user_id
            self._bot_user_cache = UnifiedUser(
                id=user_id,
                username=username,
                first_name=first_name,
                is_self=True,
            )
            return self._bot_user_cache

        # The WhatsApp session may still be initializing; return a safe fallback.
        return UnifiedUser(id="self", username="self", first_name="ShinAI", is_self=True)

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        await self._ensure_persisted_identities_loaded()
        self._connect_task = asyncio.create_task(
            asyncio.to_thread(self.client.connect),
            name="shinai-whatsapp-connection",
        )
        await asyncio.sleep(0.1)

        if self._connect_task.done() and self._connect_task.exception():
            raise self._connect_task.exception()

        logger.info("WhatsApp Platform connect task started (session=%s).", self._session_name)

    async def stop(self) -> None:
        # Stop accepting callbacks before tearing down the native client.
        self._loop = None

        try:
            # Neonize's connect() is a blocking call which returns only after
            # stop() cancels its Go context. disconnect() merely closes the
            # websocket and leaves that worker alive.
            stopper = getattr(self.client, "stop", None) or self.client.disconnect
            await self._run_sync(stopper)
        except Exception as e:
            logger.error("Error while stopping WhatsApp client: %s", e)

        await self._media_downloads.close()

        if self._connect_task is not None:
            results = await asyncio.gather(self._connect_task, return_exceptions=True)
            if results and isinstance(results[0], Exception):
                logger.debug("WhatsApp connection task ended with: %s", results[0])
            self._connect_task = None

        with self._lock():
            self._raw_message_cache.clear()
            self._unified_message_cache.clear()
            self._group_title_cache.clear()
            self._group_info_store().clear()
        tasks = list(self._group_info_tasks().values())
        self._group_info_tasks().clear()
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._participants().clear()
        with self._lock():
            self._persisted_links().clear()
            self._identity_links_hydrated = False
        self._bot_user_cache = None

        logger.info("WhatsApp Platform stopped.")

    async def _cache_outgoing_message(self, chat_jid: JIDType, send_response: SendResponseType) -> None:
        if not send_response.ID:
            return

        outgoing = MessageEvent()
        outgoing.Info.ID = send_response.ID
        outgoing.Info.Timestamp = int(send_response.Timestamp or 0)
        outgoing.Info.MessageSource.Chat.CopyFrom(chat_jid)
        outgoing.Info.MessageSource.IsFromMe = True
        outgoing.Info.MessageSource.IsGroup = chat_jid.Server == "g.us"

        if self.client.me and self.client.me.JID.ListFields():
            outgoing.Info.MessageSource.Sender.CopyFrom(self.client.me.JID)
            outgoing.Info.Pushname = self.client.me.PushName

        if send_response.Message.ListFields():
            outgoing.Message.CopyFrom(send_response.Message)

        unified = await self.to_unified_message(outgoing)
        self._cache_message(unified, outgoing)

    async def _prepare_outgoing_mentions(self, chat_jid: JIDType, text: str) -> tuple[str, list[str]]:
        if not text or "@" not in text:
            return text, []
        raw_chat_id = Jid2String(chat_jid)
        chat_id = normalize_jid_identity(raw_chat_id) or raw_chat_id
        if chat_jid.Server == "g.us" and not self._participants().is_group_indexed(chat_id):
            await self._ensure_group_participants(chat_jid, chat_id)
        formatted_text, mentioned_jids = prepare_outgoing_mentions(
            text,
            chat_id=chat_id,
            directory=self._participants(),
        )
        if mentioned_jids:
            logger.info(
                "WhatsApp outgoing mentions prepared — chat=%s mode=%s count=%d jids=%s",
                chat_id,
                self._participants().get_chat_mode(chat_id) or "default",
                len(mentioned_jids),
                mentioned_jids,
                extra={
                    "event_name": "whatsapp.mentions_outgoing",
                    "event_fields": {
                        "chat_id": chat_id,
                        "group_mode": self._participants().get_chat_mode(chat_id),
                        "mention_count": len(mentioned_jids),
                    },
                },
            )
        return formatted_text, mentioned_jids

    async def _send_quoted_message(self, raw_quoted: MessageEventType, text: str) -> int | str:
        source = raw_quoted.Info.MessageSource
        sender_jid = source.Sender
        if not sender_jid.ListFields() and source.SenderAlt.ListFields():
            sender_jid = source.SenderAlt

        participant = normalize_jid_identity(Jid2String(sender_jid))
        if not raw_quoted.Info.ID or not participant or not raw_quoted.Message.ListFields():
            raise ValueError("WhatsApp quoted message is missing its ID, sender, or payload")

        formatted_text, mentioned_jids = await self._prepare_outgoing_mentions(source.Chat, text)
        outgoing = WaMessage()
        outgoing.extendedTextMessage.text = formatted_text
        context = outgoing.extendedTextMessage.contextInfo
        context.stanzaID = raw_quoted.Info.ID
        context.participant = participant
        context.quotedMessage.CopyFrom(raw_quoted.Message)
        if mentioned_jids:
            context.mentionedJID.extend(mentioned_jids)

        # Preserve the exact event addressing. In particular, do not replace
        # an incoming LID sender with SenderAlt: WhatsApp validates the quote
        # against the routing identity used by the original stanza.
        response = await self._run_sync(self.client.send_message, source.Chat, outgoing)
        await self._cache_outgoing_message(source.Chat, response)
        return response.ID

    async def reply_to_message(self, message: UnifiedMessage, text: str) -> int | str:
        raw_quoted = message.native_msg
        if raw_quoted and hasattr(raw_quoted, "Info") and hasattr(raw_quoted, "Message"):
            return await self._send_quoted_message(raw_quoted, text)
        return await self.send_message(message.chat.id, text, message.id)

    async def send_message(
        self, chat_id: int | str, text: str, reply_to_message_id: int | str | None = None
    ) -> int | str:
        sent_id, _ = await self.send_message_with_target(chat_id, text, reply_to_message_id)
        return sent_id

    async def send_message_with_target(
        self, chat_id: int | str, text: str, reply_to_message_id: int | str | None = None
    ) -> tuple[int | str, int | str | None]:
        chat_jid = self._chat_id_to_jid(chat_id)
        raw_quoted = (
            self.get_cached_raw_message(chat_id, str(reply_to_message_id)) if reply_to_message_id else None
        )

        if raw_quoted:
            sent_id = await self._send_quoted_message(raw_quoted, text)
            return sent_id, reply_to_message_id

        formatted_text, mentioned_jids = await self._prepare_outgoing_mentions(chat_jid, text)
        if mentioned_jids:
            outgoing = WaMessage()
            outgoing.extendedTextMessage.text = formatted_text
            outgoing.extendedTextMessage.contextInfo.mentionedJID.extend(mentioned_jids)
            response = await self._run_sync(self.client.send_message, chat_jid, outgoing)
        else:
            response = await self._run_sync(self.client.send_message, chat_jid, formatted_text)
        await self._cache_outgoing_message(chat_jid, response)
        return response.ID, None

    def _resolve_sticker_source(self, sticker_id: str) -> str | None:
        """
        Resolve WhatsApp sticker source from AI sticker ID.

        Accepted formats:
        - `sticker:wa:https://...`
        - `sticker:wa:/absolute/or/relative/path.webp`
        - `sticker:https://...` (without wa: prefix)
        - `sticker:/absolute/or/relative/path.webp` (without wa: prefix)
        - A Telegram sticker ID that is mapped in WHATSAPP_STICKERS
        """
        raw = (sticker_id or "").strip()
        if not raw:
            return None

        source = raw[3:].strip() if raw.lower().startswith("wa:") else raw
        if not source:
            return None

        if source.startswith(("http://", "https://")):
            return source

        local_path = Path(source).expanduser()
        if local_path.is_file():
            return str(local_path)

        # Created on demand rather than at import: importing an adapter should
        # not touch the filesystem.
        WHATSAPP_STICKERS_DIR.mkdir(parents=True, exist_ok=True)
        data_dir_path = WHATSAPP_STICKERS_DIR / source
        if data_dir_path.is_file():
            return str(data_dir_path)

        return None

    async def send_sticker(
        self, chat_id: int | str, sticker_id: str, reply_to_message_id: int | str | None = None
    ) -> int | str:
        chat_jid = self._chat_id_to_jid(chat_id)
        sticker_source = self._resolve_sticker_source(sticker_id)

        if not sticker_source:
            logger.warning(
                "Invalid WhatsApp sticker source '%s'. Use sticker:wa:<https-url-or-local-path>.",
                sticker_id,
            )
            return 0

        raw_quoted = (
            self.get_cached_raw_message(Jid2String(chat_jid), str(reply_to_message_id))
            if reply_to_message_id
            else None
        )

        try:
            if raw_quoted:
                response = await self._run_sync(
                    self.client.send_sticker, chat_jid, sticker_source, raw_quoted, passthrough=True
                )
            else:
                response = await self._run_sync(
                    self.client.send_sticker, chat_jid, sticker_source, passthrough=True
                )
        except Exception as e:
            logger.warning("Passthrough sticker failed (%s), retrying with conversion...", e)
            if raw_quoted:
                response = await self._run_sync(
                    self.client.send_sticker, chat_jid, sticker_source, raw_quoted, passthrough=False
                )
            else:
                response = await self._run_sync(
                    self.client.send_sticker, chat_jid, sticker_source, passthrough=False
                )

        await self._cache_outgoing_message(chat_jid, response)
        return response.ID

    async def react(self, chat_id: int | str, message_id: int | str, reaction: str) -> None:
        chat_jid = self._chat_id_to_jid(chat_id)
        raw_target = self.get_cached_raw_message(Jid2String(chat_jid), message_id)
        if not raw_target:
            # Best effort: try resolving the message first so we can populate cache.
            await self.get_message(chat_id, message_id)
            raw_target = self.get_cached_raw_message(Jid2String(chat_jid), message_id)
            if not raw_target:
                logger.warning(
                    "Cannot react on WhatsApp: missing cached target message %s in chat %s",
                    message_id,
                    chat_id,
                )
                return

        sender_jid = raw_target.Info.MessageSource.Sender
        reaction_message = await self._run_sync(
            self.client.build_reaction,
            chat_jid,
            sender_jid,
            str(message_id),
            reaction,
        )
        await self._run_sync(self.client.send_message, chat_jid, reaction_message)

    async def send_chat_action(self, chat_id: int | str, action: str) -> None:
        chat_jid = self._chat_id_to_jid(chat_id)
        normalized = action.lower()

        if normalized == "typing":
            await self._run_sync(
                self.client.send_chat_presence,
                chat_jid,
                ChatPresence.CHAT_PRESENCE_COMPOSING,
                ChatPresenceMedia.CHAT_PRESENCE_MEDIA_TEXT,
            )
        elif normalized in {"cancel", "stop", "paused"}:
            await self._run_sync(
                self.client.send_chat_presence,
                chat_jid,
                ChatPresence.CHAT_PRESENCE_PAUSED,
                ChatPresenceMedia.CHAT_PRESENCE_MEDIA_TEXT,
            )

    async def download_media(self, media: UnifiedMedia, *, max_bytes: int) -> bytes:
        # Neonize buffers the entire download and cannot stream it into a capped reader.
        if media.size_bytes is None or not 0 < media.size_bytes <= max_bytes:
            logger.warning(
                "WhatsApp media download skipped — id=%s type=%s size_bytes=%s max_bytes=%d",
                media.id,
                media.type,
                media.size_bytes,
                max_bytes,
            )
            return b""
        payload = media.native_obj
        wa_message = None

        if isinstance(payload, dict):
            wa_message = payload.get("wa_message")
        elif isinstance(payload, WaMessage):
            wa_message = payload

        if wa_message is None:
            return b""

        async def download(commit):
            commit()
            data = await self._run_sync(self.client.download_any, wa_message)
            return data if data and len(data) <= max_bytes else b""

        return await self._media_downloads.run(download)

    async def get_message(self, chat_id: int | str, message_id: int | str) -> UnifiedMessage | None:
        cached = self._get_cached_unified_message(chat_id, message_id)
        if cached:
            return cached

        raw_descriptor = await load_chat_media_descriptor_async(
            self.platform_name,
            chat_id,
            str(message_id),
            coordination_scope=self.coordination_scope,
        )
        if raw_descriptor is not None:
            restored = deserialize_media_descriptor(
                raw_descriptor,
                chat_id=normalize_jid_identity(str(chat_id)) or str(chat_id),
                msg_id=str(message_id),
            )
            if restored is not None:
                self._cache_unified_message(restored, overwrite=False)
                return restored

        # Best effort fallback for clients exposing message retrieval APIs.
        chat_jid = self._chat_id_to_jid(chat_id)
        for method_name in ("get_message", "get_messages", "get_message_by_id"):
            fetch_fn = getattr(self.client, method_name, None)
            if not callable(fetch_fn):
                continue

            try:
                if method_name == "get_messages":
                    fetched = await self._run_sync(fetch_fn, chat_jid, [str(message_id)])
                else:
                    fetched = await self._run_sync(fetch_fn, chat_jid, str(message_id))

                if isinstance(fetched, (list, tuple)):
                    fetched = fetched[0] if fetched else None

                if fetched and hasattr(fetched, "Info") and hasattr(fetched, "Message"):
                    return await self.ingest_event_message(fetched)
            except Exception:
                continue

        return None

    async def get_recent_messages_before(
        self, message: UnifiedMessage, *, limit: int = 100
    ) -> list[UnifiedMessage]:
        """Return recent in-memory cached or history-synced messages for this WhatsApp chat."""
        target_chat = str(message.chat.id)
        target_id = str(message.id)
        count = max(1, limit)
        with self._cache_lock:
            cached = [
                unified
                for (cached_chat, cached_id), unified in self._unified_message_cache.items()
                if cached_id != target_id and is_same_chat_identity(cached_chat, target_chat)
            ]
        if message.date > 0:
            earlier = [item for item in cached if item.date <= 0 or item.date <= message.date]
        else:
            earlier = cached
        earlier.sort(key=lambda item: item.date)
        return earlier[-count:]

    async def get_recent_media_before(self, message: UnifiedMessage) -> list[UnifiedMessage]:
        recent = await self.get_recent_messages_before(message, limit=30)
        matches = [
            target
            for target in recent
            if target.photo
            or target.sticker
            or target.voice
            or target.audio
            or is_inline_image(target.document)
        ]
        return list(reversed(matches))

    async def get_user_by_username(self, username: str) -> UnifiedUser | None:
        # WhatsApp doesn't expose a public @username. We interpret this as phone number.
        clean = username.strip().lstrip("@").removesuffix("@s.whatsapp.net").removeprefix("+")
        if not clean.isascii() or not clean.isdecimal():
            return None

        jid = build_jid(clean, "s.whatsapp.net")
        try:
            infos = await self._run_sync(self.client.get_user_info, jid)
            if infos:
                info = infos[0]
                first_name = clean
                if info.UserInfo.Status:
                    first_name = info.UserInfo.Status
                return UnifiedUser(
                    id=clean,
                    username=clean,
                    first_name=first_name,
                    is_self=False,
                )
        except Exception:
            return None

        return None

    @staticmethod
    def _resolve_status_from_group_info(group_info: Any, user_id: int | str) -> str:
        target = normalize_jid_identity(str(user_id))
        if not target or group_info is None:
            return "Unknown"
        for participant in getattr(group_info, "Participants", ()) or ():
            aliases = (participant.JID, participant.LID, participant.PhoneNumber)
            candidate_ids = {
                jid_to_user_id(jid) if "@" in target else jid.User for jid in aliases if jid.User
            }
            if target in candidate_ids:
                if participant.IsSuperAdmin:
                    return "OWNER"
                if participant.IsAdmin:
                    return "ADMINISTRATOR"
                return "MEMBER"
        return "Unknown"

    async def get_chat_member_status(self, chat_id: int | str, user_id: int | str) -> str:
        # Action handlers use this check for live authorization, bypassing caches.
        chat_jid = self._chat_id_to_jid(chat_id)
        if chat_jid.Server != "g.us":
            return "MEMBER"
        key = normalize_jid_identity(Jid2String(chat_jid)) or str(chat_id)
        info = await self._fetch_group_info(chat_jid, key, force=True)
        if info is None:
            raise RuntimeError("WhatsApp group roles are unavailable")
        return self._resolve_status_from_group_info(info, user_id)

    async def ban_chat_member(self, chat_id: int | str, user_id: int | str) -> None:
        chat_jid = self._chat_id_to_jid(chat_id)
        user_jid = self._user_id_to_jid(user_id)
        await self._run_sync(
            self.client.update_group_participants,
            chat_jid,
            [user_jid],
            ParticipantChange.REMOVE,
        )
        self._invalidate_group_info(normalize_jid_identity(Jid2String(chat_jid)) or str(chat_id))

    async def kick_chat_member(self, chat_id: int | str, user_id: int | str) -> None:
        await self.ban_chat_member(chat_id, user_id)

    async def unban_chat_member(self, chat_id: int | str, user_id: int | str) -> None:
        chat_jid = self._chat_id_to_jid(chat_id)
        user_jid = self._user_id_to_jid(user_id)
        await self._run_sync(
            self.client.update_group_participants,
            chat_jid,
            [user_jid],
            ParticipantChange.ADD,
        )
        self._invalidate_group_info(normalize_jid_identity(Jid2String(chat_jid)) or str(chat_id))

    async def restrict_chat_member(
        self, chat_id: int | str, user_id: int | str, can_send_messages: bool
    ) -> None:
        raise NotImplementedError("WhatsApp adapter does not support per-user mute/unmute.")

    @property
    def supported_group_actions(self) -> frozenset[str]:
        return frozenset({"rename_group"})

    async def set_chat_title(self, chat_id: int | str, title: str) -> None:
        chat_jid = self._chat_id_to_jid(chat_id)
        if chat_jid.Server != "g.us":
            raise ValueError("WhatsApp titles can only be set on groups.")
        error = await self._run_sync(self.client.set_group_name, chat_jid, title)
        if error:
            raise RuntimeError(error)
        key = normalize_jid_identity(Jid2String(chat_jid))
        self._group_title_cache[key] = title
        self._group_title_cache.move_to_end(key)
        self._invalidate_group_info(key)
        self._trim_cache_if_needed()

    async def create_chat_invite_link(self, chat_id: int | str) -> str:
        chat_jid = self._chat_id_to_jid(chat_id)
        if chat_jid.Server != "g.us":
            return ""
        return await self._run_sync(self.client.get_group_invite_link, chat_jid, False)
