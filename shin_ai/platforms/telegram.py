import re
from contextlib import aclosing

import httpx
from pyrogram import Client, enums
from pyrogram.types import ChatPermissions, Message

from shin_ai.core.response_policy import unwrap_backticked_mentions
from shin_ai.platforms.base import (
    HistoryFetchResult,
    HistoryLookupError,
    PlatformAdapter,
    collect_media_bytes,
)
from shin_ai.platforms.models import (
    UnifiedChat,
    UnifiedMedia,
    UnifiedMessage,
    UnifiedMessageEntity,
    UnifiedUser,
    is_inline_image,
)
from shin_ai.settings import get_settings
from shin_ai.utils.chat_identity import normalize_thread_id
from shin_ai.utils.logger_config import logger

_TELEGRAM_MAX_GET_MESSAGES_IDS = 200
# Native Telegram placeholder/system accounts: invalid 0, Telegram service (777000),
# Channel_Bot (136817688), and GroupAnonymousBot (1087968824).
_TELEGRAM_ANONYMOUS_USER_IDS = frozenset({0, 777000, 136817688, 1087968824})


def _is_anonymous_telegram_user_id(user_id: int | str | None) -> bool:
    if user_id is None or isinstance(user_id, bool):
        return True
    if isinstance(user_id, int):
        return user_id <= 0 or user_id in _TELEGRAM_ANONYMOUS_USER_IDS
    raw = str(user_id).strip()
    if not raw:
        return True
    try:
        numeric_id = int(raw)
    except ValueError:
        return raw.startswith("-")
    return numeric_id <= 0 or numeric_id in _TELEGRAM_ANONYMOUS_USER_IDS


def _slice_utf16(text: str, offset: int, length: int) -> str:
    if not text or offset < 0 or length <= 0:
        return ""
    encoded = text.encode("utf-16-le")
    chunk = encoded[offset * 2 : (offset + length) * 2]
    return chunk.decode("utf-16-le", errors="ignore")


class TelegramPlatform(PlatformAdapter):
    def __init__(self, client: Client):
        self.client = client
        self._bot_user = None

    @property
    def platform_name(self) -> str:
        return "telegram"

    @property
    def supports_stickers(self) -> bool:
        return True

    @property
    def coordination_scope(self) -> str:
        return (
            f"telegram:{self.credential_fingerprint(get_settings().platform.telegram_bot_token or 'default')}"
        )

    async def get_bot_user(self) -> UnifiedUser:
        if self._bot_user:
            return self._bot_user
        me = await self.client.get_me()
        self._bot_user = UnifiedUser(
            id=me.id, username=me.username, first_name=me.first_name or "", is_self=True
        )
        return self._bot_user

    async def start(self) -> None:
        logger.info("Starting Telegram client...")
        await self.client.start()

        me = await self.client.get_me()
        self._bot_user = UnifiedUser(
            id=me.id,
            username=me.username,
            first_name=me.first_name or "",
            is_self=True,
        )

        if not getattr(me, "is_bot", False):
            raise RuntimeError(
                "Telegram session is authenticated as a user account, not a bot. "
                "Delete shin_ai_bot.session and restart to re-authenticate with the configured bot token."
            )

        expected_bot_id = None
        bot_token = get_settings().platform.telegram_bot_token
        token = (bot_token or "").strip()
        if ":" in token:
            token_prefix = token.split(":", 1)[0]
            if token_prefix.isdigit():
                expected_bot_id = int(token_prefix)

        if expected_bot_id is not None and me.id != expected_bot_id:
            raise RuntimeError(
                "Telegram session does not match the configured bot token "
                f"(expected bot id {expected_bot_id}, got {me.id}). "
                "Delete shin_ai_bot.session and restart."
            )

        # Ensure polling works even if a webhook was previously configured.
        try:
            if hasattr(self.client, "delete_webhook"):
                await self.client.delete_webhook(drop_pending_updates=False)
                logger.info("Telegram webhook cleared for long polling (pyrogram API).")
            elif bot_token:
                async with httpx.AsyncClient(timeout=10.0) as client:
                    resp = await client.post(
                        f"https://api.telegram.org/bot{bot_token}/deleteWebhook",
                        data={"drop_pending_updates": "false"},
                    )
                if resp.is_success:
                    logger.info("Telegram webhook cleared for long polling (Bot API fallback).")
                else:
                    logger.warning("Telegram Bot API deleteWebhook failed: HTTP %s", resp.status_code)
            else:
                logger.warning("Skipping webhook clear because the Telegram bot token is empty.")
        except Exception as e:
            logger.warning("Unable to clear Telegram webhook: %s", e)

        logger.info("Telegram Platform started as @%s (%s).", me.username or "unknown", me.id)

    async def stop(self) -> None:
        await self.client.stop()
        logger.info("Telegram Platform stopped.")

    async def send_message(
        self, chat_id: int | str, text: str, reply_to_message_id: int | str | None = None
    ) -> int | str:
        text = unwrap_backticked_mentions(text)
        if reply_to_message_id:
            msg = await self.client.send_message(
                int(chat_id), text, reply_to_message_id=int(reply_to_message_id)
            )
        else:
            msg = await self.client.send_message(int(chat_id), text)
        return msg.id

    async def send_thread_message(
        self, chat_id: int | str, thread_id: int | str, text: str, reply_to_message_id: int | str | None
    ) -> int | str:
        text = unwrap_backticked_mentions(text)
        sent = await self.client.send_message(
            int(chat_id),
            text,
            message_thread_id=int(thread_id),
            reply_to_message_id=int(reply_to_message_id) if reply_to_message_id else None,
        )
        return sent.id

    async def send_sticker(
        self, chat_id: int | str, sticker_id: str, reply_to_message_id: int | str | None = None
    ) -> int | str:
        if reply_to_message_id:
            msg = await self.client.send_sticker(
                int(chat_id), sticker_id, reply_to_message_id=int(reply_to_message_id)
            )
        else:
            msg = await self.client.send_sticker(int(chat_id), sticker_id)
        return msg.id

    async def react(self, chat_id: int | str, message_id: int | str, reaction: str) -> None:
        try:
            await self.client.send_reaction(
                chat_id=int(chat_id),
                message_id=int(message_id),
                emoji=reaction,
            )
        except AttributeError:
            # Using msg.react directly if possible on the native msg
            msg = await self.client.get_messages(int(chat_id), int(message_id))
            if msg:
                await msg.react(reaction)

    async def send_chat_action(self, chat_id: int | str, action: str) -> None:
        tg_action = getattr(enums.ChatAction, action.upper(), None)
        if tg_action:
            await self.client.send_chat_action(int(chat_id), tg_action)

    async def download_media(self, media: UnifiedMedia, *, max_bytes: int) -> bytes:
        if not media.native_obj or (media.size_bytes is not None and media.size_bytes > max_bytes):
            return b""
        # Read at most one chunk beyond the cap to distinguish a full file from a prefix.
        chunk_limit = max_bytes // (1024 * 1024) + 1
        async with aclosing(self.client.stream_media(media.native_obj, limit=chunk_limit)) as chunks:
            return await collect_media_bytes(chunks, max_bytes)

    async def get_message(self, chat_id: int | str, message_id: int | str) -> UnifiedMessage | None:
        try:
            expected_chat_id = int(chat_id)
            msg = await self.client.get_messages(expected_chat_id, int(message_id))
            if (
                msg
                and not getattr(msg, "empty", False)
                and getattr(msg, "chat", None) is not None
                and getattr(msg.chat, "id", None) == expected_chat_id
            ):
                return self.to_unified_message(msg)
        except Exception as e:
            logger.error("Error getting message on Telegram: %s", e)
        return None

    async def fetch_interaction_history(
        self, message: UnifiedMessage, *, limit: int = 100
    ) -> HistoryFetchResult:
        """Fetch up to `limit` preceding IDs on demand, filtering by topic and tracking deletions."""
        if str(message.chat.type).upper() not in {"SUPERGROUP", "GROUP", "PRIVATE", "FORUM"}:
            return HistoryFetchResult([])
        try:
            chat_id = int(message.chat.id)
            before_id = int(message.id)
        except (TypeError, ValueError):
            return HistoryFetchResult([])
        count = max(1, min(limit, _TELEGRAM_MAX_GET_MESSAGES_IDS))
        ids = list(range(before_id - 1, max(0, before_id - 1 - count), -1))
        if not ids:
            return HistoryFetchResult([])
        try:
            raw_messages = await self.client.get_messages(chat_id, ids, replies=0)
        except Exception as error:
            logger.warning("Telegram recent history lookup failed (%s)", type(error).__name__)
            raise HistoryLookupError(f"Telegram recent history lookup failed: {error}") from error
        if raw_messages is None:
            return HistoryFetchResult([])
        messages = raw_messages if isinstance(raw_messages, (list, tuple)) else [raw_messages]
        id_set = set(ids)
        target_thread = normalize_thread_id(message.chat.thread_id)
        unified: list[UnifiedMessage] = []
        found_ids: set[int] = set()
        explicit_empty_ids: set[int] = set()
        for native in messages:
            if not native:
                continue
            native_id = getattr(native, "id", None)
            if not isinstance(native_id, int) or isinstance(native_id, bool) or native_id not in id_set:
                continue
            native_chat = getattr(native, "chat", None)
            if getattr(native, "empty", False):
                if native_chat is not None:
                    native_chat_id = getattr(native_chat, "id", None)
                    if native_chat_id is not None and native_chat_id != chat_id:
                        continue
                raw_stub_thread = getattr(native, "message_thread_id", None)
                if raw_stub_thread is None:
                    stub_topic = getattr(native, "topic", None)
                    raw_stub_thread = getattr(stub_topic, "id", None) if stub_topic is not None else None
                if raw_stub_thread is not None and not isinstance(raw_stub_thread, bool):
                    if normalize_thread_id(raw_stub_thread) != target_thread:
                        continue
                explicit_empty_ids.add(native_id)
                continue
            if native_chat is None or getattr(native_chat, "id", None) != chat_id:
                continue
            item = self.to_unified_message(native)
            if normalize_thread_id(item.chat.thread_id) != target_thread:
                continue
            found_ids.add(int(item.id))
            unified.append(item)

        # Prune only explicit matching empty/tombstone IDs; never infer deletion from absence.
        deleted_ids: list[int] = sorted(explicit_empty_ids - found_ids)

        unified.sort(key=lambda target: int(target.id))
        logger.info(
            "Telegram recent history lookup — checked=%d found=%d",
            len(ids),
            len(unified),
            extra={
                "event_name": "telegram.history_lookup",
                "event_fields": {"checked": len(ids), "found": len(unified)},
            },
        )
        return HistoryFetchResult(unified, deleted_ids=tuple(deleted_ids))

    async def get_recent_messages_before(
        self, message: UnifiedMessage, *, limit: int = 100
    ) -> list[UnifiedMessage]:
        result = await self.fetch_interaction_history(message, limit=limit)
        return result.messages

    async def get_recent_media_before(self, message: UnifiedMessage) -> list[UnifiedMessage]:
        try:
            recent = await self.get_recent_messages_before(message, limit=30)
        except HistoryLookupError:
            return []
        matches = [
            target
            for target in recent
            if target.photo
            or target.sticker
            or target.voice
            or target.audio
            or is_inline_image(target.document)
        ]
        logger.info(
            "Telegram recent media lookup — checked=%d attachments=%d",
            len(recent),
            len(matches),
            extra={
                "event_name": "media.history_lookup",
                "event_fields": {"checked": len(recent), "attachments": len(matches)},
            },
        )
        return sorted(matches, key=lambda target: int(target.id), reverse=True)

    async def get_user_by_username(self, username: str) -> UnifiedUser | None:
        try:
            user = await self.client.get_users(username)
            if user:
                return UnifiedUser(
                    id=user.id,
                    username=user.username,
                    first_name=user.first_name or "",
                    is_self=user.is_self,
                    is_anonymous=_is_anonymous_telegram_user_id(user.id),
                )
        except Exception:
            return None
        return None

    async def get_chat_member_status(self, chat_id: int | str, user_id: int | str) -> str:
        try:
            mem = await self.client.get_chat_member(int(chat_id), int(user_id))
            return str(mem.status).replace("ChatMemberStatus.", "")
        except Exception:
            return "Unknown"

    async def ban_chat_member(self, chat_id: int | str, user_id: int | str) -> None:
        await self.client.ban_chat_member(int(chat_id), int(user_id))

    async def kick_chat_member(self, chat_id: int | str, user_id: int | str) -> None:
        # Telegram has no native kick - ban then immediately unban
        await self.client.ban_chat_member(int(chat_id), int(user_id))
        await self.client.unban_chat_member(int(chat_id), int(user_id))

    async def unban_chat_member(self, chat_id: int | str, user_id: int | str) -> None:
        await self.client.unban_chat_member(int(chat_id), int(user_id))

    async def restrict_chat_member(
        self, chat_id: int | str, user_id: int | str, can_send_messages: bool
    ) -> None:
        if can_send_messages:
            permissions = ChatPermissions(
                can_send_messages=True,
                can_send_media_messages=True,
                can_add_web_page_previews=True,
            )
        else:
            permissions = ChatPermissions()
        await self.client.restrict_chat_member(int(chat_id), int(user_id), permissions)

    @property
    def supported_group_actions(self) -> frozenset[str]:
        return frozenset({"pin_group_message", "unpin_group_message", "rename_group"})

    async def set_message_pinned(self, chat_id: int | str, message_id: int | str, *, pinned: bool) -> None:
        if pinned:
            result = await self.client.pin_chat_message(
                int(chat_id), int(message_id), disable_notification=True
            )
        else:
            result = await self.client.unpin_chat_message(int(chat_id), int(message_id))
        if not result:
            raise RuntimeError("Telegram did not confirm the pin change.")

    async def set_chat_title(self, chat_id: int | str, title: str) -> None:
        if not await self.client.set_chat_title(int(chat_id), title):
            raise RuntimeError("Telegram did not confirm the title change.")

    async def create_chat_invite_link(self, chat_id: int | str) -> str:
        link = await self.client.create_chat_invite_link(int(chat_id), member_limit=1)
        return link.invite_link

    def to_unified_message(self, msg: Message) -> UnifiedMessage:
        raw_chat_type = str(msg.chat.type).replace("ChatType.", "").upper()
        is_forum_chat = raw_chat_type == "FORUM" or bool(getattr(msg.chat, "is_forum", False))
        chat_type = "SUPERGROUP" if raw_chat_type == "FORUM" else raw_chat_type

        raw_thread_id = getattr(msg, "message_thread_id", None)
        if raw_thread_id is None:
            topic = getattr(msg, "topic", None)
            raw_thread_id = getattr(topic, "id", None) if topic is not None else None
        thread_id: int | None = None
        if raw_thread_id is not None and not isinstance(raw_thread_id, bool):
            try:
                thread_id = int(raw_thread_id)
            except (TypeError, ValueError):
                thread_id = None
        elif is_forum_chat:
            thread_id = 1

        chat = UnifiedChat(id=msg.chat.id, title=msg.chat.title, type=chat_type, thread_id=thread_id)

        sender_chat = getattr(msg, "sender_chat", None)
        from_user = None
        if msg.from_user:
            from_user = UnifiedUser(
                id=msg.from_user.id,
                username=msg.from_user.username,
                first_name=msg.from_user.first_name or "",
                is_self=msg.from_user.is_self,
                last_name=getattr(msg.from_user, "last_name", None),
                is_anonymous=sender_chat is not None or _is_anonymous_telegram_user_id(msg.from_user.id),
            )
        elif sender_chat is not None:
            from_user = UnifiedUser(
                id=sender_chat.id,
                username=getattr(sender_chat, "username", None),
                first_name=getattr(sender_chat, "title", None) or "Channel",
                is_self=False,
                is_anonymous=True,
            )

        media_group_id = getattr(msg, "media_group_id", None)
        unified_msg = UnifiedMessage(
            platform=self.platform_name,
            id=msg.id,
            chat=chat,
            from_user=from_user,
            text=msg.text,
            caption=msg.caption,
            date=msg.date.timestamp() if msg.date else 0.0,
            media_group_id=str(media_group_id) if media_group_id is not None else None,
            native_msg=msg,
        )

        if getattr(msg, "mentioned", False):
            unified_msg.mentioned = True

        if msg.reply_to_message_id:
            unified_msg.reply_to_message_id = msg.reply_to_message_id
            if msg.reply_to_message:
                unified_msg.reply_to_message = self.to_unified_message(msg.reply_to_message)

        # Handle media
        if msg.photo:
            unified_msg.photo = UnifiedMedia(
                type="PHOTO", id=msg.photo.file_id, native_obj=msg.photo, size_bytes=msg.photo.file_size
            )
        if msg.sticker:
            unified_msg.sticker = UnifiedMedia(
                type="STICKER",
                id=msg.sticker.file_id,
                emoji=msg.sticker.emoji,
                is_animated=msg.sticker.is_animated,
                is_video=msg.sticker.is_video,
                native_obj=msg.sticker,
                size_bytes=msg.sticker.file_size,
            )
        if msg.video:
            unified_msg.video = UnifiedMedia(type="VIDEO", id=msg.video.file_id, native_obj=msg.video)
        if msg.animation:
            unified_msg.animation = UnifiedMedia(
                type="ANIMATION", id=msg.animation.file_id, native_obj=msg.animation
            )
        if msg.voice:
            unified_msg.voice = UnifiedMedia(
                type="VOICE", id=msg.voice.file_id, native_obj=msg.voice, size_bytes=msg.voice.file_size
            )
        if msg.audio:
            unified_msg.audio = UnifiedMedia(
                type="AUDIO", id=msg.audio.file_id, native_obj=msg.audio, size_bytes=msg.audio.file_size
            )
        if msg.document:
            unified_msg.document = UnifiedMedia(
                type="DOCUMENT",
                id=msg.document.file_id,
                mime_type=getattr(msg.document, "mime_type", None),
                native_obj=msg.document,
                size_bytes=getattr(msg.document, "file_size", None),
            )

        # Handle entities and bot mention recognition (including caption and backticked mentions).
        bot_user = getattr(self, "_bot_user", None) or getattr(getattr(self, "client", None), "me", None)
        bot_id = getattr(bot_user, "id", None)
        bot_username = (getattr(bot_user, "username", None) or "").strip().lstrip("@").lower()

        def convert_entities(entities, source):
            res = []
            for e in entities:
                ent = UnifiedMessageEntity(
                    type=str(e.type).replace("MessageEntityType.", ""), offset=e.offset, length=e.length
                )
                if e.user:
                    is_self = bool(e.user.is_self) or (bot_id is not None and e.user.id == bot_id)
                    ent.user = UnifiedUser(
                        id=e.user.id,
                        username=e.user.username,
                        first_name=e.user.first_name or "",
                        is_self=is_self,
                        last_name=getattr(e.user, "last_name", None),
                        is_anonymous=_is_anonymous_telegram_user_id(e.user.id),
                    )
                    if is_self and ent.type in {"MENTION", "TEXT_MENTION"}:
                        unified_msg.mentioned = True
                elif ent.type == "MENTION" and bot_username:
                    handle = _slice_utf16(source or "", ent.offset, ent.length).strip().lstrip("@").lower()
                    if handle == bot_username:
                        unified_msg.mentioned = True
                res.append(ent)
            return res

        if msg.entities:
            unified_msg.entities = convert_entities(msg.entities, msg.text)
        if msg.caption_entities:
            unified_msg.caption_entities = convert_entities(msg.caption_entities, msg.caption)

        if not unified_msg.mentioned and bot_username:
            bot_mention_re = re.compile(rf"(?<![\w.])@{re.escape(bot_username)}(?![\w.])", re.IGNORECASE)
            for candidate_text in (msg.text, msg.caption):
                if candidate_text and bot_mention_re.search(candidate_text):
                    unified_msg.mentioned = True
                    break

        return unified_msg
