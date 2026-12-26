import asyncio

import discord
import httpx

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
)
from shin_ai.settings import get_settings
from shin_ai.utils.logger_config import logger

_IMAGE_DOCUMENT_MIME_TYPES = frozenset({"image/jpeg", "image/png", "image/webp"})
_IMAGE_FILENAME_EXTS = (".png", ".jpg", ".jpeg", ".webp")


def _is_image_document(media: UnifiedMedia | None) -> bool:
    return bool(media and (media.mime_type or "").lower() in _IMAGE_DOCUMENT_MIME_TYPES)


class DiscordPlatform(PlatformAdapter):
    def __init__(self, token: str):
        intents = discord.Intents.default()
        intents.message_content = True
        intents.members = True
        self.client = discord.Client(
            intents=intents,
            member_cache_flags=discord.MemberCacheFlags.none(),
            chunk_guilds_at_startup=False,
            max_messages=get_settings().runtime.platform_message_cache_size,
        )
        self.token = token
        self._bot_user = None
        self._connect_task: asyncio.Task | None = None
        self._typing_contexts: dict[str, object] = {}

    @property
    def platform_name(self) -> str:
        return "discord"

    @property
    def supports_stickers(self) -> bool:
        return False

    @property
    def supported_moderation_actions(self) -> frozenset[str]:
        # "add" DMs an invite link, but send_message resolves a channel id and
        # cannot address a user directly.
        return frozenset({"kick", "ban", "unban", "mute", "unmute"})

    @property
    def persists_chat_history(self) -> bool:
        return False

    @property
    def coordination_scope(self) -> str:
        return f"discord:{self.credential_fingerprint(self.token)}"

    async def get_bot_user(self) -> UnifiedUser:
        if self._bot_user:
            return self._bot_user
        me = self.client.user
        if not me:
            raise RuntimeError("Discord client not logged in")

        self._bot_user = UnifiedUser(id=me.id, username=me.name, first_name=me.display_name, is_self=True)
        return self._bot_user

    async def start(self) -> None:
        await self.client.login(self.token)
        self._connect_task = asyncio.create_task(
            self.client.connect(),
            name="shinai-discord-connection",
        )
        ready_task = asyncio.create_task(self.client.wait_until_ready())
        try:
            done, _ = await asyncio.wait(
                {self._connect_task, ready_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if self._connect_task in done:
                await self._connect_task
                raise RuntimeError("Discord connection stopped before becoming ready")
            await ready_task
        except BaseException:
            ready_task.cancel()
            await asyncio.gather(ready_task, return_exceptions=True)
            await self.client.close()
            await asyncio.gather(self._connect_task, return_exceptions=True)
            self._connect_task = None
            raise
        logger.info("Discord Platform started as %s", self.client.user)

    async def stop(self) -> None:
        typing_contexts = tuple(self._typing_contexts.values())
        self._typing_contexts.clear()
        if typing_contexts:
            await asyncio.gather(
                *(context.__aexit__(None, None, None) for context in typing_contexts),
                return_exceptions=True,
            )
        await self.client.close()
        connect_task = self._connect_task
        self._connect_task = None
        if connect_task is not None:
            results = await asyncio.gather(connect_task, return_exceptions=True)
            if results and isinstance(results[0], Exception):
                logger.debug("Discord connection task ended with: %s", results[0])
        self._bot_user = None
        logger.info("Discord Platform stopped.")

    async def send_message(
        self, chat_id: int | str, text: str, reply_to_message_id: int | str | None = None
    ) -> int | str:
        sent_id, _ = await self.send_message_with_target(chat_id, text, reply_to_message_id)
        return sent_id

    async def send_message_with_target(
        self, chat_id: int | str, text: str, reply_to_message_id: int | str | None = None
    ) -> tuple[int, int | None]:
        channel = self.client.get_channel(int(chat_id)) or await self.client.fetch_channel(int(chat_id))

        if not reply_to_message_id:
            msg = await channel.send(content=text)
            return msg.id, None

        reference = discord.MessageReference(
            message_id=int(reply_to_message_id), channel_id=int(chat_id), fail_if_not_exists=False
        )
        try:
            msg = await channel.send(content=text, reference=reference)
        except discord.HTTPException as error:
            if error.code != 10008 and not (
                error.code == 50035 and "In message_reference: Unknown message" in error.text
            ):
                raise
            logger.warning(
                "Discord reply target missing — chat=%s reply_to=%s status=%s code=%s, retrying without reply",
                chat_id,
                reply_to_message_id,
                error.status,
                error.code,
                extra={"event_name": "response.reply_retry"},
            )
            msg = await channel.send(content=text)
            return msg.id, None

        if msg.reference is None:
            logger.warning(
                "Discord reply target unavailable — chat=%s reply_to=%s sent=%s without reply",
                chat_id,
                reply_to_message_id,
                msg.id,
                extra={"event_name": "response.reply_fallback"},
            )
            return msg.id, None
        return msg.id, msg.reference.message_id

    async def send_sticker(
        self, chat_id: int | str, sticker_id: str, reply_to_message_id: int | str | None = None
    ) -> int | str:
        # User requested to drop sticker support for discord
        logger.info("Stickers are dropped for discord, doing nothing.")
        return 0

    async def react(self, chat_id: int | str, message_id: int | str, reaction: str) -> None:
        try:
            channel = self.client.get_channel(int(chat_id)) or await self.client.fetch_channel(int(chat_id))
            msg = await channel.fetch_message(int(message_id))
            await msg.add_reaction(reaction)
        except Exception as e:
            logger.error("Error reacting on Discord: %s", e)

    async def send_chat_action(self, chat_id: int | str, action: str) -> None:
        key = str(chat_id)
        normalized = action.lower()
        if normalized == "typing":
            if key in self._typing_contexts:
                return
            channel = self.client.get_channel(int(chat_id)) or await self.client.fetch_channel(int(chat_id))
            context = channel.typing()
            await context.__aenter__()
            self._typing_contexts[key] = context
        elif normalized in {"cancel", "stop", "paused"}:
            context = self._typing_contexts.pop(key, None)
            if context is not None:
                await context.__aexit__(None, None, None)

    async def download_media(self, media: UnifiedMedia, *, max_bytes: int) -> bytes:
        attachment = media.native_obj
        if isinstance(attachment, discord.Attachment):
            if attachment.size > max_bytes:
                return b""
        elif (
            not isinstance(attachment, discord.StickerItem)
            or attachment.format != discord.StickerFormatType.png
        ):
            return b""
        timeout = get_settings().runtime.media_download_timeout_seconds
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream(
                "GET", attachment.url, headers={"Accept-Encoding": "identity"}
            ) as response:
                response.raise_for_status()
                size = response.headers.get("Content-Length")
                if (size and size.isdecimal() and int(size) > max_bytes) or response.headers.get(
                    "Content-Encoding", "identity"
                ).lower() != "identity":
                    return b""
                return await collect_media_bytes(response.aiter_raw(chunk_size=64 * 1024), max_bytes)

    async def get_message(self, chat_id: int | str, message_id: int | str) -> UnifiedMessage | None:
        try:
            channel = self.client.get_channel(int(chat_id)) or await self.client.fetch_channel(int(chat_id))
            msg = await channel.fetch_message(int(message_id))
            return self.to_unified_message(msg)
        except discord.NotFound:
            return None
        except Exception as e:
            logger.error("Error getting Discord message: %s", e)
            return None

    async def fetch_interaction_history(
        self, message: UnifiedMessage, *, limit: int = 100
    ) -> HistoryFetchResult:
        """Fetch live channel history on each interaction (including recent arrivals, edits, deletions)."""
        try:
            chat_id = int(message.chat.id)
        except (TypeError, ValueError):
            return HistoryFetchResult([], authoritative=True)
        count = max(1, min(limit, 100))
        try:
            channel = self.client.get_channel(chat_id) or await self.client.fetch_channel(chat_id)
            if not channel or not hasattr(channel, "history"):
                raise HistoryLookupError(f"Discord channel {chat_id} history unavailable")
            raw_messages = [native async for native in channel.history(limit=count)]
        except HistoryLookupError:
            raise
        except Exception as error:
            logger.warning("Discord live history lookup failed (%s)", type(error).__name__)
            raise HistoryLookupError(f"Discord live history lookup failed: {error}") from error

        unified = [
            self.to_unified_message(native)
            for native in raw_messages
            if native is not None and getattr(getattr(native, "channel", None), "id", chat_id) == chat_id
        ]
        unified.sort(key=lambda target: int(target.id))
        logger.info(
            "Discord live history lookup — requested=%d found=%d",
            count,
            len(unified),
            extra={
                "event_name": "discord.history_lookup",
                "event_fields": {"requested": count, "found": len(unified)},
            },
        )
        return HistoryFetchResult(unified, authoritative=True)

    async def get_recent_messages_before(
        self, message: UnifiedMessage, *, limit: int = 100
    ) -> list[UnifiedMessage]:
        try:
            chat_id = int(message.chat.id)
            before_id = int(message.id)
        except (TypeError, ValueError):
            return []
        count = max(1, min(limit, 100))
        try:
            channel = self.client.get_channel(chat_id) or await self.client.fetch_channel(chat_id)
            if not channel or not hasattr(channel, "history"):
                raise HistoryLookupError(f"Discord channel {chat_id} history unavailable")
            raw_messages = [
                native async for native in channel.history(limit=count, before=discord.Object(id=before_id))
            ]
        except HistoryLookupError:
            raise
        except Exception as error:
            logger.warning("Discord recent history lookup failed (%s)", type(error).__name__)
            raise HistoryLookupError(f"Discord recent history lookup failed: {error}") from error

        unified = [
            self.to_unified_message(native)
            for native in raw_messages
            if native is not None
            and getattr(getattr(native, "channel", None), "id", chat_id) == chat_id
            and int(native.id) < before_id
        ]
        unified.sort(key=lambda target: int(target.id))
        logger.info(
            "Discord recent history lookup — requested=%d found=%d",
            count,
            len(unified),
            extra={
                "event_name": "discord.history_lookup",
                "event_fields": {"requested": count, "found": len(unified)},
            },
        )
        return unified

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
            or _is_image_document(target.document)
        ]
        logger.info(
            "Discord recent media lookup — checked=%d attachments=%d",
            len(recent),
            len(matches),
            extra={
                "event_name": "media.history_lookup",
                "event_fields": {"checked": len(recent), "attachments": len(matches)},
            },
        )
        return sorted(matches, key=lambda target: int(target.id), reverse=True)

    async def get_user_by_username(self, username: str) -> UnifiedUser | None:
        username = username.lstrip("@").lower()
        for guild in self.client.guilds:
            member = guild.get_member_named(username)
            candidates = [member] if member else []
            if not candidates:
                try:
                    candidates = await guild.query_members(
                        query=username,
                        limit=10,
                        cache=False,
                    )
                except Exception as error:
                    logger.debug("Discord member query failed for guild=%s: %s", guild.id, error)
            for candidate in candidates:
                if candidate.name.lower() == username or candidate.display_name.lower() == username:
                    return UnifiedUser(
                        id=candidate.id,
                        username=candidate.name,
                        first_name=candidate.display_name,
                        is_self=(candidate.id == self.client.user.id),
                    )
        return None

    async def get_chat_member_status(self, chat_id: int | str, user_id: int | str) -> str:
        channel = self.client.get_channel(int(chat_id))
        if not channel or not hasattr(channel, "guild"):
            return "Unknown"

        try:
            member = await channel.guild.fetch_member(int(user_id))
            if channel.guild.owner_id == member.id:
                return "OWNER"
            if member.guild_permissions.administrator:
                return "ADMINISTRATOR"
            return "MEMBER"
        except Exception:
            return "Unknown"

    async def ban_chat_member(self, chat_id: int | str, user_id: int | str) -> None:
        channel = self.client.get_channel(int(chat_id))
        if channel and hasattr(channel, "guild"):
            # Using discord.Object is more reliable as it doesn't require the user to be in cache
            await channel.guild.ban(discord.Object(id=int(user_id)))

    async def kick_chat_member(self, chat_id: int | str, user_id: int | str) -> None:
        channel = self.client.get_channel(int(chat_id))
        if channel and hasattr(channel, "guild"):
            member = channel.guild.get_member(int(user_id))
            if member:
                await channel.guild.kick(member)

    async def unban_chat_member(self, chat_id: int | str, user_id: int | str) -> None:
        channel = self.client.get_channel(int(chat_id))
        if channel and hasattr(channel, "guild"):
            await channel.guild.unban(discord.Object(id=int(user_id)))

    async def restrict_chat_member(
        self, chat_id: int | str, user_id: int | str, can_send_messages: bool
    ) -> None:
        channel = self.client.get_channel(int(chat_id))
        if channel and hasattr(channel, "guild"):
            member = channel.guild.get_member(int(user_id))
            if member:
                # To mute, we timeout
                if not can_send_messages:
                    from datetime import timedelta

                    await member.timeout(discord.utils.utcnow() + timedelta(days=28))
                else:
                    await member.timeout(None)

    @property
    def supported_group_actions(self) -> frozenset[str]:
        return frozenset({"pin_group_message", "unpin_group_message", "rename_group"})

    async def set_message_pinned(self, chat_id: int | str, message_id: int | str, *, pinned: bool) -> None:
        channel = self.client.get_channel(int(chat_id)) or await self.client.fetch_channel(int(chat_id))
        message = channel.get_partial_message(int(message_id))
        if pinned:
            await message.pin()
        else:
            await message.unpin()

    async def set_chat_title(self, chat_id: int | str, title: str) -> None:
        channel = self.client.get_channel(int(chat_id)) or await self.client.fetch_channel(int(chat_id))
        await channel.edit(name=title)

    async def create_chat_invite_link(self, chat_id: int | str) -> str:
        channel = self.client.get_channel(int(chat_id))
        if channel and isinstance(channel, discord.abc.GuildChannel):
            invite = await channel.create_invite(max_uses=1)
            return invite.url
        return ""

    def to_unified_message(self, msg: discord.Message) -> UnifiedMessage:
        chat_type = "PRIVATE" if isinstance(msg.channel, discord.DMChannel) else "GROUP"
        guild = getattr(msg, "guild", None)

        chat = UnifiedChat(
            id=msg.channel.id,
            title=getattr(msg.channel, "name", None),
            type=chat_type,
            guild_id=getattr(guild, "id", None),
            guild_name=getattr(guild, "name", None),
        )

        from_user = None
        if msg.author:
            from_user = UnifiedUser(
                id=msg.author.id,
                username=msg.author.name,
                first_name=msg.author.display_name,
                is_self=(msg.author.id == self.client.user.id) if self.client.user else False,
            )

        unified_msg = UnifiedMessage(
            platform=self.platform_name,
            id=msg.id,
            chat=chat,
            from_user=from_user,
            text=msg.content,
            date=msg.created_at.timestamp(),
            native_msg=msg,
        )

        if self.client.user and any(user.id == self.client.user.id for user in msg.mentions):
            unified_msg.mentioned = True

        if msg.reference and msg.reference.message_id:
            unified_msg.reply_to_message_id = msg.reference.message_id

            # Note: We aren't fetching the full reply instantly here to avoid
            # API spam, but you would normally resolve msg.reference.resolved
            if msg.reference.resolved and isinstance(msg.reference.resolved, discord.Message):
                unified_msg.reply_to_message = self.to_unified_message(msg.reference.resolved)

        # Handle media by scanning attachments and keeping all photos plus first hit per other slot.
        if msg.attachments:
            for att in msg.attachments:
                content_type_str = str(att.content_type or "").lower()
                filename_str = str(att.filename or "").lower()

                is_image = "image" in content_type_str or filename_str.endswith(_IMAGE_FILENAME_EXTS)
                if is_image:
                    photo_media = UnifiedMedia(
                        type="PHOTO",
                        id=str(att.id),
                        native_obj=att,
                        mime_type=att.content_type,
                        size_bytes=getattr(att, "size", None),
                    )
                    if not unified_msg.photo:
                        unified_msg.photo = photo_media
                    else:
                        unified_msg.extra_photos.append(photo_media)
                    continue

                if "video" in content_type_str and not unified_msg.video:
                    unified_msg.video = UnifiedMedia(type="VIDEO", id=str(att.id), native_obj=att)
                    continue

                is_audio = "audio" in content_type_str or filename_str.endswith(
                    (".ogg", ".mp3", ".wav", ".m4a", ".flac", ".opus", ".webm")
                )
                if is_audio and not unified_msg.audio and not unified_msg.voice:
                    unified_msg.audio = UnifiedMedia(
                        type="AUDIO",
                        id=str(att.id),
                        mime_type=att.content_type,
                        native_obj=att,
                        size_bytes=getattr(att, "size", None),
                    )
                    continue

                if not unified_msg.document:
                    unified_msg.document = UnifiedMedia(
                        type="DOCUMENT",
                        id=str(att.id),
                        mime_type=att.content_type,
                        native_obj=att,
                        size_bytes=getattr(att, "size", None),
                    )

        if msg.stickers:
            sticker = msg.stickers[0]
            unified_msg.sticker = UnifiedMedia(
                type="STICKER",
                id=str(sticker.id),
                is_animated=sticker.format != discord.StickerFormatType.png,
                mime_type="image/png" if sticker.format == discord.StickerFormatType.png else None,
                native_obj=sticker,
            )

        # Native reply pings can appear in mentions without an explicit text mention.
        entities = []
        for user in msg.mentions:
            for mention_str in (f"<@{user.id}>", f"<@!{user.id}>"):
                offset = msg.content.find(mention_str)
                if offset != -1:
                    ent = UnifiedMessageEntity(
                        type="MENTION",
                        offset=offset,
                        length=len(mention_str),
                        user=UnifiedUser(
                            id=user.id,
                            username=user.name,
                            first_name=user.display_name,
                            is_self=bool(self.client.user and user.id == self.client.user.id),
                        ),
                    )
                    entities.append(ent)
                    break

        unified_msg.entities = entities

        return unified_msg
