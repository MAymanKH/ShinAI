"""Attachment metadata and on-demand media loading for chat tools."""

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
from functools import partial

from shin_ai.core.request_context import InteractionHistory, get_interaction_history
from shin_ai.platforms.base import PlatformAdapter
from shin_ai.platforms.models import UnifiedMedia, UnifiedMessage
from shin_ai.services.audio_transcriber import transcribe_audio_source
from shin_ai.settings import get_settings
from shin_ai.utils.context_manager import (
    get_recent_audio_messages,
    get_recent_media_messages,
    reply_parent_id,
    same_message_scope,
    valid_reply_parent,
)
from shin_ai.utils.logger_config import logger


def extract_prompt(msg: UnifiedMessage) -> str:
    parts = [msg.text or msg.caption or ""]
    if msg.sticker:
        label = f"a sticker {msg.sticker.emoji}" if msg.sticker.emoji else "a sticker"
        parts.append(f"[User sent {label}]")
    for attribute, label in (
        ("photo", "a photo"),
        ("animation", "a GIF/Animation"),
        ("video", "a video"),
        ("voice", "a voice message"),
        ("audio", "an audio file"),
        ("document", "a document"),
    ):
        if getattr(msg, attribute):
            parts.append(f"[User sent {label}]")
    return "\n".join(filter(None, parts)) or " "


def _scoped_interaction_history(platform: PlatformAdapter, msg: UnifiedMessage) -> InteractionHistory | None:
    history = get_interaction_history()
    if history is None:
        return None
    scope = getattr(platform, "coordination_scope", platform.platform_name)
    if history.matches(
        platform=msg.platform,
        chat_id=msg.chat.id,
        coordination_scope=scope,
        thread_id=msg.chat.thread_id,
    ):
        return history
    return None


async def _explicit_message(
    platform: PlatformAdapter, msg: UnifiedMessage, message_id: str
) -> UnifiedMessage | None:
    if not 1 <= len(message_id) <= 128 or any(char.isspace() or char == "\x00" for char in message_id):
        return None
    if platform.uses_integer_message_ids:
        if not message_id.isascii() or not message_id.isdecimal() or len(message_id) > 20:
            return None
        target_id: int | str = int(message_id)
    else:
        target_id = message_id
    history = _scoped_interaction_history(platform, msg)
    if history is not None and str(target_id) in history.deleted_ids:
        return None
    deleted_ids = history.deleted_ids if history is not None else frozenset()
    candidate: UnifiedMessage | None = msg
    for _ in range(11):
        if candidate is None or not same_message_scope(candidate, msg):
            break
        if str(candidate.id) in deleted_ids:
            break
        if str(candidate.id) == str(target_id):
            return candidate
        candidate = valid_reply_parent(candidate, deleted_ids=deleted_ids)
    if history is not None:
        cached = history.messages_by_id.get(str(target_id))
        if cached is not None and str(cached.id) == str(target_id) and same_message_scope(cached, msg):
            return cached
    target = await platform.get_message(msg.chat.id, target_id)
    if target and str(target.id) == str(target_id) and same_message_scope(target, msg):
        if history is not None:
            history.messages_by_id[str(target_id)] = target
        return target
    return None


async def _reply_chain(
    platform: PlatformAdapter, start: UnifiedMessage, seen: set[str]
) -> AsyncIterator[UnifiedMessage]:
    history = _scoped_interaction_history(platform, start)
    deleted_ids = history.deleted_ids if history is not None else frozenset()
    current = start
    for depth in range(11):
        key = str(current.id)
        if key in seen or key in deleted_ids or not same_message_scope(current, start):
            break
        seen.add(key)
        yield current
        if depth == 10:
            break
        parent_id = reply_parent_id(current)
        if parent_id is None:
            break
        parent_key = str(parent_id)
        if parent_key in deleted_ids:
            break
        reply = valid_reply_parent(current, deleted_ids=deleted_ids)
        if reply is None:
            if history is not None:
                cached = history.messages_by_id.get(parent_key)
                if cached is not None and str(cached.id) == parent_key and same_message_scope(cached, start):
                    reply = cached
            if reply is None:
                fetched = await platform.get_message(start.chat.id, parent_id)
                if (
                    fetched is not None
                    and str(fetched.id) == parent_key
                    and same_message_scope(fetched, start)
                ):
                    reply = fetched
                    if history is not None:
                        history.messages_by_id[parent_key] = fetched
        if reply is None:
            break
        current = reply


async def _recent_candidates(
    platform: PlatformAdapter, msg: UnifiedMessage, seen: set[str], *, audio: bool = False
) -> AsyncIterator[UnifiedMessage]:
    history = _scoped_interaction_history(platform, msg)
    deleted_ids = history.deleted_ids if history is not None else frozenset()
    recent_messages = get_recent_audio_messages if audio else get_recent_media_messages
    for entry in recent_messages(
        platform.platform_name,
        msg.chat.id,
        max_count=5,
        coordination_scope=platform.coordination_scope,
        thread_id=msg.chat.thread_id,
    ):
        target_id = entry["msg_id"]
        target_key = str(target_id)
        if target_key in seen or target_key in deleted_ids:
            continue
        target = history.messages_by_id.get(target_key) if history is not None else None
        if target is None or str(target.id) != target_key or not same_message_scope(target, msg):
            target = await platform.get_message(msg.chat.id, target_id)
            if (
                target
                and str(target.id) == target_key
                and same_message_scope(target, msg)
                and history is not None
            ):
                history.messages_by_id[target_key] = target
        if target and str(target.id) == target_key and same_message_scope(target, msg):
            seen.add(target_key)
            yield target

    # When interaction history is already loaded, never refetch platform history per tool call.
    if history is not None:
        return

    fetcher = getattr(platform, "get_recent_media_before", None)
    if callable(fetcher):
        for target in await fetcher(msg):
            if str(target.id) not in seen and same_message_scope(target, msg):
                seen.add(str(target.id))
                yield target


async def _download(platform: PlatformAdapter, media: UnifiedMedia, limit: int) -> bytes:
    async with asyncio.timeout(get_settings().runtime.media_download_timeout_seconds):
        return await platform.download_media(media, max_bytes=limit)


INLINE_IMAGE_TYPES = frozenset({"image/jpeg", "image/png", "image/webp"})


def _image_mime_type(value: str | None) -> str:
    mime = (value or "").partition(";")[0].strip().lower()
    return "image/jpeg" if mime == "image/jpg" else mime


@dataclass(slots=True)
class ImageBudget:
    """Raw image bytes retained by one model conversation."""

    inline_only: bool = False
    retained_bytes: int = 0
    skipped_unsupported: bool = False

    @property
    def exhausted(self) -> bool:
        return self.retained_bytes >= get_settings().runtime.media_max_total_bytes


def _image_handles(msg: UnifiedMessage) -> list[UnifiedMedia]:
    if msg.photo:
        return [msg.photo, *msg.extra_photos]
    if msg.sticker and not msg.sticker.is_animated and not msg.sticker.is_video:
        return [msg.sticker]
    if msg.document and _image_mime_type(msg.document.mime_type) in INLINE_IMAGE_TYPES:
        return [msg.document]
    return []


def _image_handle(msg: UnifiedMessage) -> UnifiedMedia | None:
    handles = _image_handles(msg)
    return handles[0] if handles else None


def _is_same_image_burst(anchor: UnifiedMessage, candidate: UnifiedMessage) -> bool:
    if anchor.media_group_id is not None:
        return candidate.media_group_id == anchor.media_group_id
    if candidate.media_group_id is not None:
        return False
    anchor_sender = anchor.from_user.id if anchor.from_user else None
    candidate_sender = candidate.from_user.id if candidate.from_user else None
    if anchor_sender is None or anchor_sender != candidate_sender:
        return False
    if anchor.date > 0 and candidate.date > 0:
        return abs(anchor.date - candidate.date) <= 60
    return False


async def load_chat_images(
    platform: PlatformAdapter,
    msg: UnifiedMessage,
    message_id: str | None = None,
    *,
    budget: ImageBudget | None = None,
) -> list[dict]:
    """Load images from the selected message, reply chain, or most recent image/album."""
    limits = get_settings().runtime
    images = []
    retained_bytes = budget.retained_bytes if budget else 0
    if budget:
        budget.skipped_unsupported = False

    async def append_images(target: UnifiedMessage) -> bool:
        nonlocal retained_bytes
        handles = _image_handles(target)
        if not handles:
            return False
        added_any = False
        sender = target.from_user
        is_photo = bool(target.photo or target.document)
        for index, handle in enumerate(handles, start=1):
            if len(images) >= limits.media_max_items or retained_bytes >= limits.media_max_total_bytes:
                break
            mime = _image_mime_type(handle.mime_type) or ("image/jpeg" if is_photo else "image/webp")
            if budget and budget.inline_only and mime not in INLINE_IMAGE_TYPES:
                budget.skipped_unsupported = True
                continue
            max_bytes = min(limits.media_max_file_bytes, limits.media_max_total_bytes - retained_bytes)
            if max_bytes <= 0 or (handle.size_bytes is not None and handle.size_bytes > max_bytes):
                continue
            try:
                content = await _download(platform, handle, max_bytes)
            except Exception:
                logger.exception("Image download failed", extra={"event_name": "media.download_failed"})
                continue
            if not content or len(content) > max_bytes:
                continue

            position = (
                f"Message ID {target.id}"
                if len(handles) == 1
                else f"Message ID {target.id} ({index}/{len(handles)})"
            )
            images.append(
                {
                    "bytes": content,
                    "mime_type": mime,
                    "sender": (sender.username or sender.first_name) if sender else "Unknown",
                    "position": position,
                    "media_type": "photo" if is_photo else "sticker",
                }
            )
            retained_bytes += len(content)
            added_any = True
        return added_any

    # If the model passed the triggering message's own ID, treat it like an omitted ID
    # so a text trigger right below a photo still falls back to recent attachments.
    if message_id is not None and str(message_id) == str(msg.id):
        message_id = None

    if message_id is not None:
        target = await _explicit_message(platform, msg, message_id)
        if target:
            async for candidate in _reply_chain(platform, target, set()):
                if _image_handles(candidate):
                    await append_images(candidate)
                    break
        return images

    seen: set[str] = set()
    async for target in _reply_chain(platform, msg, seen):
        await append_images(target)
        if len(images) >= limits.media_max_items or retained_bytes >= limits.media_max_total_bytes:
            break
    if not images and not (budget and budget.skipped_unsupported):
        anchor: UnifiedMessage | None = None
        async for target in _recent_candidates(platform, msg, seen):
            if anchor is not None and not _is_same_image_burst(anchor, target):
                break
            if await append_images(target) and anchor is None:
                anchor = target
            if len(images) >= limits.media_max_items or retained_bytes >= limits.media_max_total_bytes:
                break
        if len(images) > 1 and anchor is not None and len(_image_handles(anchor)) == 1:
            images.reverse()
    return images


async def _audio_target(
    platform: PlatformAdapter, msg: UnifiedMessage, message_id: str | None
) -> UnifiedMessage | None:
    if message_id is not None and str(message_id) == str(msg.id):
        message_id = None
    start = msg if message_id is None else await _explicit_message(platform, msg, message_id)
    if start is None:
        return None

    seen: set[str] = set()
    async for target in _reply_chain(platform, start, seen):
        if target.voice or target.audio:
            return target
    if message_id is None:
        async for target in _recent_candidates(platform, msg, seen, audio=True):
            if target.voice or target.audio:
                return target
    return None


async def transcribe_chat_audio(
    platform: PlatformAdapter,
    msg: UnifiedMessage,
    message_id: str | None = None,
) -> str:
    target = await _audio_target(platform, msg, message_id)
    handle = (target.voice or target.audio) if target else None
    if handle is None:
        return "No voice message or audio file found for that target in this chat."
    limit = get_settings().transcription.max_file_bytes
    if handle.size_bytes is not None and handle.size_bytes > limit:
        return f"Audio in message {target.id} exceeds the transcription size limit."
    text = await transcribe_audio_source(
        partial(_download, platform, handle, limit),
        handle.mime_type or "audio/ogg",
        platform=msg.platform,
        chat_id=msg.chat.id,
    )
    if not text:
        return f"Transcription for message {target.id} produced no text."
    logger.info(
        "Audio transcribed (target=%s chars=%d)",
        target.id,
        len(text),
        extra={"event_name": "media.transcribed"},
    )
    return f"Audio transcription for message {target.id} (may contain errors):\n{text}"
