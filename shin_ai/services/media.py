"""Attachment metadata and on-demand media loading for chat tools."""

import asyncio
from collections.abc import AsyncIterator
from functools import partial

from shin_ai.platforms.base import PlatformAdapter
from shin_ai.platforms.models import UnifiedMedia, UnifiedMessage
from shin_ai.services.audio_transcriber import transcribe_audio_source
from shin_ai.settings import get_settings
from shin_ai.utils.chat_identity import normalize_chat_id
from shin_ai.utils.context_manager import get_recent_audio_messages, get_recent_media_messages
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


def _same_chat(msg: UnifiedMessage, chat: UnifiedMessage) -> bool:
    return msg.platform == chat.platform and (
        normalize_chat_id(chat.platform, msg.chat.id) == normalize_chat_id(chat.platform, chat.chat.id)
    )


async def _explicit_message(
    platform: PlatformAdapter, msg: UnifiedMessage, message_id: str
) -> UnifiedMessage | None:
    if not 1 <= len(message_id) <= 128 or any(char.isspace() or char == "\x00" for char in message_id):
        return None
    if platform.uses_integer_message_ids:
        if not message_id.isascii() or not message_id.isdecimal() or len(message_id) > 20:
            return None
        target_id = int(message_id)
    else:
        target_id = message_id
    candidate = msg
    for _ in range(11):
        if candidate is None or not _same_chat(candidate, msg):
            break
        if str(candidate.id) == str(target_id):
            return candidate
        candidate = candidate.reply_to_message
    target = await platform.get_message(msg.chat.id, target_id)
    if target and str(target.id) == str(target_id) and _same_chat(target, msg):
        return target
    return None


async def _reply_chain(
    platform: PlatformAdapter, start: UnifiedMessage, seen: set[str]
) -> AsyncIterator[UnifiedMessage]:
    current = start
    for depth in range(11):
        key = str(current.id)
        if key in seen:
            break
        seen.add(key)
        yield current
        if depth == 10:
            break
        reply = current.reply_to_message
        if reply is None and current.reply_to_message_id is not None:
            reply = await platform.get_message(start.chat.id, current.reply_to_message_id)
        if not reply or not _same_chat(reply, start):
            break
        current = reply


async def _recent_candidates(
    platform: PlatformAdapter, msg: UnifiedMessage, seen: set[str], *, audio: bool = False
) -> AsyncIterator[UnifiedMessage]:
    recent_messages = get_recent_audio_messages if audio else get_recent_media_messages
    for entry in recent_messages(
        platform.platform_name, msg.chat.id, max_count=5, coordination_scope=platform.coordination_scope
    ):
        target_id = entry["msg_id"]
        if str(target_id) in seen:
            continue
        seen.add(str(target_id))
        target = await platform.get_message(msg.chat.id, target_id)
        if target and _same_chat(target, msg):
            yield target

    for target in await platform.get_recent_media_before(msg):
        if str(target.id) not in seen and _same_chat(target, msg):
            yield target


async def _download(platform: PlatformAdapter, media: UnifiedMedia, limit: int) -> bytes:
    async with asyncio.timeout(get_settings().runtime.media_download_timeout_seconds):
        return await platform.download_media(media, max_bytes=limit)


def _image_handle(msg: UnifiedMessage) -> UnifiedMedia | None:
    if msg.photo:
        return msg.photo
    if msg.sticker and not msg.sticker.is_animated and not msg.sticker.is_video:
        return msg.sticker
    return None


async def load_chat_images(
    platform: PlatformAdapter,
    msg: UnifiedMessage,
    message_id: str | None = None,
) -> list[dict]:
    """Load images from the selected message, reply chain, or most recent image."""
    limits = get_settings().runtime
    images = []
    retained_bytes = 0

    async def append_image(target: UnifiedMessage) -> None:
        nonlocal retained_bytes
        handle = _image_handle(target)
        if handle is None:
            return
        max_bytes = min(limits.media_max_file_bytes, limits.media_max_total_bytes - retained_bytes)
        if handle.size_bytes is not None and handle.size_bytes > max_bytes:
            return
        try:
            content = await _download(platform, handle, max_bytes)
        except Exception:
            logger.exception("Image download failed", extra={"event_name": "media.download_failed"})
            return
        if not content or len(content) > max_bytes:
            return

        sender = target.from_user
        images.append(
            {
                "bytes": content,
                "mime_type": handle.mime_type or ("image/jpeg" if target.photo else "image/webp"),
                "sender": (sender.username or sender.first_name) if sender else "Unknown",
                "position": f"Message ID {target.id}",
                "media_type": "photo" if target.photo else "sticker",
            }
        )
        retained_bytes += len(content)

    if message_id is not None:
        target = await _explicit_message(platform, msg, message_id)
        if target:
            async for candidate in _reply_chain(platform, target, set()):
                if _image_handle(candidate) is not None:
                    await append_image(candidate)
                    break
        return images

    seen: set[str] = set()
    async for target in _reply_chain(platform, msg, seen):
        await append_image(target)
        if len(images) >= limits.media_max_items or retained_bytes >= limits.media_max_total_bytes:
            break
    if not images:
        async for target in _recent_candidates(platform, msg, seen):
            await append_image(target)
            if images:
                break
    return images


async def _audio_target(
    platform: PlatformAdapter, msg: UnifiedMessage, message_id: str | None
) -> UnifiedMessage | None:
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
    limit = get_settings().whisper.max_file_bytes
    if handle.size_bytes is not None and handle.size_bytes > limit:
        return f"Audio in message {target.id} exceeds the transcription size limit."
    text = await transcribe_audio_source(
        partial(_download, platform, handle, limit),
        handle.mime_type or "audio/ogg",
    )
    if not text:
        return f"Transcription for message {target.id} produced no text."
    logger.info(
        "Audio transcribed (target=%s chars=%d)",
        target.id,
        len(text),
        extra={"event_name": "media.transcribed"},
    )
    return f"Whisper transcription for message {target.id} (may contain errors):\n{text}"
