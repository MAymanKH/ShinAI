"""Attachment metadata and on-demand media loading for chat tools."""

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
    prompt = msg.text or msg.caption
    if prompt:
        return prompt
    if msg.sticker:
        return f"[User sent a sticker {msg.sticker.emoji or ''}]"
    for attribute, label in (
        ("photo", "a photo"),
        ("animation", "a GIF/Animation"),
        ("video", "a video"),
        ("voice", "a voice message"),
        ("audio", "an audio file"),
        ("document", "a document"),
    ):
        if getattr(msg, attribute):
            return f"[User sent {label}]"
    return " "


async def _candidate_messages(
    platform: PlatformAdapter,
    msg: UnifiedMessage,
    message_id: str | None,
    *,
    audio: bool = False,
) -> AsyncIterator[tuple[UnifiedMessage, bool]]:
    chat_id = normalize_chat_id(msg.platform, msg.chat.id)
    if message_id:
        if platform.uses_integer_message_ids:
            if not message_id.isascii() or not message_id.isdecimal() or len(message_id) > 20:
                return
            target_id = int(message_id)
        else:
            target_id = message_id
        target = msg if str(target_id) == str(msg.id) else await platform.get_message(msg.chat.id, target_id)
        if target and normalize_chat_id(msg.platform, target.chat.id) == chat_id:
            yield target, False
        return

    seen = set()
    current = msg
    for depth in range(11):
        key = str(current.id)
        if key in seen:
            break
        seen.add(key)
        yield current, False
        if depth == 10:
            break
        reply = current.reply_to_message
        if reply is None and current.reply_to_message_id is not None:
            reply = await platform.get_message(msg.chat.id, current.reply_to_message_id)
        if not reply or normalize_chat_id(msg.platform, reply.chat.id) != chat_id:
            break
        current = reply

    recent_messages = get_recent_audio_messages if audio else get_recent_media_messages
    for entry in recent_messages(
        platform.platform_name, msg.chat.id, max_count=5, coordination_scope=platform.coordination_scope
    ):
        target_id = entry["msg_id"]
        if str(target_id) in seen:
            continue
        target = await platform.get_message(msg.chat.id, target_id)
        if target and normalize_chat_id(msg.platform, target.chat.id) == chat_id:
            yield target, True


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
    async for target, is_recent in _candidate_messages(platform, msg, message_id):
        if is_recent and images:
            break
        handle = _image_handle(target)
        if handle is None:
            continue
        max_bytes = min(limits.media_max_file_bytes, limits.media_max_total_bytes - retained_bytes)
        if handle.size_bytes is not None and handle.size_bytes > max_bytes:
            continue
        try:
            content = await platform.download_media(handle)
        except Exception:
            logger.exception("Image download failed", extra={"event_name": "media.download_failed"})
            continue
        if not content:
            continue
        size = len(content)
        if size > max_bytes:
            logger.warning(
                "Image exceeds media limits (bytes=%d retained=%d)",
                size,
                retained_bytes,
                extra={"event_name": "media.rejected"},
            )
            continue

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
        retained_bytes += size
        if len(images) >= limits.media_max_items or retained_bytes >= limits.media_max_total_bytes:
            break
        if is_recent:
            break
    return images


async def transcribe_chat_audio(
    platform: PlatformAdapter,
    msg: UnifiedMessage,
    message_id: str | None = None,
) -> str:
    async for target, _ in _candidate_messages(platform, msg, message_id, audio=True):
        handle = target.voice or target.audio
        if handle is None:
            continue
        if handle.size_bytes is not None and handle.size_bytes > get_settings().whisper.max_file_bytes:
            return f"Audio in message {target.id} exceeds the transcription size limit."
        text = await transcribe_audio_source(
            partial(platform.download_media, handle),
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
    return "No voice message or audio file found for that target in this chat."
