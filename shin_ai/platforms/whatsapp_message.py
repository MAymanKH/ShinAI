from __future__ import annotations

import base64
import json
from collections.abc import Callable

from shin_ai.platforms.models import (
    UnifiedChat,
    UnifiedMedia,
    UnifiedMessage,
    UnifiedMessageEntity,
    UnifiedUser,
    is_inline_image,
)
from shin_ai.platforms.whatsapp_helpers import extract_local_user_id, media_id, normalize_jid_identity
from shin_ai.platforms.whatsapp_mentions import replace_mention_token
from shin_ai.platforms.whatsapp_runtime import ContextInfoType, WaMessage, WaMessageType


def unwrap_message(message: WaMessageType) -> WaMessageType:
    current = message

    while True:
        advanced = False

        if current.deviceSentMessage.ListFields() and current.deviceSentMessage.message.ListFields():
            current = current.deviceSentMessage.message
            advanced = True

        for wrapper_name in (
            "ephemeralMessage",
            "viewOnceMessage",
            "viewOnceMessageV2",
            "viewOnceMessageV2Extension",
            "editedMessage",
        ):
            wrapper = getattr(current, wrapper_name, None)
            if wrapper and wrapper.ListFields() and getattr(wrapper, "message", None):
                inner = wrapper.message
                if inner and inner.ListFields():
                    current = inner
                    advanced = True
                    break

        if not advanced:
            break

    return current


def extract_context_info(message: WaMessageType) -> ContextInfoType | None:
    # Scan every populated sub-message field for a contextInfo child.
    # This is intentionally exhaustive: instead of hardcoding a list of
    # known message types, we iterate over ALL fields the protobuf reports
    # as set, and check whether they contain a contextInfo with data.
    for _field_descriptor, value in message.ListFields():
        if not hasattr(value, "contextInfo"):
            continue
        try:
            ctx = value.contextInfo
            if ctx and ctx.ListFields():
                return ctx
        except Exception:
            continue

    # Also check top-level contextInfo (some message types place it there).
    top_ctx = getattr(message, "contextInfo", None)
    if top_ctx:
        try:
            if top_ctx.ListFields():
                return top_ctx
        except AttributeError:
            # Not a populated protobuf message; treat as absent.
            pass

    return None


def extract_text_and_caption(message: WaMessageType) -> tuple[str | None, str | None]:
    text: str | None = None
    caption: str | None = None

    if message.conversation:
        text = message.conversation
    elif message.extendedTextMessage.ListFields():
        text = message.extendedTextMessage.text or None

    if message.imageMessage.ListFields():
        caption = message.imageMessage.caption or None
    elif message.videoMessage.ListFields():
        caption = message.videoMessage.caption or None
    elif message.documentMessage.ListFields():
        caption = message.documentMessage.caption or None

    return text, caption


def apply_media(
    unified_msg: UnifiedMessage,
    message: WaMessageType,
) -> None:
    # Neonize's download_any only checks top-level media fields. Keep the
    # same unwrapped body we used to identify the attachment.
    native_payload = {"wa_message": message}
    media_msg_id = unified_msg.id

    if message.imageMessage.ListFields():
        mime = message.imageMessage.mimetype or "image/jpeg"
        unified_msg.photo = UnifiedMedia(
            type="PHOTO",
            id=media_id(media_msg_id, "photo"),
            mime_type=mime,
            native_obj=native_payload,
            size_bytes=message.imageMessage.fileLength or None,
        )
    if message.stickerMessage.ListFields():
        mime = message.stickerMessage.mimetype or "image/webp"
        unified_msg.sticker = UnifiedMedia(
            type="STICKER",
            id=media_id(media_msg_id, "sticker"),
            is_animated=bool(message.stickerMessage.isAnimated),
            mime_type=mime,
            native_obj=native_payload,
            size_bytes=message.stickerMessage.fileLength or None,
        )
    if message.videoMessage.ListFields():
        mime = message.videoMessage.mimetype or "video/mp4"
        unified_msg.video = UnifiedMedia(
            type="VIDEO",
            id=media_id(media_msg_id, "video"),
            mime_type=mime,
            native_obj=native_payload,
        )
    if message.audioMessage.ListFields():
        mime = message.audioMessage.mimetype or "audio/ogg"
        if bool(message.audioMessage.PTT):
            unified_msg.voice = UnifiedMedia(
                type="VOICE",
                id=media_id(media_msg_id, "voice"),
                mime_type=mime,
                native_obj=native_payload,
                size_bytes=message.audioMessage.fileLength or None,
            )
        else:
            unified_msg.audio = UnifiedMedia(
                type="AUDIO",
                id=media_id(media_msg_id, "audio"),
                mime_type=mime,
                native_obj=native_payload,
                size_bytes=message.audioMessage.fileLength or None,
            )
    if message.documentMessage.ListFields():
        mime = message.documentMessage.mimetype or "application/octet-stream"
        unified_msg.document = UnifiedMedia(
            type="DOCUMENT",
            id=media_id(media_msg_id, "document"),
            mime_type=mime,
            native_obj=native_payload,
            size_bytes=message.documentMessage.fileLength or None,
        )


def resolve_mentions_and_text(
    context_info: ContextInfoType | None,
    source_text: str,
    *,
    resolve_user: Callable[[str], UnifiedUser | None] | None = None,
) -> tuple[str, list[UnifiedMessageEntity]]:
    """Normalize raw LID/JID mention tokens in text and build resolved mention entities."""
    entities: list[UnifiedMessageEntity] = []
    if not context_info:
        return source_text, entities

    updated_text = source_text
    for mentioned_jid in context_info.mentionedJID:
        raw_norm = normalize_jid_identity(mentioned_jid)
        raw_local = extract_local_user_id(mentioned_jid)
        resolved = resolve_user(mentioned_jid) if resolve_user else None

        if resolved is not None:
            user = resolved
            canonical_local = resolved.username or extract_local_user_id(str(resolved.id))
            if raw_local and canonical_local and raw_local != canonical_local and updated_text:
                updated_text = replace_mention_token(updated_text, raw_local, canonical_local)
            mention_token = canonical_local or raw_local or str(resolved.id)
        else:
            mention_token = raw_local or raw_norm
            user = UnifiedUser(
                id=raw_norm or raw_local or mentioned_jid,
                username=raw_local or None,
                first_name=raw_local or raw_norm or mentioned_jid,
                is_self=False,
            )

        token = f"@{mention_token}" if mention_token else ""
        offset = updated_text.find(token) if token else -1
        length = len(token) if offset >= 0 else 0
        entities.append(
            UnifiedMessageEntity(
                type="MENTION",
                offset=max(offset, 0),
                length=length,
                user=user,
            )
        )
    return updated_text, entities


def build_entities_from_context(
    context_info: ContextInfoType | None,
    source_text: str,
    *,
    resolve_user: Callable[[str], UnifiedUser | None] | None = None,
) -> list[UnifiedMessageEntity]:
    _, entities = resolve_mentions_and_text(context_info, source_text, resolve_user=resolve_user)
    return entities


def build_text_caption_entities(
    context_info: ContextInfoType | None,
    text: str | None,
    caption: str | None,
    *,
    resolve_user: Callable[[str], UnifiedUser | None] | None = None,
) -> tuple[list[UnifiedMessageEntity], list[UnifiedMessageEntity]]:
    text_entities = build_entities_from_context(context_info, text or "", resolve_user=resolve_user)
    caption_entities = build_entities_from_context(context_info, caption or "", resolve_user=resolve_user)

    # Keep Telegram-like separation: entities map to text, caption_entities map to captions.
    if text:
        caption_entities = []
    elif caption:
        text_entities = []

    return text_entities, caption_entities


_STRIP_MEDIA_FIELDS: dict[str, tuple[str, ...]] = {
    "audioMessage": ("contextInfo", "streamingSidecar", "waveform"),
    "imageMessage": (
        "JPEGThumbnail",
        "contextInfo",
        "firstScanSidecar",
        "scansSidecar",
        "thumbnailDirectPath",
        "thumbnailSHA256",
        "thumbnailEncSHA256",
        "interactiveAnnotations",
        "annotations",
    ),
    "stickerMessage": ("pngThumbnail", "contextInfo", "firstFrameSidecar"),
    "documentMessage": (
        "JPEGThumbnail",
        "contextInfo",
        "thumbnailDirectPath",
        "thumbnailSHA256",
        "thumbnailEncSHA256",
    ),
}


def _extract_downloadable_wa_message(unified_msg: UnifiedMessage) -> WaMessageType | None:
    handles: list[UnifiedMedia] = [
        handle
        for handle in (unified_msg.voice, unified_msg.audio, unified_msg.photo, unified_msg.sticker)
        if handle is not None
    ]
    if is_inline_image(unified_msg.document):
        assert unified_msg.document is not None
        handles.append(unified_msg.document)
    if not handles:
        return None

    source_wa: WaMessageType | None = None
    for handle in handles:
        payload = handle.native_obj
        if isinstance(payload, dict):
            candidate = payload.get("wa_message")
        else:
            candidate = payload
        if isinstance(candidate, WaMessage):
            source_wa = candidate
            break
    if source_wa is None:
        return None

    compact = WaMessage()
    copied_any = False
    for field_name, strip_fields in _STRIP_MEDIA_FIELDS.items():
        if field_name == "documentMessage" and not is_inline_image(unified_msg.document):
            continue
        source_sub = getattr(source_wa, field_name, None)
        if source_sub is None or not source_sub.ListFields():
            continue
        target_sub = getattr(compact, field_name)
        target_sub.CopyFrom(source_sub)
        known_fields = target_sub.DESCRIPTOR.fields_by_name
        for strip_name in strip_fields:
            if strip_name in known_fields:
                target_sub.ClearField(strip_name)
        copied_any = True

    return compact if copied_any else None


def serialize_media_descriptor(unified_msg: UnifiedMessage) -> bytes | None:
    """Serialize compact WhatsApp media download pointers (never media bytes or thumbnails)."""
    compact_wa = _extract_downloadable_wa_message(unified_msg)
    if compact_wa is None:
        return None
    wa_bytes = compact_wa.SerializeToString()
    if not wa_bytes:
        return None

    sender = unified_msg.from_user
    envelope = {
        "v": 1,
        "chat_type": unified_msg.chat.type,
        "chat_title": unified_msg.chat.title,
        "sender_id": str(sender.id) if sender else "",
        "sender_username": sender.username if sender else None,
        "sender_name": sender.first_name if sender else "",
        "sender_is_self": bool(sender.is_self) if sender else False,
        "date": float(unified_msg.date or 0.0),
        "wa_b64": base64.b64encode(wa_bytes).decode("ascii"),
    }
    return json.dumps(envelope, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def deserialize_media_descriptor(
    raw: bytes,
    *,
    chat_id: str,
    msg_id: str,
) -> UnifiedMessage | None:
    """Reconstruct a UnifiedMessage with downloadable media handles from a persisted descriptor."""
    try:
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict) or data.get("v") != 1:
            return None
        wa_b64 = data.get("wa_b64")
        if not isinstance(wa_b64, str) or not wa_b64:
            return None
        wa_msg = WaMessage()
        wa_msg.ParseFromString(base64.b64decode(wa_b64))
    except Exception:
        return None

    body = unwrap_message(wa_msg)
    norm_chat = normalize_jid_identity(chat_id) or chat_id
    chat_type = str(data.get("chat_type") or ("GROUP" if norm_chat.endswith("@g.us") else "PRIVATE"))
    chat_title = data.get("chat_title") if isinstance(data.get("chat_title"), str) else None
    chat = UnifiedChat(id=norm_chat, title=chat_title, type=chat_type)

    sender_id = str(data.get("sender_id") or "")
    sender_name = (
        str(data.get("sender_name") or "") or extract_local_user_id(sender_id) or sender_id or "unknown"
    )
    sender_username = data.get("sender_username") if isinstance(data.get("sender_username"), str) else None
    from_user = (
        UnifiedUser(
            id=sender_id,
            username=sender_username,
            first_name=sender_name,
            is_self=bool(data.get("sender_is_self")),
        )
        if sender_id
        else None
    )

    text, caption = extract_text_and_caption(body)
    try:
        date = float(data.get("date") or 0.0)
    except (TypeError, ValueError):
        date = 0.0

    unified = UnifiedMessage(
        platform="whatsapp",
        id=str(msg_id),
        chat=chat,
        from_user=from_user,
        text=text,
        caption=caption,
        date=date,
        native_msg=body,
    )
    apply_media(unified, body)
    if not (
        unified.voice
        or unified.audio
        or unified.photo
        or unified.sticker
        or is_inline_image(unified.document)
    ):
        return None
    return unified
