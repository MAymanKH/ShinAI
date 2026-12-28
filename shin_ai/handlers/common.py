import logging
import random
from collections.abc import Callable

from shin_ai.platforms.models import UnifiedMessage
from shin_ai.services.replies import (
    check_and_clear_next_message_watch,
    check_reply_chain,
    record_incoming_chat_activity,
)
from shin_ai.settings import get_settings
from shin_ai.utils.context_manager import reply_parent_id
from shin_ai.utils.logger_config import bind_log_context, content_preview, logger

SUPPORTED_CHAT_TYPES = {"PRIVATE", "GROUP", "SUPERGROUP"}

# Pyrogram runs at most one matching handler per group, so a command handler
# sharing group 0 with the catch-all chat handler never fires. Commands claim
# the update from an earlier group and stop propagation there.
COMMAND_HANDLER_GROUP = -2


def _message_text(msg: UnifiedMessage) -> str:
    return (msg.text or msg.caption or "").strip()


def _has_supported_media(msg: UnifiedMessage) -> bool:
    return bool(
        msg.photo or msg.sticker or msg.voice or msg.audio or msg.video or msg.animation or msg.document
    )


def is_supported_chat(msg: UnifiedMessage) -> bool:
    if not msg.chat:
        return False
    return str(msg.chat.type).upper() in SUPPORTED_CHAT_TYPES


def is_system_broadcast(msg: UnifiedMessage) -> bool:
    if msg.platform != "whatsapp":
        return False
    return str(msg.chat.id).lower() == "status@broadcast"


def should_record_context(msg: UnifiedMessage) -> bool:
    if not msg.from_user or msg.from_user.is_self:
        return False
    if not is_supported_chat(msg):
        return False
    if is_system_broadcast(msg):
        return False
    return True


async def should_respond_to_message(
    msg: UnifiedMessage,
    *,
    coordination_scope: str | None = None,
    debug_hook: Callable[[str, str], None] | None = None,
) -> bool:
    def _debug(reason: str) -> None:
        text = _message_text(msg)
        if debug_hook:
            debug_hook(reason, text)
        if logger.isEnabledFor(logging.DEBUG):
            with bind_log_context(
                platform=msg.platform,
                chat_id=msg.chat.id if msg.chat else None,
                message_id=msg.id,
                user_id=msg.from_user.id if msg.from_user else None,
            ):
                logger.debug(
                    "Trigger decision (reason=%s text=%r)",
                    reason,
                    content_preview(text),
                    extra={"event_name": "ingress.decision", "event_fields": {"reason": reason}},
                )

    if not msg.from_user or msg.from_user.is_self:
        _debug("skip:self_or_missing_sender")
        return False

    if not is_supported_chat(msg):
        _debug("skip:unsupported_chat")
        return False

    if is_system_broadcast(msg):
        _debug("skip:system_broadcast")
        return False

    text = _message_text(msg)
    if not text and not _has_supported_media(msg):
        _debug("skip:no_text_no_supported_media")
        return False

    record_incoming_chat_activity(
        msg.platform,
        msg.chat.id,
        coordination_scope=coordination_scope,
        thread_id=msg.chat.thread_id,
    )

    is_next = await check_and_clear_next_message_watch(
        msg.platform,
        msg.chat.id,
        coordination_scope=coordination_scope,
        thread_id=msg.chat.thread_id,
    )

    if str(msg.chat.type).upper() == "PRIVATE":
        if text.startswith("/"):
            _debug("skip:private_command")
            return False
        _debug("pass:private")
        return True

    is_bot_reply = await check_reply_chain(
        msg,
        coordination_scope=coordination_scope,
    )
    msg.replies_to_bot = is_bot_reply

    if is_next and not (reply_parent_id(msg) is not None or msg.mentioned):
        msg.is_speculative_reply = True
        _debug("pass:speculative_next_message")
        return True

    if not text:
        if is_bot_reply:
            _debug("pass:reply_chain_media")
            return True
        if msg.mentioned:
            _debug("pass:mentioned_media")
            return True
        _debug("skip:media_without_reply_chain")
        return False

    if "يالبوت" in text and text.count("يالبوت") > text.count("يالبوتة"):
        _debug("pass:keyword")
        return True

    if msg.mentioned:
        _debug("pass:mentioned")
        return True

    if is_bot_reply:
        _debug("pass:reply_chain")
        return True

    if random.random() < get_settings().random_trigger_probability:
        _debug("pass:random")
        return True

    _debug("skip:no_trigger")
    return False
