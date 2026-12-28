"""Group-management tool declarations, request policy, and execution."""

import asyncio
import re
from dataclasses import dataclass

from shin_ai.platforms.base import PlatformAdapter
from shin_ai.platforms.models import UnifiedMessage
from shin_ai.utils.context_manager import reply_parent_id, valid_reply_parent
from shin_ai.utils.logger_config import logger

_MESSAGE_ID = {
    "type": "string",
    "description": "Message ID in this chat. If omitted, use the message the user replied to.",
}

GROUP_TOOL_SCHEMAS = {
    name: {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }
    for name, description, properties, required in (
        (
            "pin_group_message",
            "Pin a message in this group or channel. Requires a direct admin request.",
            {"message_id": _MESSAGE_ID},
            [],
        ),
        (
            "unpin_group_message",
            "Unpin a message in this group or channel. Requires a direct admin request.",
            {"message_id": _MESSAGE_ID},
            [],
        ),
        (
            "rename_group",
            "Rename this group or channel. Requires a direct admin request with the new title.",
            {"title": {"type": "string", "description": "Exact new title specified by the requester."}},
            ["title"],
        ),
    )
}


# A model can request a tool, but the command and its arguments come from the triggering message.
_MENTION_PREFIX = re.compile(r"^(?:<@!?[0-9]+>|@[\w.]+)[,:]?\s+")
_PIN_REQUEST = re.compile(r"(?P<verb>pin|unpin)(?:\s+(?P<target>[0-9]{1,20}))?", re.IGNORECASE)
_RENAME_REQUEST = re.compile(
    r"rename(?:\s+(?:the\s+)?(?:group|channel))?\s+to\s+(?P<title>.+)",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class GroupRequest:
    tool: str
    title: str | None = None
    message_id: int | None = None


def _group_request(platform: PlatformAdapter, msg: UnifiedMessage) -> GroupRequest | None:
    if msg.chat.type not in {"GROUP", "SUPERGROUP"} or not msg.from_user or msg.from_user.is_self:
        return None
    reply = valid_reply_parent(msg)
    reply_to_bot = bool(reply and reply.from_user and reply.from_user.is_self)
    text = (msg.text or msg.caption or "").strip()
    if not text or len(text) > 320:
        return None
    mention = _MENTION_PREFIX.match(text) if msg.mentioned else None
    if mention:
        if text.startswith("<@") and not any(
            ent.offset == 0 and ent.user and ent.user.is_self for ent in msg.entities
        ):
            return None
        text = text[mention.end() :]
    elif not reply_to_bot:
        return None
    elif msg.is_speculative_reply:
        return None

    rename = _RENAME_REQUEST.fullmatch(text)
    if rename and "rename_group" in platform.supported_group_actions:
        title = rename["title"].strip()
        if 1 <= len(title) <= 100 and "\x00" not in title:
            return GroupRequest("rename_group", title=title)
        return None

    pin = _PIN_REQUEST.fullmatch(text)
    if pin and platform.uses_integer_message_ids:
        tool = f"{pin['verb'].lower()}_group_message"
        target = pin["target"] or reply_parent_id(msg)
        if tool in platform.supported_group_actions and target is not None:
            target = str(target)
            if target.isascii() and target.isdecimal() and 1 <= len(target) <= 20:
                message_id = int(target)
                if 0 < message_id < 2**64:
                    return GroupRequest(tool, message_id=message_id)
    return None


def group_tools_for(platform: PlatformAdapter, msg: UnifiedMessage) -> frozenset[str]:
    request = _group_request(platform, msg)
    return frozenset({request.tool}) if request else frozenset()


def queue_group_action(
    platform: PlatformAdapter, msg: UnifiedMessage, name: str, args: dict
) -> tuple[str, dict | None]:
    request = _group_request(platform, msg)
    if request is None or name != request.tool:
        return "The triggering message must request this exact group action.", None

    if request.title is not None:
        title = args.get("title")
        if not isinstance(title, str) or title.strip() != request.title:
            return "Use the exact title supplied in the triggering message.", None
        action = {"title": request.title}
    else:
        target = args.get("message_id")
        if target is not None:
            if not isinstance(target, (int, str)) or isinstance(target, bool):
                return "Use the message ID supplied in the triggering message or its reply target.", None
            value = str(target).strip()
            if (
                not value.isascii()
                or not value.isdecimal()
                or len(value) > 20
                or int(value) != request.message_id
            ):
                return "Use the message ID supplied in the triggering message or its reply target.", None
        action = {"message_id": request.message_id}

    return "Group action queued.", {"type": "group", "action": name, **action}


async def execute_group_action(platform: PlatformAdapter, msg: UnifiedMessage, action: dict) -> str | None:
    name = action["action"]
    try:
        error, verified = queue_group_action(platform, msg, name, action)
        if verified is None:
            return error
        async with asyncio.timeout(15):
            status = await platform.get_chat_member_status(msg.chat.id, msg.from_user.id)
            if status not in {"OWNER", "ADMINISTRATOR"}:
                return "Only a group owner or administrator can request this change."

            if name == "rename_group":
                await platform.set_chat_title(msg.chat.id, verified["title"])
            else:
                await platform.set_message_pinned(
                    msg.chat.id, verified["message_id"], pinned=name == "pin_group_message"
                )
    except Exception:
        logger.exception("Group action failed (action=%s)", name, extra={"event_name": "action.failed"})
        return f"Could not complete {name}. The platform did not confirm the change."

    logger.info("Group action completed (action=%s)", name, extra={"event_name": "action.group"})
    return None
