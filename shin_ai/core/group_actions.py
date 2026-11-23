"""Group-management tool declarations, request policy, and execution."""

from shin_ai.platforms.base import PlatformAdapter
from shin_ai.platforms.models import UnifiedMessage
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


def group_tools_for(platform: PlatformAdapter, msg: UnifiedMessage) -> frozenset[str]:
    if msg.chat.type not in {"GROUP", "SUPERGROUP"} or not msg.from_user or msg.from_user.is_self:
        return frozenset()
    if msg.is_speculative_reply:
        return frozenset()

    reply = msg.reply_to_message
    reply_to_bot = bool(reply and reply.from_user and reply.from_user.is_self)
    if not msg.mentioned and not reply_to_bot:
        return frozenset()
    return platform.supported_group_actions


def queue_group_action(
    platform: PlatformAdapter, msg: UnifiedMessage, name: str, args: dict
) -> tuple[str, dict | None]:
    if name not in group_tools_for(platform, msg):
        return "This group tool is unavailable for this request.", None

    if name == "rename_group":
        title = args.get("title")
        if not isinstance(title, str) or not 1 <= len(title.strip()) <= 100:
            return "The new title must have 1 to 100 characters.", None
        title = title.strip()
        if title not in (msg.text or msg.caption or "") or "\x00" in title:
            return "Use the exact title supplied in the triggering message.", None
        action = {"title": title}
    else:
        message_id = args.get("message_id")
        if message_id is None:
            message_id = msg.reply_to_message_id or (
                msg.reply_to_message.id if msg.reply_to_message else None
            )
        if not isinstance(message_id, (int, str)) or isinstance(message_id, bool):
            return "A message ID or a reply target is required.", None
        message_id = str(message_id).strip()
        if not 1 <= len(message_id) <= 128 or any(char.isspace() or char == "\x00" for char in message_id):
            return "Invalid message ID.", None
        if platform.uses_integer_message_ids:
            if not message_id.isascii() or not message_id.isdecimal() or len(message_id) > 20:
                return "Invalid numeric message ID.", None
            message_id = int(message_id)
        action = {"message_id": message_id}

    return "Group action queued.", {"type": "group", "action": name, **action}


async def execute_group_action(platform: PlatformAdapter, msg: UnifiedMessage, action: dict) -> str | None:
    name = action["action"]
    try:
        if name not in group_tools_for(platform, msg):
            return "Group management is unavailable for this request."
        status = await platform.get_chat_member_status(msg.chat.id, msg.from_user.id)
        if status not in {"OWNER", "ADMINISTRATOR"}:
            return "Only a group owner or administrator can request this change."

        if name == "rename_group":
            await platform.set_chat_title(msg.chat.id, action["title"])
        else:
            await platform.set_message_pinned(
                msg.chat.id, action["message_id"], pinned=name == "pin_group_message"
            )
    except Exception:
        logger.exception("Group action failed (action=%s)", name, extra={"event_name": "action.failed"})
        return f"Could not complete {name}. The platform did not confirm the change."

    logger.info("Group action completed (action=%s)", name, extra={"event_name": "action.group"})
    return None
