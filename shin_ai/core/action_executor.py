"""
Action Executor Module

Executes AI-triggered actions (reactions, stickers, text messages, moderation).
Actions arrive as:
  - A plain text string (split on '---' in handler.py for multi-message support)
  - A list of pending_action dicts queued by the tool-calling loop
    (send_reaction / send_sticker / moderate_user tool calls)
"""

import asyncio
import random
from dataclasses import dataclass

from shin_ai.core.group_actions import execute_group_action
from shin_ai.data.loader import (
    TELEGRAM_STICKER_TO_DESCRIPTION,
    WHATSAPP_STICKER_TO_DESCRIPTION,
)
from shin_ai.platforms.base import PlatformAdapter
from shin_ai.platforms.models import UnifiedMessage, UnifiedUser
from shin_ai.services.replies import get_incoming_chat_activity, save_reply
from shin_ai.utils.context_manager import (
    add_bot_message_to_context_async,
    same_message_scope,
    valid_reply_parent,
)
from shin_ai.utils.logger_config import content_preview, logger

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ActionExecutionResult:
    errors: list[str]
    completed_actions: list[dict]


async def execute_text_messages(
    platform: PlatformAdapter,
    msg: UnifiedMessage,
    messages: list,
    default_reply_to_id: int | str,
) -> list[str]:
    """Send the plain-text messages produced by the AI (split from '---').

    `messages` is a list of (text, tag_target) pairs as returned by
    `response_policy.split_reply_messages` (older callers may still pass bare
    strings — those are treated as having no tag).

    Per-message reply targeting: any message may have been decorated by the
    model with a leading `[REPLY_TO:message_id]` tag to reply to ANY message
    from the chat history — including the very first message of the response.

    Resolution precedence per message:
      1. An explicit tag on that message (if valid for the platform).
      2. Index 0 with no tag -> the triggering message (default_reply_to_id).
      3. Index > 0 with no tag -> no explicit reply target (natural
         follow-on message).

    WhatsApp's untagged first output uses the freshly ingested native event;
    explicit targets are resolved through the adapter's raw-message cache.
    """
    # Normalize to (text, tag_target) pairs; bare strings from older call
    # sites are treated as (text, None).
    pairs: list[tuple[str, str | None]] = [(m, None) if isinstance(m, str) else m for m in messages]

    sent_messages: list[str] = []
    scope = getattr(platform, "coordination_scope", None)
    active_reply_target = _normalize_reply_target(platform, default_reply_to_id)
    activity_seq = get_incoming_chat_activity(
        platform.platform_name,
        msg.chat.id,
        coordination_scope=scope,
        thread_id=msg.chat.thread_id,
    )

    for idx, (text, tag_target) in enumerate(pairs):
        if not text:
            continue

        if idx > 0:
            delay = _human_inter_message_delay(text)
            logger.debug(
                "Inter-message delay: %.2fs",
                delay,
                extra={"event_name": "response.delay"},
            )
            try:
                await platform.send_chat_action(msg.chat.id, "typing")
            except Exception as error:
                # Cosmetic only; never let a presence hiccup drop the message.
                logger.debug("Could not refresh typing indicator: %s", error)
            await asyncio.sleep(delay)

        reply_to_id = None
        target_source = "none"
        if tag_target is not None:
            target_source = "model"
            reply_to_id = _normalize_reply_target(platform, tag_target)
            if reply_to_id is None:
                logger.warning(
                    "[%s] Ignoring invalid [REPLY_TO] target %r for chat=%s",
                    platform.platform_name,
                    tag_target,
                    msg.chat.id,
                )
        elif idx == 0:
            target_source = "trigger"
            reply_to_id = _normalize_reply_target(platform, default_reply_to_id)
        elif active_reply_target is not None:
            current_activity = get_incoming_chat_activity(
                platform.platform_name,
                msg.chat.id,
                coordination_scope=scope,
                thread_id=msg.chat.thread_id,
            )
            if current_activity != activity_seq:
                target_source = "reanchored"
                reply_to_id = active_reply_target

        requested_target = reply_to_id
        try:
            if msg.chat.thread_id is not None:
                sent_id = await platform.send_thread_message(
                    msg.chat.id, msg.chat.thread_id, text, reply_to_id
                )
            elif (
                platform.prefers_native_reply
                and tag_target is None
                and (idx == 0 or (reply_to_id is not None and str(reply_to_id) == str(msg.id)))
            ):
                sent_id = await platform.reply_to_message(msg, text)
            else:
                sent_id, reply_to_id = await platform.send_message_with_target(msg.chat.id, text, reply_to_id)
            if sent_id:
                sent_messages.append(text)
                if reply_to_id is not None:
                    active_reply_target = reply_to_id
                activity_seq = get_incoming_chat_activity(
                    platform.platform_name,
                    msg.chat.id,
                    coordination_scope=scope,
                    thread_id=msg.chat.thread_id,
                )
                logger.info(
                    "Response sent (part=%d/%d chat=%s sent=%s reply_to=%s target_source=%s text=%r)",
                    idx + 1,
                    len(pairs),
                    msg.chat.id,
                    sent_id,
                    reply_to_id or "none",
                    target_source,
                    content_preview(text),
                    extra={
                        "event_name": "response.sent",
                        "event_fields": {
                            "part": idx + 1,
                            "parts": len(pairs),
                            "sent_id": sent_id,
                            "requested_target": requested_target,
                            "reply_to": reply_to_id,
                            "target_source": target_source,
                        },
                    },
                )
                await save_reply(
                    msg.chat.id,
                    sent_id,
                    platform.platform_name,
                    coordination_scope=platform.coordination_scope,
                    thread_id=msg.chat.thread_id,
                    reply_to_id=reply_to_id,
                )
                await _record_outgoing_context(
                    platform=platform,
                    msg=msg,
                    sent_id=sent_id,
                    text_content=text,
                    reply_to_id=reply_to_id,
                )
        except Exception as e:
            logger.error(
                "Text reply failed (chat=%s part=%d/%d requested_target=%s source=%s): %s",
                msg.chat.id,
                idx + 1,
                len(pairs),
                requested_target,
                target_source,
                e,
            )
    return sent_messages


async def execute_pending_actions(
    platform: PlatformAdapter,
    msg: UnifiedMessage,
    pending_actions: list[dict],
    default_reply_to_id: int | str,
) -> ActionExecutionResult:
    """Execute action dicts queued during the AI's tool-calling loop.

    Each dict has a 'type' key. Group and moderation failures are available to the caller.
    """
    if not pending_actions:
        return ActionExecutionResult([], [])

    action_errors: list[str] = []
    completed_actions: list[dict] = []
    group_action_attempted = False

    for action in pending_actions:
        action_type = action.get("type")

        if action_type == "reaction":
            if await _execute_reaction(platform, msg, action):
                completed_actions.append(action)

        elif action_type == "sticker":
            if await _execute_sticker(platform, msg, action, default_reply_to_id):
                completed_actions.append(action)

        elif action_type in {"moderation", "group"}:
            if action_type == "group":
                if group_action_attempted:
                    continue
                group_action_attempted = True
            execute = execute_group_action if action_type == "group" else _execute_mod_action
            error = await execute(platform, msg, action)
            if error:
                action_errors.append(error)
            else:
                completed_actions.append(action)

        elif action_type == "memory_update":
            # Internal learned-memory writes commit only after reply delivery in handler.py.
            continue

        else:
            logger.warning("Unknown pending action type: %r", action_type)

    return ActionExecutionResult(action_errors, completed_actions)


# ---------------------------------------------------------------------------
# Internal helpers — reactions
# ---------------------------------------------------------------------------


async def _execute_reaction(
    platform: PlatformAdapter,
    msg: UnifiedMessage,
    action: dict,
) -> bool:
    emoji = action.get("emoji", "")
    if not emoji:
        return False

    # Resolve the target message ID: use the tool-specified one if present,
    # otherwise fall back to the triggering message.
    raw_id = action.get("message_id")
    message_id = msg.id if raw_id is None else _normalize_reply_target(platform, raw_id)
    if message_id is None:
        return False

    try:
        await platform.react(msg.chat.id, message_id, emoji)
        logger.info(
            "Reaction sent — target=%s emoji=%s",
            message_id,
            emoji,
            extra={"event_name": "action.reaction"},
        )
        return True
    except Exception as e:
        logger.error("Reaction failed on %s: %s", platform.platform_name, e)
        return False


# ---------------------------------------------------------------------------
# Internal helpers — stickers
# ---------------------------------------------------------------------------


async def _execute_sticker(
    platform: PlatformAdapter,
    msg: UnifiedMessage,
    action: dict,
    default_reply_to_id: int | str,
) -> bool:
    sticker_id = action.get("sticker_id", "")
    if not sticker_id:
        return False

    if not platform.supports_stickers:
        logger.info("Platform %s doesn't support stickers. Dropping.", platform.platform_name)
        return False

    # Some adapters expect a prefixed identifier; normalise if the model omitted it.
    prefix = platform.sticker_id_prefix
    if prefix and not sticker_id.lower().startswith(prefix.lower()):
        sticker_id = f"{prefix}{sticker_id}"

    raw_reply = action.get("reply_to_message_id")
    reply_to_id = _normalize_reply_target(platform, raw_reply or default_reply_to_id)

    try:
        sent_id = await platform.send_sticker(msg.chat.id, sticker_id, reply_to_id)
        if sent_id:
            logger.info(
                "Sticker sent — sent_id=%s reply_to=%s",
                sent_id,
                reply_to_id or "none",
                extra={"event_name": "action.sticker"},
            )
            await save_reply(
                msg.chat.id,
                sent_id,
                platform.platform_name,
                coordination_scope=platform.coordination_scope,
                thread_id=msg.chat.thread_id,
                reply_to_id=reply_to_id,
            )
            await _record_outgoing_context(
                platform=platform,
                msg=msg,
                sent_id=sent_id,
                text_content=None,
                reply_to_id=reply_to_id,
                media_type="sticker",
            )
            return True
    except Exception as e:
        logger.error("Sticker failed: %s", e)
    return False


# ---------------------------------------------------------------------------
# Internal helpers — moderation
# ---------------------------------------------------------------------------


async def _execute_mod_action(
    platform: PlatformAdapter,
    msg: UnifiedMessage,
    action: dict,
) -> str | None:
    mod_action = action.get("action", "")
    if not mod_action:
        return "MODERATION FAILED: No action was specified."
    if mod_action not in {"unban", "add", "kick", "ban", "mute", "unmute"}:
        return f"MODERATION FAILED: Unsupported action '{mod_action}'."

    target_username = action.get("target_username")
    target_message_id = action.get("target_message_id")

    if mod_action in ("unban", "add") and not target_username:
        return f"{mod_action.upper()} FAILED: A username is required."
    if target_username is not None and target_message_id is not None:
        return f"{mod_action.upper()} FAILED: Specify one target."

    try:
        target = await _resolve_mod_target(platform, msg, target_username, target_message_id)
    except Exception as error:
        logger.warning("Moderation target lookup failed: %s", error)
        target = None
    if not target or target.is_self:
        return f"{mod_action.upper()} FAILED: Could not determine who to {mod_action}."

    if mod_action in ("unban", "add"):
        try:
            if mod_action == "unban":
                await platform.unban_chat_member(msg.chat.id, target.id)
            else:  # add
                link = await platform.create_chat_invite_link(msg.chat.id)
                if not link:
                    return "ADD FAILED: The platform did not create an invite link."
                await platform.send_message(target.id, f"You've been invited: {link}")
        except Exception as e:
            return f"{mod_action.upper()} FAILED: {e}"

        logger.info(
            "Moderation action completed — action=%s target=%s",
            mod_action,
            target.id,
            extra={"event_name": "action.moderation"},
        )
        return None

    try:
        status = await platform.get_chat_member_status(msg.chat.id, target.id)
        if status in ("ADMINISTRATOR", "OWNER"):
            return f"{mod_action.upper()} FAILED: Target is an admin/owner."

        if status not in ("MEMBER", "RESTRICTED"):
            return f"{mod_action.upper()} FAILED: Could not verify target membership."

        if mod_action == "kick":
            await platform.kick_chat_member(msg.chat.id, target.id)
        elif mod_action == "ban":
            await platform.ban_chat_member(msg.chat.id, target.id)
        elif mod_action == "mute":
            if not platform.supports_member_restrictions:
                return f"MUTE FAILED: Platform {platform.platform_name} does not support per-user mute."
            await platform.restrict_chat_member(msg.chat.id, target.id, False)
        elif mod_action == "unmute":
            if not platform.supports_member_restrictions:
                return f"UNMUTE FAILED: Platform {platform.platform_name} does not support per-user unmute."
            await platform.restrict_chat_member(msg.chat.id, target.id, True)

        logger.info(
            "Moderation action completed — action=%s target=%s",
            mod_action,
            target.id,
            extra={"event_name": "action.moderation"},
        )
        return None
    except Exception as e:
        return f"{mod_action.upper()} FAILED: {e}"


async def _resolve_mod_target(
    platform: PlatformAdapter,
    msg: UnifiedMessage,
    ai_specified_username: str | None,
    target_message_id: int | str | None,
) -> UnifiedUser | None:
    if ai_specified_username is not None:
        if not isinstance(ai_specified_username, str):
            return None
        clean = ai_specified_username.strip().lstrip("@")
        if not clean:
            return None
        return await platform.get_user_by_username(clean)

    if target_message_id is not None:
        if isinstance(target_message_id, bool) or not isinstance(target_message_id, (int, str)):
            return None
        if not str(target_message_id).strip():
            return None
        target = await platform.get_message(msg.chat.id, target_message_id)
        if target and str(target.id) == str(target_message_id) and same_message_scope(target, msg):
            return target.from_user
        return None

    for ent in msg.entities + msg.caption_entities:
        if ent.type in ("MENTION", "TEXT_MENTION"):
            if ent.user and not ent.user.is_self:
                return ent.user

    reply_parent = valid_reply_parent(msg)
    if reply_parent and reply_parent.from_user and not reply_parent.from_user.is_self:
        return reply_parent.from_user

    if msg.from_user:
        return msg.from_user
    return None


# ---------------------------------------------------------------------------
# Internal helpers — context / memory
# ---------------------------------------------------------------------------


async def _record_outgoing_context(
    platform: PlatformAdapter,
    msg: UnifiedMessage,
    sent_id: int | str,
    text_content: str | None,
    reply_to_id: int | str | None,
    media_type: str | None = None,
) -> None:
    if not platform.persists_chat_history:
        return
    try:
        bot_user = await platform.get_bot_user()
        reply_to_user_id = None
        if reply_to_id and msg.from_user and str(reply_to_id) == str(msg.id):
            reply_to_user_id = msg.from_user.id
        await add_bot_message_to_context_async(
            platform=platform.platform_name,
            chat_id=msg.chat.id,
            msg_id=sent_id,
            text=text_content,
            bot_user=bot_user,
            reply_to_id=reply_to_id,
            reply_to_user_id=reply_to_user_id,
            media_type=media_type,
            coordination_scope=platform.coordination_scope,
            thread_id=msg.chat.thread_id,
            uses_integer_message_ids=platform.uses_integer_message_ids,
        )
    except Exception as e:
        logger.debug("Failed to record outgoing context: %s", e)


async def save_interaction_memory(
    platform: str,
    msg: UnifiedMessage,
    messages: list[str],
    completed_actions: list[dict],
    original_prompt: str,
    reply_text: str,
    memory_saver=None,
    *,
    trigger: str | None = None,
) -> None:
    if not messages and not completed_actions:
        return

    # Anonymous / channel-posted senders have no from_user. Reading through it
    # raised AttributeError inside the broad handler below, so the interaction
    # was silently dropped and reported as a save failure.
    if msg.from_user is None:
        logger.debug(
            "Not saving memory: message has no sender (chat=%s msg=%s)",
            msg.chat.id,
            msg.id,
        )
        return

    if memory_saver is None:
        from shin_ai.utils.memory import save_memory as memory_saver

    short_context = reply_text.strip()

    mem_parts = list(messages)  # text messages first
    deliveries = {"text"} if any(messages) else set()

    for action in completed_actions:
        action_type = action.get("type")
        if action_type in {"reaction", "sticker", "moderation", "group"}:
            deliveries.add(action_type)
        if action_type == "reaction":
            mem_parts.append(f"[Reacted: {action.get('emoji', '')}]")
        elif action_type == "sticker":
            sid = action.get("sticker_id", "")
            if platform == "whatsapp":
                desc = WHATSAPP_STICKER_TO_DESCRIPTION.get(sid, "Unknown Sticker")
            else:
                desc = TELEGRAM_STICKER_TO_DESCRIPTION.get(sid, "Unknown Sticker")
            mem_parts.append(f"[Sent Sticker: {desc}]")
        elif action_type == "group":
            mem_parts.append(f"[Group action: {action['action']}]")
        elif action_type == "moderation":
            target = action.get("target_username") or "the reply target"
            mem_parts.append(f"[Action: {action.get('action', '')} on {target}]")

    final_memory = " ".join(part for part in mem_parts if part)

    await memory_saver(
        platform=platform,
        user_id=msg.from_user.id,
        username=msg.from_user.username,
        display_name=msg.from_user.full_name,
        prompt=original_prompt,
        response=final_memory,
        context=short_context,
        chat_id=msg.chat.id,
        chat_title=msg.chat.title or "Private Chat",
        chat_type=msg.chat.type,
        guild_id=msg.chat.guild_id,
        guild_name=msg.chat.guild_name,
        trigger=trigger,
        deliveries=",".join(sorted(deliveries)),
    )


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------


def _normalize_reply_target(
    platform: PlatformAdapter,
    reply_to_id: int | str | None,
) -> int | str | None:
    if isinstance(reply_to_id, bool) or not isinstance(reply_to_id, (int, str)):
        return None
    if isinstance(reply_to_id, str) and not reply_to_id.strip():
        return None

    if platform.uses_integer_message_ids:
        if isinstance(reply_to_id, int):
            return reply_to_id
        if len(reply_to_id) <= 20 and reply_to_id.isascii() and reply_to_id.isdecimal():
            return int(reply_to_id)
        logger.warning(
            "Ignoring non-numeric target id '%s' for platform %s",
            reply_to_id,
            platform.platform_name,
        )
        return None

    return str(reply_to_id)


def _human_inter_message_delay(text: str) -> float:
    """Return a realistic inter-message delay based on text length.

    ~8–9 chars/sec for phone typing, with Gaussian jitter.
    """
    chars = len(text)
    if chars == 0:
        return random.uniform(0.5, 1.0)
    base = chars / random.uniform(8, 9)
    jitter = random.gauss(0, 0.3)
    return max(0.5, min(base + jitter, 25.0))
