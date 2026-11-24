"""
Core Handler Module

Universal message handler logic for ShinAI, agnostic of platform.
"""

import asyncio
import hashlib
import os
import random
import re as _re
import time
from collections.abc import Sequence
from dataclasses import dataclass

from shin_ai.coordination.runtime import get_coordination_store
from shin_ai.core.action_executor import (
    execute_pending_actions,
    execute_text_messages,
    save_interaction_memory,
)
from shin_ai.core.interaction_scheduler import InteractionScheduler, SubmissionResult
from shin_ai.core.prompt_builder import (
    build_runtime_context,
    build_target_instructions,
    build_user_prompt,
    get_static_system_prompt,
)
from shin_ai.core.provider_router import call_ai_provider
from shin_ai.core.request_context import bind_media_tool_budget, reset_request_context
from shin_ai.core.response_policy import (
    is_trivial_message,
    parse_model_response,
)
from shin_ai.data.loader import PERSONALITY
from shin_ai.platforms.base import PlatformAdapter
from shin_ai.platforms.models import UnifiedMessage
from shin_ai.services.media import extract_prompt
from shin_ai.services.replies import get_reply_chain
from shin_ai.services.request_tracker import RequestStatus, RequestTrace, track_request, track_requests
from shin_ai.services.social import get_social_context
from shin_ai.services.typing import TypingSession, start_typing, stop_typing
from shin_ai.settings import get_settings
from shin_ai.stylers.style_retriever import get_style_examples
from shin_ai.utils.context_manager import get_recent_context_string
from shin_ai.utils.logger_config import bind_log_context, content_preview, logger
from shin_ai.utils.memory import retrieve_memories
from shin_ai.utils.rate_limit import check_group_rate_limit_shared, check_rate_limit_shared


@dataclass(frozen=True, slots=True)
class _AdmittedInteraction:
    platform: PlatformAdapter
    message: UnifiedMessage
    trace: RequestTrace


RequestOutcome = tuple[RequestStatus, str | None]


_interaction_scheduler: InteractionScheduler[_AdmittedInteraction] | None = None
_shutting_down = False

_CAPACITY_MESSAGE = (
    "وصلنا لحد الاستخدام المتاح، فجرّب تاني كمان شوية. البوت ده مجاني ومفتوح المصدر "
    "وبيشتغل على حساب المطوّر الشخصي، فلو حابب تدعمه في تكاليف التشغيل ممكن من هنا: "
    "https://ko-fi.com/MAymanKH\n\n"
    "We’ve reached the usage limit, so please try again in a little while. "
    "This bot is free and open source, with running costs covered by the developer personally. "
    "If you’d like to help cover those costs, you can support them here: https://ko-fi.com/MAymanKH"
)


async def process_message(platform: PlatformAdapter, msg: UnifiedMessage):
    """Deduplicate and admit an interaction without retaining downloaded media."""
    if _shutting_down:
        return

    interaction_id = _interaction_id(platform, msg)
    with bind_log_context(**_message_log_context(platform, msg, interaction_id)):
        claimed, claim = await _claim_event(platform, msg)
        if not claimed:
            logger.debug(
                "Duplicate event ignored",
                extra={"event_name": "interaction.duplicate"},
            )
            return

        _log_interaction_trigger(msg)
        trace = RequestTrace(interaction_id, platform.platform_name, str(msg.chat.id), str(msg.id))
        if _shutting_down:
            result = SubmissionResult(False, "scheduler_shutdown")
            pending_count = 0
        else:
            delay = random.uniform(get_settings().min_delay_seconds, get_settings().max_delay_seconds)
            scheduler = _get_interaction_scheduler()
            result = await scheduler.submit(
                (platform.coordination_scope, str(msg.chat.id)),
                _AdmittedInteraction(platform, msg, trace),
                delay_seconds=delay,
            )
            pending_count = scheduler.pending_count
        if not result.accepted:
            await track_request(trace, "rejected", result.reason)
            if claim is not None:
                key, owner = claim
                try:
                    await get_coordination_store().delete(key, expected_value=owner)
                except Exception as error:
                    logger.warning("Failed to release rejected event claim: %s", error)
            logger.warning(
                "Interaction rejected — reason=%s pending=%d",
                result.reason,
                pending_count,
                extra={
                    "event_name": "interaction.rejected",
                    "event_fields": {"reason": result.reason, "pending": pending_count},
                },
            )
            return
        await track_request(trace, "queued")
        if result.delay_applied > 0.1:
            logger.info(
                "Reply queued — delay=%.2fs",
                result.delay_applied,
                extra={"event_name": "interaction.queued"},
            )


def _interaction_id(platform: PlatformAdapter, msg: UnifiedMessage) -> str:
    raw = f"{platform.coordination_scope}|{msg.chat.id}|{msg.id}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]


def _message_log_context(
    platform: PlatformAdapter,
    msg: UnifiedMessage,
    interaction_id: str,
) -> dict:
    return {
        "interaction_id": interaction_id,
        "platform": platform.platform_name,
        "chat_id": msg.chat.id,
        "message_id": msg.id,
        "user_id": msg.from_user.id if msg.from_user else None,
    }


async def _claim_event(
    platform: PlatformAdapter,
    msg: UnifiedMessage,
) -> tuple[bool, tuple[str, str] | None]:
    raw_key = f"{platform.coordination_scope}|{msg.chat.id}|{msg.id}"
    digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
    key = f"event:{digest}"
    owner = f"{os.getpid()}:{time.monotonic_ns()}"
    try:
        claimed = await get_coordination_store().claim(
            key,
            owner,
            ttl_seconds=get_settings().coordination.event_dedup_ttl_seconds,
        )
        return claimed, (key, owner) if claimed else None
    except Exception as error:
        logger.warning("Event deduplication unavailable; continuing: %s", error)
        return True, None


def _get_interaction_scheduler() -> InteractionScheduler[_AdmittedInteraction]:
    global _interaction_scheduler
    if _interaction_scheduler is None:
        _interaction_scheduler = InteractionScheduler(
            _process_admitted_interaction,
            max_concurrent=get_settings().runtime.max_concurrent_interactions,
            max_pending=get_settings().runtime.max_pending_interactions,
            per_chat_limit=get_settings().runtime.per_chat_queue_size,
            job_ttl_seconds=get_settings().runtime.interaction_ttl_seconds,
            on_error=_log_interaction_error,
            on_drop=_record_interaction_drops,
        )
    return _interaction_scheduler


async def shutdown_interaction_scheduler() -> None:
    global _interaction_scheduler, _shutting_down
    _shutting_down = True
    scheduler = _interaction_scheduler
    if scheduler is not None:
        await scheduler.close(grace_seconds=get_settings().runtime.shutdown_grace_seconds)
    _interaction_scheduler = None


def _log_interaction_error(payload: _AdmittedInteraction, error: BaseException) -> None:
    msg = payload.message
    with bind_log_context(**_message_log_context(payload.platform, msg, payload.trace.request_id)):
        logger.error(
            "Interaction failed: %s",
            error,
            exc_info=(type(error), error, error.__traceback__),
            extra={"event_name": "interaction.failed", "event_fields": {"error_type": type(error).__name__}},
        )


async def _record_interaction_drops(payloads: Sequence[_AdmittedInteraction], reason: str) -> None:
    for payload in payloads:
        with bind_log_context(
            **_message_log_context(payload.platform, payload.message, payload.trace.request_id)
        ):
            logger.warning(
                "Interaction dropped (reason=%s)",
                reason,
                extra={"event_name": "interaction.dropped", "event_fields": {"reason": reason}},
            )
    await track_requests([payload.trace for payload in payloads], "dropped", reason)


def _log_interaction_trigger(msg: UnifiedMessage) -> None:
    user_name = (msg.from_user.username or msg.from_user.first_name) if msg.from_user else "unknown"
    media_hint = ""
    if msg.photo:
        media_hint = " [photo]"
    elif msg.voice:
        media_hint = " [voice]"
    elif msg.audio:
        media_hint = " [audio]"
    elif msg.video:
        media_hint = " [video]"
    elif msg.sticker:
        media_hint = " [sticker]"
    elif msg.document:
        media_hint = " [document]"
    logger.info(
        "Triggered — chat_name=%s user_name=%s type=%s%s text=%r",
        msg.chat.title or msg.chat.type,
        user_name,
        _get_interaction_type(msg).split("(")[0].strip(),
        media_hint,
        content_preview(msg.text or msg.caption or ""),
        extra={"event_name": "interaction.triggered"},
    )


async def _process_admitted_interaction(payload: _AdmittedInteraction) -> None:
    platform = payload.platform
    msg = payload.message
    with (
        bind_log_context(**_message_log_context(platform, msg, payload.trace.request_id)),
        bind_media_tool_budget(),
    ):
        reset_request_context()
        started = time.monotonic()
        try:
            await track_request(payload.trace, "running")
            status, reason = await _run_interaction(platform, msg)
            duration_ms = round((time.monotonic() - started) * 1_000)
            logger.info(
                "Interaction finished (status=%s reason=%s duration_ms=%d)",
                status,
                reason or "-",
                duration_ms,
                extra={
                    "event_name": "interaction.finished",
                    "event_fields": {"status": status, "reason": reason, "duration_ms": duration_ms},
                },
            )
            await track_request(payload.trace, status, reason)
        except asyncio.CancelledError:
            logger.info(
                "Interaction cancelled during shutdown", extra={"event_name": "interaction.cancelled"}
            )
            await track_request(payload.trace, "cancelled", "scheduler_shutdown")
            raise
        except Exception as error:
            await track_request(payload.trace, "failed", type(error).__name__)
            raise
        finally:
            reset_request_context()


async def _run_interaction(platform: PlatformAdapter, msg: UnifiedMessage) -> RequestOutcome:
    if msg.from_user and not await check_rate_limit_shared(
        platform.platform_name,
        msg.from_user.id,
        coordination_scope=platform.coordination_scope,
    ):
        logger.debug(
            "User rate limit hit",
            extra={"event_name": "interaction.rate_limited"},
        )
        return "skipped", "user_rate_limit"
    if msg.chat.type != "PRIVATE" and not await check_group_rate_limit_shared(
        platform.platform_name,
        msg.chat.id,
        coordination_scope=platform.coordination_scope,
    ):
        logger.debug(
            "Group rate limit hit — allowed=%d window=%.0fs",
            get_settings().group_rate_limit_max_responses,
            get_settings().group_rate_limit_window_seconds,
            extra={"event_name": "interaction.rate_limited"},
        )
        return "skipped", "group_rate_limit"

    if is_trivial_message(msg):
        logger.info(
            "Skipped reply — trivial message (laugh/sticker/emoji-only)",
            extra={"event_name": "interaction.trivial"},
        )
        return "skipped", "trivial_message"

    recent_context_section = _get_recent_context(platform, msg)

    prompt = extract_prompt(msg)
    if not await _passes_speculative_preflight(msg, prompt, recent_context_section):
        return "skipped", "speculative_preflight"
    reply_text = await _get_reply_chain_text(platform, msg)
    return await _execute_frozen_message(
        platform=platform,
        msg=msg,
        prompt=prompt,
        reply_text=reply_text,
        recent_context_section=recent_context_section,
        style_examples=await _get_style_examples(prompt),
        social_context_section=await get_social_context(msg, reply_text),
        memory_section=await _get_memory_section(prompt, msg),
        runtime_context=await _build_runtime_context(platform, msg),
        target_instructions=_build_target_instructions(msg),
    )


async def _passes_speculative_preflight(
    msg: UnifiedMessage,
    prompt: str,
    recent_context_section: str,
) -> bool:
    if not _should_use_speculative_reply(msg):
        return True

    bot_identity = PERSONALITY.get("identity", "You are an AI assistant.")
    eval_system = (
        "You are a strict boolean evaluator. "
        "Your task is to determine if the user's message is addressed to you (the AI assistant) or clearly continuing a conversation with you.\n"
        "You recently sent a message, and this is the very next message in the group.\n\n"
        "Rules:\n"
        "1. Output 'YES' if the user explicitly addresses you (using your name from the Bot Context), asks you a question, or says something like 'thanks' or 'haha' in clear direct response to what you just said.\n"
        "2. Output 'NO' if the user addresses someone else by name, responds to another user, or says something completely unrelated to your recent message.\n"
        "3. If in doubt, output 'NO'.\n"
        "You MUST output exactly 'YES' or 'NO' and nothing else.\n\n"
        f"--- BOT CONTEXT ---\n"
        f"{bot_identity}\n"
        f"--- RECENT CHAT HISTORY ---\n"
        f"{recent_context_section}\n"
    )
    eval_prompt = f'User\'s message: "{prompt}"'
    try:
        logger.debug("Running speculative reply pre-flight evaluation...")
        # This is a one-word YES/NO classification that decides whether to stay
        # silent. It does not deserve the full retry/failover budget of a real
        # reply: a single attempt on a short deadline keeps a busy group from
        # roughly doubling its provider calls, and any failure means silence.
        eval_ans, _ = await call_ai_provider(
            msg=msg,
            system_prompt=eval_system,
            prompt=eval_prompt,
            max_retries=1,
            attempt_timeout_seconds=get_settings().ai.preflight_timeout_seconds,
            global_timeout_seconds=get_settings().ai.preflight_timeout_seconds,
        )
        if not eval_ans or "YES" not in eval_ans.strip().upper():
            logger.debug(
                "Pre-flight rejected speculative message", extra={"event_name": "preflight.rejected"}
            )
            return False
        logger.debug("Pre-flight passed", extra={"event_name": "preflight.passed"})
        return True
    except Exception as e:
        logger.error("Pre-flight evaluation failed: %s", e, exc_info=True)
        return False


async def _build_runtime_context(platform: PlatformAdapter, msg: UnifiedMessage) -> str:
    user_status, reply_target_status = await _get_member_statuses(platform, msg)
    runtime_context = build_runtime_context(
        username=msg.from_user.username if msg.from_user else None,
        full_name=msg.from_user.first_name if msg.from_user else "Unknown",
        user_id=msg.from_user.id if msg.from_user else 0,
        user_status=user_status,
        reply_target_status=reply_target_status,
        chat_type=msg.chat.type,
        chat_title=msg.chat.title,
        chat_id=msg.chat.id,
        interaction_type=_get_interaction_type(msg),
    )

    runtime_context += f"\nPLATFORM: You are currently operating on {platform.platform_name.upper()}."

    logger.debug(
        "[%s] Runtime context built — chat=%s user=%s type=%s",
        platform.platform_name,
        msg.chat.id,
        msg.from_user.id if msg.from_user else "?",
        msg.chat.type,
    )
    return runtime_context


def _get_interaction_type(msg: UnifiedMessage) -> str:
    if _is_direct_interaction(msg):
        return "DIRECT INTERACTION (User is talking to YOU)"

    if _should_use_speculative_reply(msg):
        return "SPECULATIVE INTERACTION (You just sent a message. This is the first user message following yours. Respond naturally if it's continuing the convo with you, otherwise ignore completely.)"

    return "RANDOM INTERJECTION (User is NOT talking to you, you are engaging proactively)"


def _build_target_instructions(msg: UnifiedMessage) -> str:
    sender_name = msg.from_user.first_name if msg.from_user else "User"
    return build_target_instructions(
        msg_id=msg.id,
        sender_name=sender_name,
        reply_msg=msg.reply_to_message,
    )


async def _execute_frozen_message(
    platform: PlatformAdapter,
    msg: UnifiedMessage,
    prompt: str,
    reply_text: str,
    recent_context_section: str,
    style_examples: str,
    social_context_section: str,
    memory_section: str,
    runtime_context: str,
    target_instructions: str,
) -> RequestOutcome:
    typing_session: TypingSession | None = None

    # Static system prompt — 100% cacheable, never changes
    system_prompt = get_static_system_prompt()

    # Dynamic context packed into user message
    enriched_prompt = build_user_prompt(
        user_message=prompt,
        style_examples=style_examples,
        social_context_section=social_context_section,
        memory_section=memory_section,
        recent_context_section=recent_context_section,
        runtime_context=runtime_context,
        reply_text=reply_text,
        target_instructions=target_instructions,
    )

    typing_session = await start_typing(platform, msg.chat.id)

    try:
        answer, pending_actions = await call_ai_provider(
            msg=msg,
            system_prompt=system_prompt,
            prompt=enriched_prompt,
            platform=platform,
        )

        if not answer and not pending_actions:
            logger.warning(
                "[%s] AI exhausted attempts for chat=%s user=%s",
                platform.platform_name,
                msg.chat.id,
                msg.from_user.id if msg.from_user else "?",
            )
            if (
                "يالبوت" not in (msg.text or msg.caption or "")
                and not msg.is_speculative_reply
                and not (
                    msg.reply_to_message
                    and msg.reply_to_message.from_user
                    and msg.reply_to_message.from_user.is_self
                )
                and (msg.chat.type == "PRIVATE" or msg.mentioned)
            ):
                await execute_text_messages(
                    platform=platform,
                    msg=msg,
                    messages=[_CAPACITY_MESSAGE],
                    default_reply_to_id=msg.id,
                )
            return "failed", "providers_exhausted"

        # Execute tool-called actions (reactions, stickers, moderation)
        # FIRST — before any text/skip logic so they always run even if
        # the AI chose [SKIP] or produced no text alongside the tool call.
        action_result = await execute_pending_actions(
            platform=platform,
            msg=msg,
            pending_actions=pending_actions,
            default_reply_to_id=msg.id,
        )
        sent_messages: list[str] = []

        response = parse_model_response(answer or "", has_actions=bool(pending_actions))
        if response.skip_token_found and not response.skips_all_text:
            logger.debug("Stripped [SKIP] control token from combined text response")

        if response.filtered_meta_messages:
            logger.debug(
                "Filtered %d action meta-commentary message(s)",
                response.filtered_meta_messages,
            )

        if response.messages:
            delivered = await execute_text_messages(
                platform=platform,
                msg=msg,
                messages=list(response.messages),
                default_reply_to_id=msg.id,
            )
            sent_messages.extend(delivered)

        delivery_failed = len(sent_messages) < len(response.messages) or len(
            action_result.completed_actions
        ) < len(pending_actions)
        if action_result.errors:
            error_context = "\n".join(f"- {err}" for err in action_result.errors)
            error_prompt = (
                "[INTERNAL SYSTEM ERROR - NOT A USER MESSAGE]\n"
                "The following actions failed:\n"
                f"{error_context}\n\n"
                "Respond naturally to the user about this failure. "
                "Use text only when explaining the failure. "
                "Describe the failure in your usual style."
            )

            error_answer, _ = await call_ai_provider(
                msg=msg,
                system_prompt=system_prompt,
                prompt=error_prompt,
            )

            if error_answer and error_answer.strip():
                error_response = parse_model_response(
                    error_answer,
                    has_actions=False,
                )
                if error_response.messages:
                    delivered = await execute_text_messages(
                        platform=platform,
                        msg=msg,
                        messages=list(error_response.messages),
                        default_reply_to_id=msg.id,
                    )
                    sent_messages.extend(delivered)

        # The visible response is complete. Stop typing before slower embedding
        # and database persistence so background work cannot restart the indicator.
        await stop_typing(typing_session)
        typing_session = None

        await save_interaction_memory(
            platform=platform.platform_name,
            msg=msg,
            messages=sent_messages,
            completed_actions=action_result.completed_actions,
            original_prompt=prompt,
            reply_text=reply_text,
            trigger=_direct_trigger(msg)
            or ("follow_up" if _should_use_speculative_reply(msg) else "automatic"),
        )
        if sent_messages or action_result.completed_actions:
            return "delivered", "partial_delivery" if delivery_failed else None
        if delivery_failed:
            return "failed", "delivery_failed"
        return "skipped", "model_skipped"
    finally:
        if typing_session is not None:
            await stop_typing(typing_session)


# ===========================================
# Helper Functions
# ===========================================


async def _get_style_examples(prompt: str) -> str:
    try:
        return "\n".join(await get_style_examples(prompt))
    except Exception as e:
        logger.debug("No style examples retrieved: %s", e)
        return ""


async def _get_reply_chain_text(platform: PlatformAdapter, msg: UnifiedMessage) -> str:
    try:
        reply_chain = await get_reply_chain(msg, platform)
        if reply_chain:
            return (
                "\n\nThe user's message is a reply to a conversation chain (most recent first):\n"
                + "\n".join([f"- {part}" for part in reply_chain])
            )
    except Exception as e:
        logger.error("Error building reply chain: %s", e, exc_info=True)
        if msg.reply_to_message and msg.reply_to_message.from_user:
            return (
                f"\n\nThe user's message is a reply to a previous message from "
                f"{msg.reply_to_message.from_user.username}/{msg.reply_to_message.from_user.first_name} "
                f"that said: {msg.reply_to_message.text}"
            )
    return ""


def _is_direct_interaction(msg: UnifiedMessage) -> bool:
    return _direct_trigger(msg) is not None


def _direct_trigger(msg: UnifiedMessage) -> str | None:
    if msg.chat.type == "PRIVATE":
        return "direct_message"

    text = msg.text or msg.caption or ""
    if "يالبوت" in text or msg.mentioned:
        return "mention"

    if msg.reply_to_message and msg.reply_to_message.from_user and msg.reply_to_message.from_user.is_self:
        return "reply"
    return None


def _should_use_speculative_reply(msg: UnifiedMessage) -> bool:
    return bool(getattr(msg, "is_speculative_reply", False) and not _is_direct_interaction(msg))


async def _get_member_statuses(platform: PlatformAdapter, msg: UnifiedMessage) -> tuple[str, str]:
    user_status = "Unknown"
    reply_target_status = "N/A"

    if msg.chat.type in ["GROUP", "SUPERGROUP"] and msg.from_user:
        user_status = await platform.get_chat_member_status(msg.chat.id, msg.from_user.id)
        if msg.reply_to_message and msg.reply_to_message.from_user:
            reply_target_status = await platform.get_chat_member_status(
                msg.chat.id, msg.reply_to_message.from_user.id
            )

    return user_status, reply_target_status


_MEMORY_RECALL_PATTERN = _re.compile(
    r"\b("
    r"remember|recall|memory|memories|forgot|forget|"
    r"previous|previously|earlier|before|last|yesterday|ago|"
    r"history|past|old|what did|when did|where did|who said|"
    r"did i|did we|have i|have we|my name|who am i|know me"
    r")\b",
    _re.IGNORECASE,
)

_ARABIC_MEMORY_RECALL_TERMS = (
    "فاكر",
    "فكرك",
    "تفتكر",
    "افتكر",
    "نسيت",
    "ذاكرة",
    "اتقال",
    "قلت",
    "قولت",
    "قال",
    "قالت",
    "قولنا",
    "اتكلمنا",
    "كلمنا",
    "قبل",
    "زمان",
    "امبارح",
    "مبارح",
    "النهارده",
    "انهارده",
    "امتى",
    "فين",
    "مين انا",
    "اسمي",
    "تعرفني",
)


def _should_retrieve_memory(prompt: str, msg: UnifiedMessage) -> bool:
    """Cheaply decide whether automatic long-term memory is likely useful."""
    text = (prompt or "").strip()
    if not text:
        return False

    lowered = text.lower()
    if _MEMORY_RECALL_PATTERN.search(lowered):
        return True

    if any(term in text for term in _ARABIC_MEMORY_RECALL_TERMS):
        return True

    if msg.reply_to_message and any(marker in lowered for marker in ("this", "that", "ده", "دا", "دي")):
        return True

    return False


async def _get_memory_section(prompt: str, msg: UnifiedMessage) -> str:
    if not _should_retrieve_memory(prompt, msg):
        logger.debug("Skipping automatic memory retrieval for non-recall prompt")
        return ""

    try:
        retrieved_mems = await retrieve_memories(prompt)
        if retrieved_mems:
            return "PAST RELEVANT MEMORIES:\n" + "\n".join([f"- {m}" for m in retrieved_mems])
    except Exception as error:
        # Memory is an enhancement, not a prerequisite for replying -- but a
        # persistent vector-store outage should still be visible in the log.
        logger.warning("Memory retrieval failed; replying without it: %s", error)
    return ""


def _get_recent_context(platform: PlatformAdapter, msg: UnifiedMessage) -> str:
    try:
        context_str = get_recent_context_string(
            platform.platform_name, msg.chat.id, msg.id, coordination_scope=platform.coordination_scope
        )
        if context_str:
            return f"RECENT CHAT ACTIVITY:\n{context_str}"
    except Exception as error:
        logger.warning("Short-term context unavailable: %s", error)
    return "RECENT CHAT ACTIVITY: None recorded yet."
