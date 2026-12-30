"""Provider retry, deadline, and failover routing."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Sequence
from typing import Literal

from shin_ai.core.request_context import memory_snapshot_scope
from shin_ai.core.response_policy import has_provider_reply
from shin_ai.platforms.base import PlatformAdapter
from shin_ai.platforms.models import UnifiedMessage
from shin_ai.providers.budget import ProviderBudget, bind_budget
from shin_ai.providers.registry import ProviderSettings, get_provider_chain
from shin_ai.providers.tool_loop import OpenAIConversation
from shin_ai.providers.usage import (
    capture_provider_execution,
    record_provider_execution,
)
from shin_ai.settings import get_settings
from shin_ai.utils.logger_config import logger

ProviderExecutor = Callable[..., Awaitable[tuple[str, list[dict]]]]
_retry_sleep = asyncio.sleep


def _error_status_code(error: BaseException) -> int | None:
    for candidate in (
        getattr(error, "status_code", None),
        getattr(getattr(error, "response", None), "status_code", None),
    ):
        if isinstance(candidate, int):
            return candidate
        if isinstance(candidate, str) and candidate.isdigit():
            return int(candidate)
    return None


def _openai_retry_policy(error: BaseException, *, has_fallback: bool) -> Literal["stop", "backoff", "retry"]:
    """Choose whether a failed OpenAI-compatible call should stop, back off, or retry."""
    if isinstance(error, ValueError):
        return "stop"
    status = _error_status_code(error)
    if status in {400, 401, 403, 404, 422}:
        return "stop"
    if status == 429:
        return "stop" if has_fallback else "backoff"
    if status in {408, 409, 425, 500, 502, 503, 504}:
        return "backoff"
    return "retry"


async def call_ai_provider(
    *,
    msg: UnifiedMessage,
    system_prompt: str,
    prompt: str,
    platform: PlatformAdapter | None = None,
    provider_chain: Sequence[ProviderSettings] | None = None,
    executor: ProviderExecutor | None = None,
    # Resolved in the body, not here: a default argument is evaluated when the
    # module is imported, which would make importing this module require a
    # readable config.yaml.
    max_retries: int | None = None,
    attempt_timeout_seconds: float | None = None,
    global_timeout_seconds: float | None = None,
    preflight: bool = False,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[str | None, list[dict]]:
    """Try configured providers under one total deadline."""
    ai = get_settings().ai
    max_retries = ai.max_retries if max_retries is None else max_retries
    attempt_timeout_seconds = (
        ai.timeout_seconds if attempt_timeout_seconds is None else attempt_timeout_seconds
    )
    global_timeout_seconds = (
        ai.global_timeout_seconds if global_timeout_seconds is None else global_timeout_seconds
    )

    chain = list(
        provider_chain if provider_chain is not None else get_provider_chain(msg.platform, msg.chat.id)
    )
    execute = executor or execute_provider_once
    last_error: BaseException | None = None
    budget = ProviderBudget(
        clock,
        clock() + global_timeout_seconds,
        attempt_timeout_seconds,
        quota_retry_remaining=0.0 if preflight else ai.quota_retry_seconds,
    )

    with memory_snapshot_scope():
        for index, provider in enumerate(chain):
            if budget.remaining() <= 0:
                logger.error(
                    "Global AI timeout exhausted — budget=%.0fs",
                    global_timeout_seconds,
                    extra={"event_name": "provider.deadline"},
                )
                break

            rotates_keys = provider.type == "gemini"
            attempts = 1 if rotates_keys else max(1, max_retries)
            options: dict[str, object] = {}
            if preflight:
                options["preflight"] = True
            elif provider.type == "openai" and attempts > 1 and executor is None:
                options["conversation"] = OpenAIConversation()
            has_fallback = index + 1 < len(chain)
            provider_start_remaining = budget.remaining()
            provider_share = provider_start_remaining / (len(chain) - index)
            # Gemini manages its reserve inside the rotation. OpenAI shares one
            # deadline across queueing, retries, tool turns and nested generation.
            fallback_reserve = 0.0 if rotates_keys else provider_start_remaining - provider_share
            with bind_budget(budget, reserved=fallback_reserve):
                for attempt in range(1, attempts + 1):
                    remaining = budget.remaining()
                    if remaining <= 0:
                        if has_fallback:
                            break
                        logger.error(
                            "Global AI timeout exhausted during retry",
                            extra={"event_name": "provider.deadline"},
                        )
                        break
                    attempt_cap = min(attempt_timeout_seconds, remaining)
                    if rotates_keys:
                        options["rotation_budget_seconds"] = provider_share
                    try:
                        with capture_provider_execution() as attempt_info:
                            answer, pending_actions = await execute(
                                provider,
                                msg,
                                system_prompt,
                                prompt,
                                platform,
                                attempt_timeout_seconds=attempt_cap,
                                **options,
                            )
                        if not has_provider_reply(answer, pending_actions):
                            raise RuntimeError("AI provider returned empty response")
                        used_provider = attempt_info["provider"] or provider.name
                        used_model = attempt_info["model"] or getattr(provider, "model", None)
                        record_provider_execution(used_provider, used_model)
                        logger.info(
                            "AI provider succeeded — provider=%s model=%s attempt=%s",
                            used_provider,
                            used_model or "unknown",
                            attempt,
                            extra={
                                "event_name": "provider.succeeded",
                                "event_fields": {
                                    "provider": used_provider,
                                    "model": used_model,
                                    "attempt": attempt,
                                },
                            },
                        )
                        return answer, pending_actions
                    except Exception as error:
                        last_error = error
                        if rotates_keys or attempt == attempts:
                            break
                        policy = _openai_retry_policy(error, has_fallback=has_fallback)
                        if policy == "stop":
                            break
                        logger.info(
                            "Retrying provider=%s after %s (status=%s)",
                            provider.name,
                            type(error).__name__,
                            _error_status_code(error),
                            extra={"event_name": "provider.retry"},
                        )
                        if policy == "backoff":
                            delay = min(0.5 * attempt, 1.5, budget.remaining() * 0.2)
                            if delay > 0:
                                await _retry_sleep(delay)

            if index + 1 < len(chain):
                logger.warning(
                    "Provider failed; falling back — provider=%s attempts=%s",
                    provider.name,
                    attempts,
                    extra={
                        "event_name": "provider.fallback",
                        "event_fields": {"provider": provider.name, "attempts": attempts},
                    },
                )

    if last_error:
        # The type matters: a bare TimeoutError stringifies to "", which made
        # the old message read "Last error: " and hid what had gone wrong.
        logger.error(
            "All providers failed. Last error: %s: %s",
            type(last_error).__name__,
            last_error,
        )
    return None, []


async def execute_provider_once(
    provider: ProviderSettings,
    msg: UnifiedMessage,
    system_prompt: str,
    prompt: str,
    platform: PlatformAdapter | None = None,
    *,
    attempt_timeout_seconds: float | None = None,
    rotation_budget_seconds: float | None = None,
    conversation: OpenAIConversation | None = None,
    preflight: bool = False,
) -> tuple[str, list[dict]]:
    if not provider.is_available_for(msg.platform, msg.chat.id):
        raise ValueError(f"Provider '{provider.name}' is not assigned to this chat.")
    tool_context = (platform, msg) if platform is not None else None

    if provider.type == "gemini":
        from shin_ai.providers.gemini import gemini_api

        return await gemini_api(
            system_prompt,
            prompt,
            tool_context=tool_context,
            attempt_timeout_seconds=attempt_timeout_seconds,
            provider=provider,
            msg=msg,
            rotation_budget_seconds=rotation_budget_seconds,
            **({"allow_tools": False, "preflight": True} if preflight else {}),
        )
    if provider.type == "openai":
        from shin_ai.providers.openai_compatible import openai_provider

        return await openai_provider(
            provider,
            system_prompt,
            prompt,
            tool_context=tool_context,
            attempt_timeout_seconds=attempt_timeout_seconds,
            preflight=preflight,
            conversation=conversation,
        )

    logger.error("Unknown provider type '%s' for provider '%s'", provider.type, provider.name)
    return "", []
