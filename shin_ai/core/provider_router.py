"""Provider retry, deadline, and failover routing."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable, Sequence

from shin_ai.platforms.base import PlatformAdapter
from shin_ai.platforms.models import UnifiedMessage
from shin_ai.providers.registry import ProviderSettings, get_provider_chain
from shin_ai.providers.usage import (
    capture_local_tool_seconds,
    capture_provider_execution,
    record_provider_execution,
)
from shin_ai.settings import get_settings
from shin_ai.utils.logger_config import logger

ProviderExecutor = Callable[..., Awaitable[tuple[str, list[dict]]]]


def _provider_attempt_policy(
    provider: ProviderSettings,
    *,
    max_retries: int,
    remaining: float,
    remaining_providers: int,
    preflight: bool,
) -> tuple[int, dict[str, object]]:
    options: dict[str, object] = {}
    if preflight:
        options["preflight"] = True
    if provider.type == "gemini":
        # Gemini rotates its own key/model pairs once within its share of the budget.
        options["rotation_budget_seconds"] = remaining / remaining_providers
        return 1, options
    return max(1, max_retries), options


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
    chain_started = clock()
    excluded_tool_seconds = 0.0

    for index, provider in enumerate(chain):
        elapsed = max(0.0, (clock() - chain_started) - excluded_tool_seconds)
        if elapsed > global_timeout_seconds:
            logger.error(
                "Global AI timeout exhausted — budget=%.0fs",
                global_timeout_seconds,
                extra={"event_name": "provider.deadline"},
            )
            break

        retry_prompt = prompt
        remaining = global_timeout_seconds - elapsed
        attempts, _ = _provider_attempt_policy(
            provider,
            max_retries=max_retries,
            remaining=remaining,
            remaining_providers=len(chain) - index,
            preflight=preflight,
        )
        for attempt in range(1, attempts + 1):
            elapsed = max(0.0, (clock() - chain_started) - excluded_tool_seconds)
            remaining = global_timeout_seconds - elapsed
            if remaining <= 0:
                logger.error(
                    "Global AI timeout exhausted during retry",
                    extra={"event_name": "provider.deadline"},
                )
                break
            _, options = _provider_attempt_policy(
                provider,
                max_retries=max_retries,
                remaining=remaining,
                remaining_providers=len(chain) - index,
                preflight=preflight,
            )
            try:
                with capture_provider_execution() as attempt_info, capture_local_tool_seconds() as tool_time:
                    try:
                        answer, pending_actions = await execute(
                            provider,
                            msg,
                            system_prompt,
                            retry_prompt,
                            platform,
                            attempt_timeout_seconds=min(attempt_timeout_seconds, remaining),
                            **options,
                        )
                    finally:
                        excluded_tool_seconds += tool_time[0]
                if not isinstance(answer, str) or (not answer.strip() and not pending_actions):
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
            except TimeoutError as error:
                last_error = error
                retry_prompt = prompt
            except Exception as error:
                last_error = error
                error_text = str(error).strip()[:400]
                retry_prompt = (
                    f"{prompt}\n\n[INTERNAL RETRY CONTEXT - NOT A USER MESSAGE]\n"
                    f"Previous attempt failed with {type(error).__name__}: {error_text}\n"
                    "If needed, adapt your response approach to avoid the same failure."
                )
            if attempt >= attempts:
                break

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
            **({"preflight": True} if preflight else {}),
        )

    logger.error("Unknown provider type '%s' for provider '%s'", provider.type, provider.name)
    return "", []
