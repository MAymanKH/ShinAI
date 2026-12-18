"""OpenAI-compatible tool call and result formatting."""

import asyncio
import inspect
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from shin_ai.core.chat_tools import ChatToolContext, dispatch_tool, tools_for_context
from shin_ai.providers.budget import current_budget, provider_time
from shin_ai.providers.usage import log_generation_usage
from shin_ai.utils.action_tools import POST_ACTION_TOOL_REMINDER


@dataclass(slots=True)
class OpenAIConversation:
    """Completed tool rounds for retries of one provider in one request."""

    messages: list[dict] = field(default_factory=list)
    pending_actions: list[dict] = field(default_factory=list)
    rounds: int = 0


async def run_tool_calling_chat(
    *,
    provider_name: str,
    create_completion: Callable[..., Any],
    system_prompt: str,
    prompt: str,
    model: str | None,
    tool_context: ChatToolContext | None = None,
    max_turns: int = 3,
    turn_timeout: float = 60.0,
    semaphore: asyncio.Semaphore | None = None,
    preflight: bool = False,
    conversation: OpenAIConversation | None = None,
    **completion_kwargs: Any,
) -> tuple[str, list[dict]]:
    """Run an OpenAI-compatible chat completion loop with supported tools.

    Returns:
        (response_text, pending_actions) where pending_actions is a list of
        action dicts queued by send_reaction / send_sticker / moderate_user
        tool calls during the generation loop.
    """
    conversation = conversation or OpenAIConversation()
    initial_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]
    tool_rounds = 0 if preflight else max_turns
    tool_options = {"tools": tools_for_context(tool_context), "tool_choice": "auto"} if tool_rounds else {}

    budget = current_budget()
    clock = budget.clock if budget else time.monotonic

    # After the last tool round, let the model answer using those results.
    for turn in range(conversation.rounds + 1, tool_rounds + 2):
        options = tool_options if turn <= tool_rounds else {}
        if semaphore is not None:
            await asyncio.wait_for(semaphore.acquire(), timeout=budget.remaining() if budget else None)
        try:
            started = clock()
            timeout = min(turn_timeout, budget.remaining()) if budget else turn_timeout
            if timeout <= 0:
                raise TimeoutError("Provider generation budget exhausted")
            kwargs = dict(
                messages=initial_messages + conversation.messages, model=model, **options, **completion_kwargs
            )
            if inspect.iscoroutinefunction(create_completion):
                call = create_completion(**kwargs)
            else:
                call = asyncio.to_thread(create_completion, **kwargs)
            response = await asyncio.wait_for(call, timeout=timeout)
            if inspect.isawaitable(response):
                response = await asyncio.wait_for(response, timeout=max(0.0, timeout - (clock() - started)))
        finally:
            if semaphore is not None:
                semaphore.release()
        duration_ms = round((clock() - started) * 1_000)

        usage = getattr(response, "usage", None)
        if usage is not None:
            details = getattr(usage, "prompt_tokens_details", None)
            log_generation_usage(
                provider_name,
                model,
                "preflight" if preflight else "chat",
                turn,
                getattr(usage, "prompt_tokens", None),
                getattr(details, "cached_tokens", getattr(usage, "prompt_cache_hit_tokens", None)),
                getattr(usage, "completion_tokens", None),
                duration_ms=duration_ms,
            )
        response_message = response.choices[0].message
        tool_calls = getattr(response_message, "tool_calls", None)
        if turn > tool_rounds or not tool_calls:
            return response_message.content or "", conversation.pending_actions

        turn_messages = [response_message.model_dump(exclude_unset=True)]
        turn_actions = []
        for tool_call in tool_calls:
            with provider_time(local=True):
                tool_result, pending_action = await _execute_tool_call(provider_name, tool_call, tool_context)
            if pending_action is not None:
                turn_actions.append(pending_action)
                tool_result += POST_ACTION_TOOL_REMINDER
            turn_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "name": tool_call.function.name,
                    "content": tool_result,
                }
            )

        # A retry must never send an assistant tool call without all its results.
        conversation.messages.extend(turn_messages)
        conversation.pending_actions.extend(turn_actions)
        conversation.rounds += 1

    return "", conversation.pending_actions


async def _execute_tool_call(
    provider_name: str,
    tool_call: Any,
    tool_context: ChatToolContext | None = None,
) -> tuple[str, dict | None]:
    try:
        args = json.loads(tool_call.function.arguments)
    except (TypeError, json.JSONDecodeError):
        return "Invalid tool arguments. Expected a JSON object.", None
    return await dispatch_tool(provider_name, tool_call.function.name, args, tool_context)
