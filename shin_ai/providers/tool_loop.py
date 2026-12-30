"""OpenAI-compatible tool call and result formatting."""

import asyncio
import base64
import inspect
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from shin_ai.core.chat_tools import (
    IMAGE_ANALYSIS_INSTRUCTION,
    ChatToolContext,
    dispatch_tool,
    tools_for_context,
)
from shin_ai.providers.budget import current_budget, provider_time
from shin_ai.providers.usage import log_generation_usage
from shin_ai.services.media import ImageBudget
from shin_ai.utils.learned_memory import count_memory_writes


@dataclass(slots=True)
class OpenAIConversation:
    """Completed tool rounds for retries of one provider in one request."""

    messages: list[dict] = field(default_factory=list)
    pending_actions: list[dict] = field(default_factory=list)
    rounds: int = 0
    image_budget: ImageBudget = field(default_factory=lambda: ImageBudget(inline_only=True))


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
    supports_vision: bool = False,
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
            completion_details = getattr(usage, "completion_tokens_details", None)
            log_generation_usage(
                provider_name,
                model,
                "preflight" if preflight else "chat",
                turn,
                getattr(usage, "prompt_tokens", None),
                getattr(details, "cached_tokens", getattr(usage, "prompt_cache_hit_tokens", None)),
                getattr(usage, "completion_tokens", None),
                cached_output_tokens=getattr(
                    completion_details, "cached_tokens", getattr(usage, "cached_output_tokens", None)
                ),
                duration_ms=duration_ms,
            )
        response_message = response.choices[0].message
        tool_calls = getattr(response_message, "tool_calls", None)
        if turn > tool_rounds or not tool_calls:
            return response_message.content or "", conversation.pending_actions

        turn_messages = [response_message.model_dump(exclude_unset=True)]
        turn_actions = []
        image_parts = [] if supports_vision else None
        for tool_call in tool_calls:
            staged_memory_writes = (
                count_memory_writes(conversation.pending_actions, turn_actions)
                if tool_call.function.name == "update_memory"
                else 0
            )
            with provider_time(local=True):
                tool_result, pending_action = await _execute_tool_call(
                    provider_name,
                    tool_call,
                    tool_context,
                    image_parts=image_parts,
                    image_budget=conversation.image_budget,
                    staged_memory_writes=staged_memory_writes,
                )
            if pending_action is not None:
                turn_actions.append(pending_action)
            turn_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "name": tool_call.function.name,
                    "content": tool_result,
                }
            )

        if image_parts:
            # Chat Completions accepts images in user content, after every tool call has a reply.
            turn_messages.append({"role": "user", "content": image_parts})

        # A retry must never send an assistant tool call without all its results.
        conversation.messages.extend(turn_messages)
        conversation.pending_actions.extend(turn_actions)
        conversation.rounds += 1

    return "", conversation.pending_actions


async def _execute_tool_call(
    provider_name: str,
    tool_call: Any,
    tool_context: ChatToolContext | None = None,
    *,
    image_parts: list[dict] | None = None,
    image_budget: ImageBudget | None = None,
    staged_memory_writes: int = 0,
) -> tuple[str, dict | None]:
    try:
        args = json.loads(tool_call.function.arguments)
    except (TypeError, json.JSONDecodeError):
        return "Invalid tool arguments. Expected a JSON object.", None
    name = tool_call.function.name
    if name == "update_memory":
        return await dispatch_tool(
            provider_name,
            name,
            args,
            tool_context,
            staged_memory_writes=staged_memory_writes,
        )
    if image_parts is None or name != "ask_gemini_about_image":
        return await dispatch_tool(provider_name, name, args, tool_context)

    async def attach_images(question: str, images: list[dict]) -> str:
        for image in images:
            data = base64.b64encode(image["bytes"]).decode("ascii")
            label = f"{image['media_type']} from {image['sender']}, {image['position']}"
            image_parts.append({"type": "text", "text": f"Tool {tool_call.id}: {label}"})
            image_parts.append(
                {"type": "image_url", "image_url": {"url": f"data:{image['mime_type']};base64,{data}"}}
            )
        return f"{IMAGE_ANALYSIS_INSTRUCTION}\n{question}"

    return await dispatch_tool(
        provider_name,
        name,
        args,
        tool_context,
        analyze_image=attach_images,
        image_budget=image_budget or ImageBudget(inline_only=True),
    )
