"""
Gemini AI Provider

Handles API calls to Google's Gemini models with key rotation and statistics.
"""

import asyncio
import inspect
import time
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, field

from google import genai

from shin_ai.coordination.runtime import get_coordination_store
from shin_ai.core.chat_tools import (
    IMAGE_ANALYSIS_INSTRUCTION,
    ChatToolContext,
    DeferredImageAnalysis,
    ImageAnalyzer,
    dispatch_tool,
    format_image_analysis,
    log_tool_completed,
    log_tool_failed,
    tools_for_context,
)
from shin_ai.core.response_policy import has_provider_reply
from shin_ai.platforms.models import INLINE_IMAGE_TYPES, UnifiedMessage
from shin_ai.providers.budget import ProviderBudget, bind_budget, current_budget, provider_time
from shin_ai.providers.gemini_errors import (
    GeminiFailure,
    GeminiFailureKind,
    classify_gemini_error,
)
from shin_ai.providers.gemini_keys import get_api_keys
from shin_ai.providers.gemini_keys import (
    get_gemini_stats_message as get_gemini_stats_message,
)
from shin_ai.providers.gemini_scheduler import GeminiReservation, GeminiScheduler, ReservationMiss
from shin_ai.providers.registry import get_first_gemini_provider
from shin_ai.providers.usage import (
    log_generation_usage,
    record_provider_execution,
)
from shin_ai.services.media import ImageBudget
from shin_ai.settings import ProviderSettings, get_settings
from shin_ai.utils.learned_memory import count_memory_writes
from shin_ai.utils.logger_config import logger

# Cache genai.Client instances per API key to avoid recreating connections
_genai_client_cache: dict[str, genai.Client] = {}
_gemini_schedulers: dict[str, GeminiScheduler] = {}


def _get_genai_client(api_key: str) -> genai.Client:
    """Return a cached genai.Client for the given API key."""
    if api_key not in _genai_client_cache:
        # Let the scheduler see failures immediately, including connection errors.
        _genai_client_cache[api_key] = genai.Client(
            api_key=api_key,
            http_options=genai.types.HttpOptions(retry_options=genai.types.HttpRetryOptions(attempts=1)),
        )
    return _genai_client_cache[api_key]


def get_gemini_scheduler(provider: ProviderSettings) -> GeminiScheduler:
    name = provider.name
    if name not in _gemini_schedulers:
        keys = get_api_keys()
        keys = {alias: keys[alias] for alias in provider.api_keys if alias in keys}
        _gemini_schedulers[name] = GeminiScheduler(
            keys,
            provider.models,
            get_coordination_store(),
            reservation_seconds=get_settings().coordination.lease_seconds,
        )
    return _gemini_schedulers[name]


async def close_gemini_clients() -> None:
    """Close cached HTTP pools and release the process-local scheduler."""
    from shin_ai.providers.gemini_decision import close_gemini_decision_client

    clients = list({id(client): client for client in _genai_client_cache.values()}.values())
    _genai_client_cache.clear()
    _gemini_schedulers.clear()
    await close_gemini_decision_client()

    for client in clients:
        try:
            async_client = getattr(client, "aio", None)
            close = getattr(async_client, "aclose", None)
            if close is None:
                close = getattr(client, "close", None)
            if close is None:
                continue
            result = close()
            if inspect.isawaitable(result):
                await result
        except Exception:
            logger.exception("Failed to close a Gemini client")


def _extract_gemini_text(response) -> str:
    """Extract visible text without invoking the SDK's mixed-part text accessor."""
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return (getattr(response, "text", None) or "").strip()

    for candidate in candidates:
        content = getattr(candidate, "content", None)
        if not content:
            continue

        parts = getattr(content, "parts", None) or []
        collected_parts = [
            part_text
            for part in parts
            if isinstance(part_text := getattr(part, "text", None), str)
            and not getattr(part, "thought", False)
        ]
        # Gemini frequently splits a single word or token across consecutive text parts.
        text = "".join(collected_parts).strip()
        if text:
            return text

    return ""


def _is_gemini_3_or_4(model: str) -> bool:
    return "gemini-3" in model or "gemini-4" in model


@dataclass(slots=True)
class _GenerationBudget:
    shared: ProviderBudget
    turn_timeout: float
    has_fallback: bool = False
    requests: int = 0
    failed_request_seconds: float = 0.0

    @property
    def clock(self) -> Callable[[], float]:
        return self.shared.clock

    def remaining(self) -> float:
        return self.shared.remaining()


_retry_sleep = asyncio.sleep


class _LeaseUnavailableError(RuntimeError):
    """Raised when a model lease cannot be reclaimed after a local tool finishes."""


@dataclass(slots=True)
class _LeaseSlot:
    scheduler: GeminiScheduler
    model: str
    reservation: GeminiReservation | None
    last_key: str
    failed_keys: set[str]
    first_turn_seconds: float | None = None

    @property
    def key_name(self) -> str:
        return self.reservation.key_name if self.reservation is not None else self.last_key

    def record_first_turn(self, seconds: float) -> None:
        self.first_turn_seconds = seconds

    def _take(self) -> GeminiReservation | None:
        reservation = self.reservation
        if reservation is None:
            return None
        self.last_key = reservation.key_name
        self.reservation = None
        return reservation

    async def release_for_tool(self) -> None:
        await self.succeeded()

    async def reclaim_if_released(
        self, budget: _GenerationBudget, *, preflight: bool
    ) -> GeminiReservation | None:
        if self.reservation is not None:
            return None
        wait = _BusyWait()
        while True:
            result = await self.scheduler.try_reserve(
                self.model, preferred_key=self.last_key, excluded_keys=self.failed_keys
            )
            if isinstance(result, GeminiReservation):
                self.reservation = result
                self.last_key = result.key_name
                return result
            if result is not ReservationMiss.BUSY or not await wait.pause(budget, preflight=preflight):
                raise _LeaseUnavailableError(f"Gemini lease unavailable after tool on model {self.model}")

    async def succeeded(self) -> None:
        reservation = self._take()
        if reservation is None:
            return
        first_turn_seconds = self.first_turn_seconds
        self.first_turn_seconds = None
        await reservation.succeeded(first_turn_seconds=first_turn_seconds)

    async def release(self) -> None:
        reservation = self._take()
        if reservation is None:
            return
        self.first_turn_seconds = None
        await reservation.release()

    async def record_failure(self, failure: GeminiFailure) -> str | None:
        """Mark the held key failed and return its early-retry token, if any."""
        reservation = self._take()
        if reservation is None:
            return None
        self.first_turn_seconds = None
        self.failed_keys.add(reservation.key_name)
        await reservation.failed(failure)
        return reservation.token if failure.can_retry_early else None


@dataclass(slots=True)
class _BusyWait:
    remaining: float | None = None
    step: float = 0.05

    async def pause(self, budget: _GenerationBudget, *, preflight: bool) -> bool:
        available = budget.remaining()
        if self.remaining is None:
            if preflight:
                self.remaining = min(0.5, available * 0.25)
            elif budget.has_fallback:
                self.remaining = min(2.0, available * 0.25)
            else:
                self.remaining = min(6.0, available * 0.5)
        delay = min(self.step, self.remaining, available)
        if delay <= 0:
            return False
        before = budget.clock()
        await _retry_sleep(delay)
        self.remaining -= max(delay, budget.clock() - before)
        self.step = min(0.5, self.step * 2)
        return budget.remaining() > 0


@dataclass(slots=True)
class _ToolTurn:
    response: genai.types.GenerateContentResponse
    results: list[genai.types.Content] = field(default_factory=list)
    actions: list[dict] = field(default_factory=list)
    vision_contents: list | None = None
    vision_started: float | None = None
    vision_tool_name: str | None = None
    vision_error: BaseException | None = None


@dataclass(slots=True)
class _Conversation:
    contents: list
    pending_actions: list[dict] = field(default_factory=list)
    turn: int = 0
    pending_vision: _ToolTurn | None = None
    image_budget: ImageBudget = field(default_factory=ImageBudget)


def _flush_pending_vision(
    conversations: dict[str, _Conversation],
    *,
    fallback_error: BaseException | None = None,
) -> None:
    """Emit tool.failed for any deferred vision request that will not be retried."""
    for conversation in conversations.values():
        pending = conversation.pending_vision
        if pending is None:
            continue
        conversation.pending_vision = None
        pending.vision_contents = None
        log_tool_failed(
            "Gemini",
            pending.vision_tool_name or "ask_gemini_about_image",
            started=pending.vision_started or time.monotonic(),
            exc_info=pending.vision_error or fallback_error or True,
        )


async def gemini_api(
    system_prompt,
    prompt,
    media_list=None,
    tool_context: ChatToolContext | None = None,
    *,
    provider: ProviderSettings | None = None,
    msg: UnifiedMessage | None = None,
    scheduler: GeminiScheduler | None = None,
    allow_tools: bool = True,
    preflight: bool = False,
    attempt_timeout_seconds: float | None = None,
    rotation_budget_seconds: float | None = None,
    clock: Callable[[], float] | None = None,
) -> tuple[str, list[dict]]:
    """Call the Gemini API with tool support.

    Args:
        system_prompt: The static system prompt.
        prompt:        The user prompt (may include dynamic context).
        media_list:    Optional list of media dicts (images) to attach.
        allow_tools: Disable tools for the nested image analysis call.
        tool_context:  Optional (platform, triggering_msg) tuple that gives
                       context-bound tools (e.g. transcribe_audio) access to
                       the current chat.
        provider:      Selected provider, with its own keys, models, and chat assignments.
        msg:           Triggering message for chat eligibility when tool_context is absent.
        attempt_timeout_seconds: Budget for a single key/model generation.
                       Each turn is also bounded by the remaining budget. Defaults to
                       ai.timeout_seconds.
        rotation_budget_seconds: Ceiling on the *generation* time this call may
                       spend before any quota retry allowance. Defaults to ai.global_timeout_seconds.

    Returns:
        (response_text, pending_actions) where pending_actions is a list of
        action dicts queued by send_reaction / send_sticker / moderate_user
        tool calls during the generation loop.
    """
    if scheduler is None:
        msg = msg or (tool_context[1] if tool_context else None)
        platform_name = msg.platform if msg else None
        chat_id = msg.chat.id if msg else None
        provider = provider or get_first_gemini_provider(platform_name, chat_id)
        if provider is None or not provider.is_available_for(platform_name, chat_id):
            raise ValueError("No eligible Gemini provider for this chat.")
        scheduler = get_gemini_scheduler(provider)
    ai_settings = get_settings().ai
    attempt_timeout = (
        ai_settings.timeout_seconds if attempt_timeout_seconds is None else attempt_timeout_seconds
    )
    rotation_budget = (
        ai_settings.global_timeout_seconds if rotation_budget_seconds is None else rotation_budget_seconds
    )
    shared = current_budget()
    if shared is None:
        now_clock = clock or time.monotonic
        shared = ProviderBudget(
            now_clock,
            now_clock() + rotation_budget,
            attempt_timeout,
            quota_retry_remaining=ai_settings.quota_retry_seconds,
        )
    reserved = max(0.0, shared.remaining() - rotation_budget)
    allowance_at_start = shared.quota_retry_remaining
    with bind_budget(shared, reserved=reserved):
        models = deque(await scheduler.model_order()) if shared.remaining() > 0 else deque()
        # Cap a single turn at half the rotation budget when multiple models exist so
        # one hung call still leaves time for an alternative without slicing chat
        # timeouts below the slow-model threshold on multi-provider pools.
        turn_cap = rotation_budget / 2 if len(models) > 1 else rotation_budget
        budget = _GenerationBudget(
            shared=shared,
            turn_timeout=min(attempt_timeout, turn_cap),
            has_fallback=reserved > 0,
        )
        failed_keys = {model: set() for model in models}
        initial_model_count = len(models)
        retry_tokens: dict[str, str] = {}
        transient_backed_off: set[str] = set()
        deferred: list[str] = []
        busy_wait = _BusyWait()
        service_failures = Counter()
        conversations: dict[str, _Conversation] = {}
        last_exception = None
        stage = "preflight" if preflight else ("image" if media_list else "chat")
        provider_name = provider.name if provider else "gemini"
        thinking_level = "low" if preflight else (getattr(provider, "thinking_level", "low") or "low")

        while budget.remaining() > 0:
            if not models:
                if not deferred or not await busy_wait.pause(budget, preflight=preflight):
                    break
                models.extend(deferred)
                deferred.clear()
                continue

            model = models.popleft()
            if model in retry_tokens and model not in transient_backed_off:
                transient_backed_off.add(model)
                backoff = min(0.5, budget.remaining() * 0.2)
                if backoff > 0:
                    await _retry_sleep(backoff)
                if budget.remaining() <= 0:
                    break
            reservation = await scheduler.try_reserve(
                model,
                excluded_keys=failed_keys[model],
                retry_token=retry_tokens.get(model),
            )
            if reservation is ReservationMiss.BUSY:
                deferred.append(model)
                continue
            if reservation is ReservationMiss.UNAVAILABLE:
                continue
            # Recheck leases after another attempt, never spin on an all-busy pool.
            models.extend(deferred)
            deferred.clear()
            lease = _LeaseSlot(
                scheduler=scheduler,
                model=model,
                reservation=reservation,
                last_key=reservation.key_name,
                failed_keys=failed_keys[model],
            )
            conversation = conversations.get(model)
            budget.failed_request_seconds = 0.0
            previous_turn = conversation.turn if conversation else 0
            resuming_vision = conversation is not None and conversation.pending_vision is not None
            try:
                # Tool results and signed model turns can be reused on a new key
                # for this model, but must never be sent to a different model.
                if conversation is None:
                    conversation = _Conversation(_build_gemini_contents(prompt, media_list))
                    conversations[model] = conversation
                config = _build_gemini_config(
                    system_prompt,
                    model,
                    tool_context,
                    allow_tools=allow_tools,
                    image_analysis=bool(media_list),
                    preflight=preflight,
                    thinking_level=thinking_level,
                )
                response, pending_actions = await _run_gemini_generation_loop(
                    _get_genai_client(reservation.api_key),
                    model,
                    conversation,
                    config,
                    tool_context,
                    allow_tools=allow_tools,
                    stage=stage,
                    provider_name=provider_name,
                    budget=budget,
                    lease=lease,
                    preflight=preflight,
                )
                response_text = _extract_gemini_text(response)
                if not has_provider_reply(response_text, pending_actions):
                    raise RuntimeError("Gemini response contained neither text nor platform actions")

                await lease.succeeded()
                record_provider_execution(provider_name, model)
                logger.info(
                    "Gemini answered — model=%s key=%s requests=%d",
                    model,
                    lease.key_name,
                    budget.requests,
                    extra={
                        "event_name": "provider.pair",
                        "event_fields": {"model": model, "requests": budget.requests, "stage": stage},
                    },
                )
                _flush_pending_vision(conversations, fallback_error=last_exception)
                return response_text, pending_actions
            except asyncio.CancelledError:
                await lease.release()
                raise
            except _LeaseUnavailableError:
                if conversation is not None:
                    _flush_pending_vision({model: conversation}, fallback_error=last_exception)
                logger.info(
                    "Gemini lease unavailable after tool — model=%s requests=%d",
                    model,
                    budget.requests,
                    extra={"event_name": "provider.retry"},
                )
                continue
            except Exception as error:
                last_exception = error
                failure = classify_gemini_error(error)
                if failure.kind == GeminiFailureKind.RATE_LIMIT and stage == "chat":
                    shared.credit_quota_rejection(budget.failed_request_seconds)
                requeued = False
                if failure.kind == GeminiFailureKind.INVALID_REQUEST:
                    # An unsupported parameter or model won't improve on key #20.
                    await lease.release()
                else:
                    retry_token = await lease.record_failure(failure)
                    if failure.kind not in {GeminiFailureKind.RATE_LIMIT, GeminiFailureKind.AUTHENTICATION}:
                        service_failures[model] += 1
                    if len(failed_keys[model]) < len(scheduler.keys) and service_failures[model] < 2:
                        requeued = True
                        if (
                            failure.kind == GeminiFailureKind.RATE_LIMIT
                            and conversation
                            and (
                                conversation.turn > previous_turn
                                or (conversation.pending_vision and not resuming_vision)
                            )
                        ):
                            # Reuse a tool turn or a downloaded image once before switching models.
                            models.appendleft(model)
                        else:
                            models.append(model)
                    elif (
                        len(scheduler.keys) == 1
                        and retry_token is not None
                        and not preflight
                        and service_failures[model] < 2
                        and model not in retry_tokens
                        and (initial_model_count == 1 or not budget.has_fallback)
                        and budget.remaining() > 2.0
                    ):
                        requeued = True
                        failed_keys[model].clear()
                        retry_tokens[model] = retry_token
                        models.append(model)
                if not requeued and conversation is not None:
                    _flush_pending_vision({model: conversation}, fallback_error=error)
                logger.info(
                    "Gemini failure — model=%s key=%s reason=%s status=%s requests=%d",
                    model,
                    lease.key_name,
                    failure.kind.value,
                    failure.status_code,
                    budget.requests,
                    extra={"event_name": "provider.retry"},
                )

        _flush_pending_vision(conversations, fallback_error=last_exception)

        if budget.remaining() <= 0:
            logger.warning(
                "Gemini generation budget exhausted — budget=%.2fs quota_credit=%.2fs requests=%d",
                rotation_budget,
                allowance_at_start - shared.quota_retry_remaining,
                budget.requests,
                extra={"event_name": "provider.deadline"},
            )
            if last_exception is None:
                raise TimeoutError("Gemini generation budget exhausted")
    if last_exception:
        raise last_exception
    raise RuntimeError("No eligible Gemini key/model pair is currently available")


def _build_gemini_contents(prompt: str, media_list=None) -> list:
    contents = [prompt]

    if not media_list:
        return contents

    for idx, media_info in enumerate(media_list, 1):
        image_bytes = media_info["bytes"]
        mime_type = media_info["mime_type"]
        sender = media_info["sender"]
        position = media_info["position"]
        media_type = media_info["media_type"]

        label = f"\n[Image {idx}/{len(media_list)}: {media_type} from {sender}, {position}]"
        contents.append(label)
        contents.append(genai.types.Part.from_bytes(data=image_bytes, mime_type=mime_type))

    logger.debug("Added %d media item(s) to Gemini request", len(media_list))
    return contents


def _build_gemini_config(
    system_prompt: str,
    model: str,
    tool_context: ChatToolContext | None = None,
    *,
    allow_tools: bool = True,
    image_analysis: bool = False,
    preflight: bool = False,
    thinking_level: str = "low",
):
    gemini_tools = (
        [_openai_schema_to_gemini_function(schema) for schema in tools_for_context(tool_context)]
        if allow_tools and not preflight
        else None
    )
    thinking_config = (
        genai.types.ThinkingConfig(thinking_level="low" if preflight else thinking_level)
        if _is_gemini_3_or_4(model)
        else None
    )
    return genai.types.GenerateContentConfig(
        system_instruction=system_prompt,
        tools=gemini_tools,
        thinking_config=thinking_config,
        max_output_tokens=4_096 if image_analysis else None,
    )


def _openai_schema_to_gemini_function(schema: dict):
    """Convert an OpenAI function-calling schema to a Gemini FunctionDeclaration."""
    fn = schema["function"]
    params = fn.get("parameters", {})

    return genai.types.Tool(
        function_declarations=[
            genai.types.FunctionDeclaration(
                name=fn["name"],
                description=fn.get("description", ""),
                parameters=genai.types.Schema(
                    type=genai.types.Type.OBJECT,
                    properties={
                        k: _param_to_gemini_schema(v) for k, v in params.get("properties", {}).items()
                    },
                    required=params.get("required", []),
                ),
            )
        ]
    )


def _param_to_gemini_schema(param: dict):
    """Convert a single OpenAI parameter dict to a Gemini Schema."""
    type_map = {
        "string": genai.types.Type.STRING,
        "integer": genai.types.Type.INTEGER,
        "number": genai.types.Type.NUMBER,
        "boolean": genai.types.Type.BOOLEAN,
        "array": genai.types.Type.ARRAY,
        "object": genai.types.Type.OBJECT,
    }
    t = type_map.get(param.get("type", "string"), genai.types.Type.STRING)
    kwargs = {
        "type": t,
        "description": param.get("description", ""),
    }
    if "enum" in param:
        kwargs["enum"] = param["enum"]
    if t == genai.types.Type.ARRAY and "items" in param:
        kwargs["items"] = _param_to_gemini_schema(param["items"])
    return genai.types.Schema(**kwargs)


async def _run_gemini_generation_loop(
    genai_client,
    model: str,
    conversation: _Conversation,
    config,
    tool_context: ChatToolContext | None = None,
    *,
    allow_tools: bool = True,
    stage: str = "chat",
    provider_name: str = "gemini",
    budget: _GenerationBudget,
    lease: _LeaseSlot | None = None,
    preflight: bool = False,
) -> tuple[object, list[dict]]:
    tool_rounds = 3 if allow_tools else 0
    contents = conversation.contents
    pending_actions = conversation.pending_actions
    image_parts: list[genai.types.FunctionResponsePart] = []
    active_client = genai_client

    async def _generate(request_contents: list, request_config):
        nonlocal active_client
        if lease is not None:
            reclaimed = await lease.reclaim_if_released(budget, preflight=preflight)
            if reclaimed is not None:
                active_client = _get_genai_client(reclaimed.api_key)
        timeout = min(budget.turn_timeout, budget.remaining())
        if timeout <= 0:
            raise TimeoutError("Gemini generation budget exhausted")
        budget.requests += 1
        call = active_client.aio.models.generate_content(
            model=model,
            contents=request_contents,
            config=request_config,
        )
        started = budget.clock()
        try:
            return await asyncio.wait_for(call, timeout=timeout)
        except Exception:
            budget.failed_request_seconds = budget.clock() - started
            raise

    async def prepare_image(question: str, images: list[dict]) -> str:
        if _is_gemini_3_or_4(model) and all(image["mime_type"] in INLINE_IMAGE_TYPES for image in images):
            image_parts.extend(
                genai.types.FunctionResponsePart.from_bytes(data=image["bytes"], mime_type=image["mime_type"])
                for image in images
            )
            labels = [
                f"{image['media_type']} from {image['sender']}, {image['position']}" for image in images
            ]
            return f"{IMAGE_ANALYSIS_INSTRUCTION}\n{question}\n" + "\n".join(labels)

        # Run the remote request outside the dispatcher's local tool error handler.
        raise DeferredImageAnalysis(question, images)

    for current_turn in range(conversation.turn, tool_rounds + 1):
        can_call_tools = current_turn < tool_rounds
        turn_config = config
        if allow_tools and not can_call_tools:
            turn_config = config.model_copy(
                update={
                    "tool_config": genai.types.ToolConfig(
                        function_calling_config=genai.types.FunctionCallingConfig(mode="NONE")
                    )
                }
            )
        tools = conversation.pending_vision
        if tools is None:
            started = budget.clock()
            response = await _generate(contents, turn_config)
            duration_ms = round((budget.clock() - started) * 1_000)
            if current_turn == 0 and stage == "chat" and lease is not None:
                lease.record_first_turn(duration_ms / 1_000)
            _log_gemini_usage(
                response, provider_name, model, stage, current_turn + 1, duration_ms=duration_ms
            )

            if not can_call_tools or not response.function_calls:
                return response, pending_actions
            tools = _ToolTurn(response)

        for fn_call in tools.response.function_calls[len(tools.results) :]:
            image_parts = []
            pending_action = None
            tool_result_str = ""
            if tools.vision_contents is None:
                if lease is not None:
                    await lease.release_for_tool()
                try:
                    staged_memory_writes = count_memory_writes(
                        conversation.pending_actions
                    ) + count_memory_writes(tools.actions)
                    extra = (
                        {"staged_memory_writes": staged_memory_writes}
                        if fn_call.name == "update_memory"
                        else {}
                    )
                    with provider_time(local=True):
                        tool_result_str, pending_action = await _dispatch_gemini_tool(
                            fn_call,
                            tool_context,
                            analyze_image=prepare_image,
                            image_budget=conversation.image_budget,
                            **extra,
                        )
                except DeferredImageAnalysis as deferred:
                    tools.vision_contents = _build_gemini_contents(deferred.question, deferred.images)
                    tools.vision_started = deferred.started
                    tools.vision_tool_name = fn_call.name
                    tools.vision_error = None
            if tools.vision_contents is not None:
                conversation.pending_vision = tools
                started = budget.clock()
                try:
                    result = await _generate(
                        tools.vision_contents,
                        _build_gemini_config(
                            IMAGE_ANALYSIS_INSTRUCTION,
                            model,
                            allow_tools=False,
                            image_analysis=True,
                            thinking_level=config.thinking_config.thinking_level
                            if config.thinking_config
                            else "low",
                        ),
                    )
                except Exception as error:
                    if classify_gemini_error(error).kind != GeminiFailureKind.INVALID_REQUEST:
                        tools.vision_error = error
                        raise
                    tools.vision_contents = None
                    tools.vision_error = None
                    conversation.pending_vision = None
                    tool_result_str = log_tool_failed(
                        "Gemini", fn_call.name, started=tools.vision_started or time.monotonic()
                    )
                else:
                    duration_ms = round((budget.clock() - started) * 1_000)
                    _log_gemini_usage(result, provider_name, model, "image", 1, duration_ms=duration_ms)
                    tool_result_str = format_image_analysis(_extract_gemini_text(result))
                    tools.vision_contents = None
                    tools.vision_error = None
                    conversation.pending_vision = None
                    log_tool_completed(
                        "Gemini",
                        fn_call.name,
                        result_text=tool_result_str,
                        pending_action=None,
                        status="ok",
                        started=tools.vision_started or time.monotonic(),
                    )
            if pending_action is not None:
                tools.actions.append(pending_action)
            tool_part = genai.types.Part.from_function_response(
                name=fn_call.name,
                response={"result": tool_result_str},
                parts=image_parts or None,
            )
            tools.results.append(genai.types.Content(role="user", parts=[tool_part]))
        # Commit the tool turn atomically so a mid-tool error never leaves an
        # unanswered function_call in the conversation reused by the next key.
        contents.append(tools.response.candidates[0].content)
        contents.extend(tools.results)
        pending_actions.extend(tools.actions)
        conversation.turn += 1

    raise RuntimeError("Gemini exceeded its tool round limit")


def _log_gemini_usage(
    response,
    provider: str,
    model: str,
    stage: str,
    turn: int,
    *,
    duration_ms: int | None = None,
) -> None:
    usage = getattr(response, "usage_metadata", None)
    if usage is not None:
        output = getattr(usage, "candidates_token_count", None)
        thoughts = getattr(usage, "thoughts_token_count", None)
        log_generation_usage(
            provider,
            model,
            stage,
            turn,
            getattr(usage, "prompt_token_count", None),
            getattr(usage, "cached_content_token_count", None) or 0,
            (output or 0) + (thoughts or 0) if output is not None or thoughts is not None else None,
            cached_output_tokens=getattr(usage, "cached_output_token_count", None),
            duration_ms=duration_ms,
        )


async def _dispatch_gemini_tool(
    fn_call,
    tool_context: ChatToolContext | None = None,
    *,
    analyze_image: ImageAnalyzer | None = None,
    image_budget: ImageBudget | None = None,
    staged_memory_writes: int = 0,
) -> tuple[str, dict | None]:
    return await dispatch_tool(
        "Gemini",
        fn_call.name,
        dict(fn_call.args or {}),
        tool_context,
        analyze_image=analyze_image,
        image_budget=image_budget,
        staged_memory_writes=staged_memory_writes,
    )
