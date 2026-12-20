"""Cloud audio transcription backends (Gemini Transcribe 1 and Groq Whisper)."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import inspect
import io
import time
from typing import Any

from openai import AsyncOpenAI

from shin_ai.coordination.runtime import get_coordination_store
from shin_ai.providers.gemini_errors import (
    GeminiFailure,
    GeminiFailureKind,
    classify_gemini_error,
)
from shin_ai.providers.gemini_scheduler import GeminiScheduler
from shin_ai.providers.registry import resolve_gemini_pool
from shin_ai.providers.usage import log_generation_usage
from shin_ai.settings import (
    GeminiTranscriptionSettings,
    GroqTranscriptionSettings,
    get_settings,
)
from shin_ai.utils.logger_config import logger

_GEMINI_SUPPORTED_MIMES = frozenset(
    {
        "audio/wav",
        "audio/mp3",
        "audio/aiff",
        "audio/aac",
        "audio/ogg",
        "audio/flac",
        "audio/mpeg",
        "audio/m4a",
        "audio/l16",
        "audio/opus",
        "audio/alaw",
        "audio/mulaw",
        "audio/webm",
    }
)

_MIME_ALIASES = {
    "audio/mp4": "audio/m4a",
    "audio/x-m4a": "audio/m4a",
    "audio/x-wav": "audio/wav",
    "audio/x-flac": "audio/flac",
    "audio/mpga": "audio/mpeg",
}

_GROQ_UPLOAD_MAP = {
    "audio/ogg": ("audio.ogg", "audio/ogg"),
    "audio/opus": ("audio.ogg", "audio/ogg"),
    "audio/mpeg": ("audio.mp3", "audio/mpeg"),
    "audio/mp3": ("audio.mp3", "audio/mpeg"),
    "audio/m4a": ("audio.m4a", "audio/mp4"),
    "audio/mp4": ("audio.m4a", "audio/mp4"),
    "audio/wav": ("audio.wav", "audio/wav"),
    "audio/flac": ("audio.flac", "audio/flac"),
    "audio/webm": ("audio.webm", "audio/webm"),
    "audio/aac": ("audio.m4a", "audio/mp4"),
}


class BackendUnavailable(Exception):
    """Raised when a transcription backend is disabled, unconfigured, or cooling down."""


_gemini_transcription_schedulers: dict[tuple[str, str, str], GeminiScheduler] = {}
_groq_clients: dict[str, AsyncOpenAI] = {}
_groq_clients_lock = asyncio.Lock()


def normalize_audio_mime_type(mime_type: str) -> str:
    """Strip MIME parameters and map common container aliases."""
    normalized = (mime_type or "").split(";", 1)[0].strip().lower()
    if not normalized:
        return "audio/ogg"
    return _MIME_ALIASES.get(normalized, normalized)


def _gemini_mime_type(mime_type: str) -> str:
    normalized = normalize_audio_mime_type(mime_type)
    return normalized if normalized in _GEMINI_SUPPORTED_MIMES else "audio/ogg"


def _groq_upload_info(mime_type: str) -> tuple[str, str]:
    normalized = normalize_audio_mime_type(mime_type)
    return _GROQ_UPLOAD_MAP.get(normalized, ("audio.ogg", "audio/ogg"))


def _get_genai_client(api_key: str):
    """Lazily reuse the Gemini provider's cached genai.Client pool."""
    from shin_ai.providers.gemini import _get_genai_client as provider_genai_client

    return provider_genai_client(api_key)


def _keys_fingerprint(keys: dict[str, str]) -> str:
    joined = "|".join(
        f"{alias}={hashlib.sha256(val.encode('utf-8')).hexdigest()[:12]}"
        for alias, val in sorted(keys.items())
    )
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


def _get_gemini_transcription_scheduler(pool_name: str, keys: dict[str, str], model: str) -> GeminiScheduler:
    cache_key = (pool_name, model, _keys_fingerprint(keys))
    scheduler = _gemini_transcription_schedulers.get(cache_key)
    if scheduler is None:
        scheduler = GeminiScheduler(
            keys,
            (model,),
            get_coordination_store(),
            reservation_seconds=get_settings().coordination.lease_seconds,
        )
        _gemini_transcription_schedulers[cache_key] = scheduler
    return scheduler


def _build_gemini_transcription_config(gemini_cfg: GeminiTranscriptionSettings) -> dict[str, Any]:
    transcription_config: dict[str, Any] = {"mode": {"type": gemini_cfg.mode}}
    if gemini_cfg.language_codes:
        transcription_config["language_codes"] = list(gemini_cfg.language_codes)
    if gemini_cfg.custom_vocabulary:
        transcription_config["custom_vocabulary"] = list(gemini_cfg.custom_vocabulary)
    return {"transcription_config": transcription_config}


def _extract_interaction_text(response: Any) -> str:
    """Extract transcript text from a Gemini Interaction response."""
    status = str(getattr(response, "status", "") or "").strip().lower()
    errors = getattr(response, "errors", None)

    output_text = getattr(response, "output_text", None)
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    collected: list[str] = []
    steps = getattr(response, "steps", None)
    if isinstance(steps, list):
        for step in steps:
            step_type = step.get("type") if isinstance(step, dict) else getattr(step, "type", None)
            if step_type != "model_output":
                continue
            content = step.get("content") if isinstance(step, dict) else getattr(step, "content", None)
            if not isinstance(content, list):
                continue
            for item in content:
                item_type = item.get("type") if isinstance(item, dict) else getattr(item, "type", None)
                if item_type != "text":
                    continue
                text = item.get("text") if isinstance(item, dict) else getattr(item, "text", None)
                if isinstance(text, str) and text.strip():
                    collected.append(text.strip())

    if not collected:
        outputs = getattr(response, "outputs", None)
        if isinstance(outputs, list):
            for item in outputs:
                text = item.get("text") if isinstance(item, dict) else getattr(item, "text", None)
                if isinstance(text, str) and text.strip():
                    collected.append(text.strip())

    if collected:
        return "\n".join(collected).strip()

    if status in {"failed", "cancelled"} or errors:
        detail = str(errors)[:200] if errors else f"status={status}"
        raise RuntimeError(f"Gemini Transcribe interaction failed: {detail}")

    return ""


def _usage_field(usage: Any, name: str) -> int | None:
    value = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _log_interaction_usage(
    response: Any,
    provider_name: str,
    model: str,
    *,
    duration_ms: int | None = None,
) -> None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return
    input_tokens = _usage_field(usage, "total_input_tokens")
    cached_tokens = _usage_field(usage, "total_cached_tokens")
    output = _usage_field(usage, "total_output_tokens")
    thoughts = _usage_field(usage, "total_thought_tokens")
    output_tokens = (output or 0) + (thoughts or 0) if output is not None or thoughts is not None else None
    if input_tokens is None and cached_tokens is None and output_tokens is None:
        return
    log_generation_usage(
        provider_name,
        model,
        "transcription",
        1,
        input_tokens,
        cached_tokens or 0,
        output_tokens,
        duration_ms=duration_ms,
    )


async def _call_gemini_transcribe_once(
    api_key: str,
    audio_bytes: bytes,
    mime_type: str,
    gemini_cfg: GeminiTranscriptionSettings,
    *,
    provider_name: str = "transcription:gemini",
) -> str:
    client = _get_genai_client(api_key)
    normalized_mime = _gemini_mime_type(mime_type)
    generation_config = _build_gemini_transcription_config(gemini_cfg)
    timeout = gemini_cfg.timeout_seconds
    uploaded_file = None

    try:
        if len(audio_bytes) <= gemini_cfg.inline_max_bytes:
            audio_input: dict[str, Any] = {
                "type": "audio",
                "data": base64.b64encode(audio_bytes).decode("ascii"),
                "mime_type": normalized_mime,
            }
        else:
            uploaded_file = await asyncio.wait_for(
                client.aio.files.upload(
                    file=io.BytesIO(audio_bytes),
                    config={"mime_type": normalized_mime},
                ),
                timeout=timeout,
            )
            audio_input = {
                "type": "audio",
                "uri": uploaded_file.uri,
                "mime_type": normalized_mime,
            }

        call_started = time.monotonic()
        response = await asyncio.wait_for(
            client.aio.interactions.create(
                model=gemini_cfg.model,
                input=[audio_input],
                generation_config=generation_config,
                store=False,
                timeout=timeout,
            ),
            timeout=timeout,
        )
        duration_ms = round((time.monotonic() - call_started) * 1_000)
        _log_interaction_usage(response, provider_name, gemini_cfg.model, duration_ms=duration_ms)
        return _extract_interaction_text(response)
    finally:
        if uploaded_file is not None and getattr(uploaded_file, "name", None):
            try:
                await asyncio.wait_for(
                    client.aio.files.delete(name=uploaded_file.name),
                    timeout=10.0,
                )
            except Exception:
                logger.debug("Failed to delete temporary Gemini uploaded audio file '%s'", uploaded_file.name)


async def transcribe_with_gemini(
    audio_bytes: bytes,
    mime_type: str,
    *,
    platform: str | None = None,
    chat_id: int | str | None = None,
) -> str:
    """Transcribe audio with Gemini Transcribe using the shared key scheduler."""
    settings = get_settings()
    gemini_cfg = settings.transcription.gemini
    if not gemini_cfg.enabled:
        raise BackendUnavailable("Gemini transcription is disabled")
    pool = resolve_gemini_pool(
        settings.ai,
        gemini_cfg,
        platform=platform,
        chat_id=chat_id,
        dedicated_name="transcription:gemini",
    )
    if pool is None:
        raise BackendUnavailable("No eligible Gemini transcription provider with keys for this chat")
    pool_name, keys = pool
    scheduler = _get_gemini_transcription_scheduler(pool_name, keys, gemini_cfg.model)

    tried_keys: set[str] = set()
    last_exception: Exception | None = None
    slow_failures = 0
    max_slow_failures = 2
    budget_seconds = max(gemini_cfg.timeout_seconds * 1.5, 60.0)
    started = time.monotonic()

    while len(tried_keys) < len(scheduler.keys):
        if time.monotonic() - started >= budget_seconds:
            break
        reservation = await scheduler.reserve(gemini_cfg.model, excluded_keys=tried_keys)
        if reservation is None:
            break
        tried_keys.add(reservation.key_name)
        try:
            text = await _call_gemini_transcribe_once(
                reservation.api_key,
                audio_bytes,
                mime_type,
                gemini_cfg,
                provider_name=pool_name,
            )
            await reservation.succeeded()
            return text
        except asyncio.CancelledError:
            await reservation.failed(
                GeminiFailure(
                    kind=GeminiFailureKind.TIMEOUT,
                    status_code=None,
                    retry_after_seconds=None,
                    message="transcription cancelled",
                )
            )
            raise
        except Exception as error:
            last_exception = error
            failure = classify_gemini_error(error)
            if failure.kind == GeminiFailureKind.INVALID_REQUEST:
                # Bad input or unsupported format will fail on every key; release
                # without cooling down healthy keys and fall back immediately.
                await reservation.release()
                logger.warning(
                    "Gemini transcription rejected request — model=%s key=%s status=%s error=%s",
                    gemini_cfg.model,
                    reservation.key_name,
                    failure.status_code,
                    failure.message,
                    extra={"event_name": "transcription.retry"},
                )
                break

            await reservation.failed(failure)
            logger.info(
                "Gemini transcription retry — model=%s key=%s reason=%s status=%s",
                gemini_cfg.model,
                reservation.key_name,
                failure.kind.value,
                failure.status_code,
                extra={"event_name": "transcription.retry"},
            )
            if failure.kind not in {GeminiFailureKind.RATE_LIMIT, GeminiFailureKind.AUTHENTICATION}:
                slow_failures += 1
                if slow_failures >= max_slow_failures:
                    break

    if last_exception is not None:
        raise last_exception
    raise BackendUnavailable("No eligible Gemini key is currently available for transcription")


def _resolve_groq_credentials(
    groq_cfg: GroqTranscriptionSettings,
    *,
    platform: str | None = None,
    chat_id: int | str | None = None,
) -> tuple[str, str]:
    if not groq_cfg.enabled:
        raise BackendUnavailable("Groq transcription is disabled")

    if groq_cfg.api_key:
        return groq_cfg.api_key, groq_cfg.base_url

    settings = get_settings()
    if groq_cfg.provider is not None:
        provider = settings.ai.providers.get(groq_cfg.provider)
        if provider is None or provider.type != "openai" or not provider.api_key:
            raise BackendUnavailable(f"Groq transcription provider '{groq_cfg.provider}' has no API key")
        if not provider.is_available_for(platform, chat_id):
            raise BackendUnavailable(
                f"Groq transcription provider '{groq_cfg.provider}' is not eligible for this chat"
            )
        return provider.api_key, provider.base_url or groq_cfg.base_url

    eligible = [
        provider
        for provider in settings.ai.providers.values()
        if provider.type == "openai"
        and provider.api_key
        and provider.base_url
        and "api.groq.com" in provider.base_url.lower()
        and provider.is_available_for(platform, chat_id)
    ]
    selected = next((provider for provider in eligible if provider.chats), eligible[0] if eligible else None)
    if selected is None or not selected.api_key:
        raise BackendUnavailable("No Groq API key configured for transcription")
    return selected.api_key, selected.base_url or groq_cfg.base_url


def _groq_cooldown_key(api_key: str, model: str) -> str:
    cred_id = hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:20]
    safe_model = model.replace(":", "_").replace("/", "_")
    return f"transcription:groq:cooldown:{safe_model}:{cred_id}"


async def _get_groq_client(api_key: str, base_url: str) -> AsyncOpenAI:
    key_digest = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
    cache_key = f"{base_url}:{key_digest}"
    client = _groq_clients.get(cache_key)
    if client is None:
        async with _groq_clients_lock:
            client = _groq_clients.get(cache_key)
            if client is None:
                client = AsyncOpenAI(
                    api_key=api_key,
                    base_url=base_url,
                    max_retries=0,
                )
                _groq_clients[cache_key] = client
    return client


async def transcribe_with_groq(
    audio_bytes: bytes,
    mime_type: str,
    *,
    platform: str | None = None,
    chat_id: int | str | None = None,
) -> str:
    """Transcribe audio with Groq's OpenAI-compatible Whisper endpoint."""
    groq_cfg = get_settings().transcription.groq
    api_key, base_url = _resolve_groq_credentials(groq_cfg, platform=platform, chat_id=chat_id)

    if len(audio_bytes) > groq_cfg.max_file_bytes:
        raise BackendUnavailable(
            f"Audio ({len(audio_bytes)} bytes) exceeds Groq limit ({groq_cfg.max_file_bytes} bytes)"
        )

    store = get_coordination_store()
    cooldown_key = _groq_cooldown_key(api_key, groq_cfg.model)
    if await store.get(cooldown_key) is not None:
        raise BackendUnavailable("Groq transcription is temporarily on cooldown")

    client = await _get_groq_client(api_key, base_url)
    filename, content_type = _groq_upload_info(mime_type)
    kwargs: dict[str, Any] = {
        "file": (filename, audio_bytes, content_type),
        "model": groq_cfg.model,
        "response_format": "json",
        "timeout": groq_cfg.timeout_seconds,
    }
    if groq_cfg.language.lower() != "auto":
        kwargs["language"] = groq_cfg.language
    if groq_cfg.prompt:
        kwargs["prompt"] = groq_cfg.prompt

    try:
        response = await asyncio.wait_for(
            client.audio.transcriptions.create(**kwargs),
            timeout=groq_cfg.timeout_seconds,
        )
    except Exception as error:
        failure = classify_gemini_error(error)
        if failure.kind == GeminiFailureKind.RATE_LIMIT:
            cooldown = max(1.0, failure.retry_after_seconds or groq_cfg.cooldown_seconds)
            await store.set(cooldown_key, failure.message[:200], ttl_seconds=cooldown)
            logger.info(
                "Groq transcription rate-limited — model=%s cooldown=%.0fs",
                groq_cfg.model,
                cooldown,
                extra={"event_name": "transcription.cooldown"},
            )
        elif failure.kind == GeminiFailureKind.AUTHENTICATION:
            await store.set(cooldown_key, failure.message[:200], ttl_seconds=3_600.0)
            logger.warning(
                "Groq transcription authentication failed — model=%s cooldown=3600s",
                groq_cfg.model,
                extra={"event_name": "transcription.cooldown"},
            )
        raise

    if isinstance(response, str):
        return response.strip()
    return str(getattr(response, "text", "") or "").strip()


async def close_transcription_backends() -> None:
    """Release cached Groq HTTP clients and process-local Gemini transcription schedulers."""
    _gemini_transcription_schedulers.clear()
    async with _groq_clients_lock:
        clients = list({id(client): client for client in _groq_clients.values()}.values())
        _groq_clients.clear()

    async def _close(client: AsyncOpenAI) -> None:
        try:
            result = client.close()
            if inspect.isawaitable(result):
                await result
        except Exception:
            logger.exception("Failed to close a Groq transcription client")

    if clients:
        await asyncio.gather(*(_close(client) for client in clients))
