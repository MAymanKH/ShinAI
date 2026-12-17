"""Gemini Decisions API client for low-latency binary classification (preflight)."""

from __future__ import annotations

import asyncio
import hashlib
import math
import time
from dataclasses import dataclass
from typing import Any

import httpx

from shin_ai.coordination.runtime import get_coordination_store
from shin_ai.providers.gemini_errors import (
    GeminiFailure,
    GeminiFailureKind,
    classify_gemini_error,
)
from shin_ai.providers.gemini_keys import get_api_keys
from shin_ai.providers.gemini_scheduler import GeminiScheduler
from shin_ai.providers.registry import get_first_gemini_provider
from shin_ai.providers.usage import log_generation_usage
from shin_ai.settings import PreflightSettings, ProviderSettings, get_settings
from shin_ai.utils.logger_config import logger

GEMINI_DECISIONS_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"


@dataclass(frozen=True, slots=True)
class DecisionResult:
    probability: float
    confidence: float | None
    input_tokens: int | None
    model: str
    provider: str


class _DecisionHTTPError(RuntimeError):
    """HTTP error with status_code and response attached for classify_gemini_error."""

    def __init__(self, status_code: int, message: str, response: httpx.Response) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.response = response


_decision_schedulers: dict[tuple[str, str, str], GeminiScheduler] = {}
_http_client: httpx.AsyncClient | None = None
_http_client_loop: asyncio.AbstractEventLoop | None = None


def _keys_fingerprint(keys: dict[str, str]) -> str:
    joined = "|".join(
        f"{alias}={hashlib.sha256(val.encode('utf-8')).hexdigest()[:12]}"
        for alias, val in sorted(keys.items())
    )
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


def _resolve_decision_pool(
    preflight_cfg: PreflightSettings,
    *,
    platform: str | None = None,
    chat_id: int | str | None = None,
) -> tuple[str, dict[str, str]]:
    if preflight_cfg.api_keys:
        return "preflight:gemini", dict(preflight_cfg.api_keys)

    settings = get_settings()
    provider: ProviderSettings | None
    if preflight_cfg.provider is not None:
        provider = settings.ai.providers.get(preflight_cfg.provider)
        if provider is None or provider.type != "gemini":
            raise ValueError(f"Gemini preflight provider '{preflight_cfg.provider}' not found.")
        if not provider.is_available_for(platform, chat_id):
            raise ValueError(
                f"Gemini preflight provider '{preflight_cfg.provider}' is not eligible for this chat."
            )
    else:
        provider = get_first_gemini_provider(platform, chat_id)
        if provider is None:
            raise ValueError("No eligible Gemini provider configured for this chat.")

    loaded = get_api_keys()
    keys = {alias: loaded[alias] for alias in provider.api_keys if alias in loaded}
    if not keys:
        keys = dict(provider.api_keys)
    if not keys:
        raise ValueError(f"Gemini provider '{provider.name}' has no API keys.")
    return provider.name, keys


def _get_decision_scheduler(pool_name: str, keys: dict[str, str], model: str) -> GeminiScheduler:
    cache_key = (pool_name, model, _keys_fingerprint(keys))
    scheduler = _decision_schedulers.get(cache_key)
    if scheduler is None:
        scheduler = GeminiScheduler(
            keys,
            (model,),
            get_coordination_store(),
            reservation_seconds=get_settings().coordination.lease_seconds,
        )
        _decision_schedulers[cache_key] = scheduler
    return scheduler


async def _get_http_client() -> httpx.AsyncClient:
    global _http_client, _http_client_loop
    loop = asyncio.get_running_loop()
    if _http_client is None or _http_client.is_closed or _http_client_loop is not loop:
        _http_client = httpx.AsyncClient()
        _http_client_loop = loop
    return _http_client


async def close_gemini_decision_client() -> None:
    """Close the cached Decisions HTTP client and reset process-local schedulers."""
    global _http_client, _http_client_loop
    _decision_schedulers.clear()
    client, _http_client = _http_client, None
    _http_client_loop = None
    if client is not None and not client.is_closed:
        try:
            await client.aclose()
        except Exception:
            logger.exception("Failed to close Gemini Decisions HTTP client")


def _extract_input_tokens(data: dict[str, Any]) -> int | None:
    usage = data.get("usage")
    if isinstance(usage, dict):
        for field in ("total_input_tokens", "prompt_token_count", "total_tokens"):
            value = usage.get(field)
            if isinstance(value, int):
                return value
    usage_meta = data.get("usageMetadata")
    if isinstance(usage_meta, dict):
        for field in ("promptTokenCount", "totalTokenCount"):
            value = usage_meta.get(field)
            if isinstance(value, int):
                return value
    return None


def _parse_noul_response(
    data: dict[str, Any],
    question_id: str,
    *,
    model: str,
    provider: str,
) -> DecisionResult:
    answers = data.get("answers")
    if not isinstance(answers, dict) or question_id not in answers:
        raise RuntimeError(f"Gemini Decision response missing answer for '{question_id}'")
    answer = answers[question_id]
    if not isinstance(answer, dict):
        raise RuntimeError(f"Gemini Decision answer for '{question_id}' is malformed")

    raw_prob = answer.get("noul")
    if not isinstance(raw_prob, (int, float)) or isinstance(raw_prob, bool):
        raise RuntimeError(f"Gemini Decision answer for '{question_id}' missing 'noul' probability")
    probability = float(raw_prob)
    if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise RuntimeError(f"Gemini Decision 'noul' probability out of range: {probability!r}")

    raw_conf = answer.get("confidence")
    confidence: float | None = None
    if isinstance(raw_conf, (int, float)) and not isinstance(raw_conf, bool):
        parsed_conf = float(raw_conf)
        if math.isfinite(parsed_conf):
            confidence = parsed_conf

    return DecisionResult(
        probability=probability,
        confidence=confidence,
        input_tokens=_extract_input_tokens(data),
        model=model,
        provider=provider,
    )


async def _post_decision(
    api_key: str,
    payload: dict[str, Any],
    *,
    timeout_seconds: float,
) -> dict[str, Any]:
    client = await _get_http_client()
    response = await client.post(
        GEMINI_DECISIONS_URL,
        headers={
            "x-goog-api-key": api_key,
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=timeout_seconds,
    )
    if response.status_code >= 400:
        detail = response.text.strip() or f"HTTP {response.status_code}"
        raise _DecisionHTTPError(response.status_code, detail, response)
    decoded = response.json()
    if not isinstance(decoded, dict):
        raise RuntimeError("Gemini Decision response was not a JSON object")
    return decoded


async def evaluate_gemini_decision(
    *,
    input_text: str,
    question_id: str,
    instructions: str,
    true_description: str,
    false_description: str,
    platform: str | None = None,
    chat_id: int | str | None = None,
    timeout_seconds: float | None = None,
) -> DecisionResult:
    """Evaluate a single yes/no (noul) question with Gemini Decision 2."""
    ai_settings = get_settings().ai
    preflight_cfg = ai_settings.preflight
    timeout = (
        timeout_seconds
        if timeout_seconds is not None
        else (preflight_cfg.timeout_seconds or ai_settings.preflight_timeout_seconds)
    )
    pool_name, keys = _resolve_decision_pool(preflight_cfg, platform=platform, chat_id=chat_id)
    scheduler = _get_decision_scheduler(pool_name, keys, preflight_cfg.model)

    payload: dict[str, Any] = {
        "model": preflight_cfg.model,
        "input": input_text,
        "questions": {
            question_id: {
                "type": "noul",
                "instructions": instructions,
                "criteria": {
                    "true_description": true_description,
                    "false_description": false_description,
                },
            }
        },
    }

    tried_keys: set[str] = set()
    last_exception: Exception | None = None
    slow_failures = 0
    max_slow_failures = 2
    started = time.monotonic()

    while len(tried_keys) < len(scheduler.keys):
        remaining = timeout - (time.monotonic() - started)
        if remaining <= 0.1:
            break
        reservation = await scheduler.reserve(preflight_cfg.model, excluded_keys=tried_keys)
        if reservation is None:
            break
        tried_keys.add(reservation.key_name)
        call_started = time.monotonic()
        try:
            # Leave time for one more key when the first connection hangs.
            attempt_timeout = (
                min(remaining, timeout / 2)
                if len(tried_keys) < len(scheduler.keys) and not slow_failures
                else remaining
            )
            data = await asyncio.wait_for(
                _post_decision(reservation.api_key, payload, timeout_seconds=attempt_timeout),
                timeout=attempt_timeout,
            )
            result = _parse_noul_response(
                data,
                question_id,
                model=preflight_cfg.model,
                provider=pool_name,
            )
            await reservation.succeeded()
            duration_ms = round((time.monotonic() - call_started) * 1_000)
            if result.input_tokens is not None:
                log_generation_usage(
                    pool_name,
                    preflight_cfg.model,
                    "preflight",
                    1,
                    result.input_tokens,
                    0,
                    0,
                    duration_ms=duration_ms,
                )
            return result
        except asyncio.CancelledError:
            await reservation.failed(
                GeminiFailure(
                    kind=GeminiFailureKind.TIMEOUT,
                    status_code=None,
                    retry_after_seconds=None,
                    message="preflight decision cancelled",
                )
            )
            raise
        except Exception as error:
            last_exception = error
            failure = classify_gemini_error(error)
            if failure.kind == GeminiFailureKind.INVALID_REQUEST:
                await reservation.release()
                logger.warning(
                    "Gemini Decision rejected request — model=%s key=%s status=%s error=%s",
                    preflight_cfg.model,
                    reservation.key_name,
                    failure.status_code,
                    failure.message,
                    extra={"event_name": "provider.retry"},
                )
                break

            await reservation.failed(failure)
            logger.info(
                "Gemini Decision retry — model=%s key=%s reason=%s status=%s",
                preflight_cfg.model,
                reservation.key_name,
                failure.kind.value,
                failure.status_code,
                extra={"event_name": "provider.retry"},
            )
            if failure.kind not in {GeminiFailureKind.RATE_LIMIT, GeminiFailureKind.AUTHENTICATION}:
                slow_failures += 1
                if slow_failures >= max_slow_failures:
                    break

    if last_exception is not None:
        raise last_exception
    raise RuntimeError("No eligible Gemini key is currently available for preflight decision")
