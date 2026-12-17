"""Structured input, cache, and output counts for model generations."""

from __future__ import annotations

import contextvars
from contextlib import contextmanager

from shin_ai.utils.logger_config import logger

_last_execution: contextvars.ContextVar[dict[str, str | None] | None] = contextvars.ContextVar(
    "shinai_last_execution",
    default=None,
)
_local_tool_seconds: contextvars.ContextVar[list[float] | None] = contextvars.ContextVar(
    "shinai_local_tool_seconds",
    default=None,
)


@contextmanager
def capture_provider_execution():
    """Capture the winning provider name and model for an AI provider call."""
    info: dict[str, str | None] = {"provider": None, "model": None}
    token = _last_execution.set(info)
    try:
        yield info
    finally:
        _last_execution.reset(token)


@contextmanager
def capture_local_tool_seconds():
    """Accumulate wall time spent inside local tools during a provider attempt."""
    bucket = [0.0]
    token = _local_tool_seconds.set(bucket)
    try:
        yield bucket
    finally:
        _local_tool_seconds.reset(token)


def record_local_tool_seconds(seconds: float) -> None:
    """Exclude local tool wall time from the outer provider router deadline."""
    if seconds <= 0:
        return
    bucket = _local_tool_seconds.get()
    if bucket is not None:
        bucket[0] += seconds


def record_provider_execution(provider: str | None, model: str | None) -> None:
    """Record the provider and model that served the current call."""
    info = _last_execution.get()
    if info is None:
        return
    if provider is not None:
        info["provider"] = provider
    if model is not None:
        info["model"] = model


def log_generation_usage(
    provider: str,
    model: str | None,
    stage: str,
    turn: int,
    input_tokens: int | None,
    cached_tokens: int | None,
    output_tokens: int | None,
    *,
    duration_ms: int | None = None,
) -> None:
    cache_hit_ratio = (
        round(cached_tokens / input_tokens, 4)
        if input_tokens and input_tokens > 0 and cached_tokens is not None
        else None
    )
    uncached_input_tokens = (
        max(0, input_tokens - cached_tokens)
        if input_tokens is not None and cached_tokens is not None
        else None
    )
    cache_hit_pct = f"{cache_hit_ratio * 100:.1f}%" if cache_hit_ratio is not None else "-"
    logger.info(
        "Model usage — provider=%s model=%s stage=%s turn=%d input=%s cached=%s output=%s cache_hit=%s duration_ms=%s",
        provider,
        model,
        stage,
        turn,
        input_tokens,
        cached_tokens,
        output_tokens,
        cache_hit_pct,
        duration_ms if duration_ms is not None else "-",
        extra={
            "event_name": "provider.usage",
            "event_fields": {
                "provider": provider,
                "model": model,
                "stage": stage,
                "turn": turn,
                "input_tokens": input_tokens,
                "cached_tokens": cached_tokens,
                "uncached_input_tokens": uncached_input_tokens,
                "cache_hit_ratio": cache_hit_ratio,
                "output_tokens": output_tokens,
                "duration_ms": duration_ms,
            },
        },
    )
