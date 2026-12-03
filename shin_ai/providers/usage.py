"""Structured input, cache, and output counts for model generations."""

from shin_ai.utils.logger_config import logger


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
