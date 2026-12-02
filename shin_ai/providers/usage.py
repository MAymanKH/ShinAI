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
) -> None:
    logger.info(
        "Model usage — provider=%s model=%s stage=%s turn=%d input=%s cached=%s output=%s",
        provider,
        model,
        stage,
        turn,
        input_tokens,
        cached_tokens,
        output_tokens,
        extra={
            "event_name": "provider.usage",
            "event_fields": {
                "provider": provider,
                "model": model,
                "stage": stage,
                "turn": turn,
                "input_tokens": input_tokens,
                "cached_tokens": cached_tokens,
                "output_tokens": output_tokens,
            },
        },
    )
