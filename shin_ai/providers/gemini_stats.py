"""Platform-agnostic passive Gemini health reporting across chat and auxiliary pools."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from shin_ai.coordination.runtime import get_coordination_store
from shin_ai.providers.gemini_keys import get_api_keys
from shin_ai.providers.gemini_scheduler import (
    GeminiScheduler,
    SchedulerHealthSnapshot,
    _redact_secrets,
)
from shin_ai.providers.registry import reachable_gemini_pools
from shin_ai.settings import get_settings

STATS_HEADER = "**Gemini rotation**\nEligible keys can be tried now. Remaining Google quota is unknown."


@dataclass(frozen=True, slots=True)
class ProviderStatsSection:
    title: str
    snapshot: SchedulerHealthSnapshot


def sanitize_stats_label(value: str, *, max_length: int = 160) -> str:
    """Collapse whitespace, neutralize code fences, and cap length for display."""
    return " ".join(value.split()).replace("`", "'")[:max_length]


async def collect_gemini_stats() -> list[ProviderStatsSection]:
    """Read shared health across chat, preflight, and transcription Gemini pools."""
    from shin_ai.providers.gemini import get_gemini_scheduler

    settings = get_settings()
    ai = settings.ai
    chat_providers = [provider for provider in ai.providers.values() if provider.type == "gemini"]
    sections: list[ProviderStatsSection] = []

    for provider in chat_providers:
        scheduler = get_gemini_scheduler(provider)
        sections.append(
            ProviderStatsSection(
                title=f"Provider: {sanitize_stats_label(provider.name)}",
                snapshot=await scheduler.health_snapshot(),
            )
        )

    auxiliary = []
    if ai.preflight.enabled and ai.preflight.backend == "gemini_decision":
        auxiliary.append(("Preflight", ai.preflight))
    transcription = settings.transcription
    if "gemini" in transcription.providers and transcription.gemini.enabled:
        auxiliary.append(("Transcription", transcription.gemini))

    for title, config in auxiliary:
        for name, keys in reachable_gemini_pools(ai, config):
            scheduler = GeminiScheduler(
                keys,
                (config.model,),
                get_coordination_store(),
                reservation_seconds=settings.coordination.lease_seconds,
            )
            sections.append(
                ProviderStatsSection(
                    title=f"{title} ({sanitize_stats_label(name)})",
                    snapshot=await scheduler.health_snapshot(),
                )
            )

    return sections


def _known_api_key_values() -> tuple[str, ...]:
    values: list[str] = []
    try:
        settings = get_settings()
    except Exception:
        return ()
    for provider in settings.ai.providers.values():
        values.extend(provider.api_keys.values())
    values.extend(settings.ai.preflight.api_keys.values())
    values.extend(settings.transcription.gemini.api_keys.values())
    values.extend(get_api_keys().values())
    return tuple(dict.fromkeys(v for v in values if v))


def format_model_health(
    snapshot: SchedulerHealthSnapshot,
    *,
    detailed: bool = False,
    secrets: tuple[str, ...] = (),
) -> list[list[str]]:
    """Format each model in a snapshot into lines (summary + optional per-key issues)."""
    lines: list[list[str]] = []
    models = snapshot.models
    order = list(snapshot.model_order)
    unavailable = [name for name in models if name not in order]
    known_secrets = secrets or _known_api_key_values()

    for rank, model in enumerate(order + unavailable, 1):
        data = models[model]
        if data.available:
            priority = f"#{rank}"
        elif data.busy_keys:
            priority = "busy"
        else:
            priority = "unavailable"
        if data.slow:
            priority += " · slow"
        summary = (
            f"Model: {sanitize_stats_label(model)} ({priority})\n"
            f"Eligible keys: {data.eligible_keys}/{data.total_keys}"
            f" | Busy: {data.busy_keys} | Cooling: {data.cooling_keys}\n"
            f"  Last OK: {data.healthy_keys} | Unknown: {data.unknown_keys}"
            f" | Retryable: {data.retryable_keys}"
        )
        model_lines = [summary]
        if detailed:
            for pair in data.pairs:
                if pair.busy:
                    reason = "busy"
                elif pair.cooling:
                    expiry = pair.cooldown_until
                    when = (
                        datetime.fromtimestamp(expiry, UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
                        if expiry
                        else None
                    )
                    reason = pair.status + (f" until {when}" if when else " (temporary)")
                elif pair.slow:
                    reason = "slow, eligible"
                elif pair.status not in {"unknown", "healthy"}:
                    reason = f"retryable after {pair.status}"
                else:
                    continue
                detail = f"• {sanitize_stats_label(pair.key)}: {reason}"
                if pair.last_error and (pair.cooling or pair.status not in {"unknown", "healthy"}):
                    safe_error = sanitize_stats_label(
                        _redact_secrets(pair.last_error, known_secrets), max_length=80
                    )
                    if safe_error:
                        detail += f" — {safe_error}"
                model_lines.append(detail)
        lines.append(model_lines)
    return lines


async def get_gemini_stats_message(detailed: bool = False) -> str:
    """Return the complete passive health report without platform size limits."""
    sections = await collect_gemini_stats()
    if not sections:
        return "No Gemini providers configured."

    blocks = [STATS_HEADER]
    for section in sections:
        body = "\n\n".join(
            "\n".join(model_lines) for model_lines in format_model_health(section.snapshot, detailed=detailed)
        )
        blocks.append(f"**{section.title}**\n```\n{body}\n```")
    return "\n\n".join(blocks)
