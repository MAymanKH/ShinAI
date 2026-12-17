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
from shin_ai.settings import ProviderSettings, get_settings

STATS_HEADER = "**Gemini rotation**\nEligible keys can be tried now. Remaining Google quota is unknown."


@dataclass(frozen=True, slots=True)
class ProviderStatsSection:
    title: str
    snapshot: SchedulerHealthSnapshot


def sanitize_stats_label(value: str, *, max_length: int = 160) -> str:
    """Collapse whitespace, neutralize code fences, and cap length for display."""
    return " ".join(value.split()).replace("`", "'")[:max_length]


def _resolve_provider_keys(provider: ProviderSettings) -> dict[str, str]:
    loaded = get_api_keys()
    keys = {alias: loaded[alias] for alias in provider.api_keys if alias in loaded}
    return keys or dict(provider.api_keys)


def _default_gemini_provider(providers: dict[str, ProviderSettings], primary: str) -> ProviderSettings | None:
    primary_provider = providers.get(primary)
    if primary_provider is not None and primary_provider.type == "gemini" and not primary_provider.chats:
        return primary_provider
    for provider in providers.values():
        if provider.type == "gemini" and not provider.chats:
            return provider
    for provider in providers.values():
        if provider.type == "gemini":
            return provider
    return None


def _auxiliary_pool_scheduler(
    *,
    configured_keys: dict[str, str],
    configured_provider_name: str | None,
    model: str,
    providers: dict[str, ProviderSettings],
    primary: str,
    lease_seconds: float,
    chat_schedulers: dict[str, GeminiScheduler],
) -> tuple[str, GeminiScheduler] | None:
    if configured_keys:
        store = next(iter(chat_schedulers.values())).store if chat_schedulers else get_coordination_store()
        return "dedicated", GeminiScheduler(
            configured_keys, (model,), store, reservation_seconds=lease_seconds
        )

    provider = (
        providers.get(configured_provider_name)
        if configured_provider_name is not None
        else _default_gemini_provider(providers, primary)
    )
    if provider is None or provider.type != "gemini":
        return None

    keys = _resolve_provider_keys(provider)
    if not keys:
        return None
    base_scheduler = chat_schedulers.get(provider.name)
    store = base_scheduler.store if base_scheduler is not None else get_coordination_store()
    return provider.name, GeminiScheduler(keys, (model,), store, reservation_seconds=lease_seconds)


async def collect_gemini_stats() -> list[ProviderStatsSection]:
    """Read shared health across chat, preflight, and transcription Gemini pools."""
    from shin_ai.providers.gemini import get_gemini_scheduler

    settings = get_settings()
    ai = settings.ai
    chat_providers = [provider for provider in ai.providers.values() if provider.type == "gemini"]
    chat_schedulers: dict[str, GeminiScheduler] = {}
    sections: list[ProviderStatsSection] = []

    for provider in chat_providers:
        scheduler = get_gemini_scheduler(provider)
        chat_schedulers[provider.name] = scheduler
        sections.append(
            ProviderStatsSection(
                title=f"Provider: {sanitize_stats_label(provider.name)}",
                snapshot=await scheduler.health_snapshot(),
            )
        )

    lease_seconds = settings.coordination.lease_seconds
    preflight = ai.preflight
    if preflight.enabled and preflight.backend == "gemini_decision":
        resolved = _auxiliary_pool_scheduler(
            configured_keys=preflight.api_keys,
            configured_provider_name=preflight.provider,
            model=preflight.model,
            providers=ai.providers,
            primary=ai.primary,
            lease_seconds=lease_seconds,
            chat_schedulers=chat_schedulers,
        )
        if resolved is not None:
            pool_label, scheduler = resolved
            sections.append(
                ProviderStatsSection(
                    title=f"Preflight ({sanitize_stats_label(pool_label)})",
                    snapshot=await scheduler.health_snapshot(),
                )
            )

    transcription = settings.transcription
    if "gemini" in transcription.providers and transcription.gemini.enabled:
        resolved = _auxiliary_pool_scheduler(
            configured_keys=transcription.gemini.api_keys,
            configured_provider_name=transcription.gemini.provider,
            model=transcription.gemini.model,
            providers=ai.providers,
            primary=ai.primary,
            lease_seconds=lease_seconds,
            chat_schedulers=chat_schedulers,
        )
        if resolved is not None:
            pool_label, scheduler = resolved
            sections.append(
                ProviderStatsSection(
                    title=f"Transcription ({sanitize_stats_label(pool_label)})",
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
