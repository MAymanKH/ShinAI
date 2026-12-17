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

STATS_TITLE = "Gemini rotation"
STATS_SUBTITLE = "Eligible keys can be tried now; Google quota is unknown."
STATS_HEADER = f"**{STATS_TITLE}**\n{STATS_SUBTITLE}"


@dataclass(frozen=True, slots=True)
class ProviderStatsSection:
    title: str
    snapshot: SchedulerHealthSnapshot


@dataclass(frozen=True, slots=True)
class KeyIssueEntry:
    key: str
    reason: str
    error: str | None = None


@dataclass(frozen=True, slots=True)
class ModelHealthEntry:
    model: str
    rank: int | None
    state: str
    slow: bool
    eligible_keys: int
    total_keys: int
    busy_keys: int
    cooling_keys: int
    healthy_keys: int
    unknown_keys: int
    retryable_keys: int
    issues: tuple[KeyIssueEntry, ...] = ()


def sanitize_stats_label(value: str, *, max_length: int = 160) -> str:
    """Collapse whitespace, neutralize code fences, and cap length for display."""
    return " ".join(value.split()).replace("`", "'")[:max_length]


async def collect_gemini_stats(*, include_auxiliary: bool = False) -> list[ProviderStatsSection]:
    """Read shared health across chat Gemini pools, and optionally auxiliary pools."""
    from shin_ai.providers.gemini import get_gemini_scheduler

    settings = get_settings()
    ai = settings.ai
    chat_providers = [provider for provider in ai.providers.values() if provider.type == "gemini"]
    sections: list[ProviderStatsSection] = []

    for provider in chat_providers:
        scheduler = get_gemini_scheduler(provider)
        sections.append(
            ProviderStatsSection(
                title=sanitize_stats_label(provider.name),
                snapshot=await scheduler.health_snapshot(),
            )
        )

    if not include_auxiliary:
        return sections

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
                    title=f"{title} · {sanitize_stats_label(name)}",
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


def summarize_model_health(
    snapshot: SchedulerHealthSnapshot,
    *,
    detailed: bool = False,
    secrets: tuple[str, ...] = (),
) -> list[ModelHealthEntry]:
    """Build ordered, redacted health summaries for every model in a snapshot."""
    entries: list[ModelHealthEntry] = []
    models = snapshot.models
    order = list(snapshot.model_order)
    unavailable = [name for name in models if name not in order]
    known_secrets = secrets or _known_api_key_values()

    for rank, model in enumerate(order + unavailable, 1):
        data = models[model]
        if data.available:
            entry_rank: int | None = rank
            state = "available"
        elif data.busy_keys:
            entry_rank = None
            state = "busy"
        else:
            entry_rank = None
            state = "unavailable"

        issues: list[KeyIssueEntry] = []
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
                safe_error: str | None = None
                if pair.last_error and (pair.cooling or pair.status not in {"unknown", "healthy"}):
                    redacted = sanitize_stats_label(
                        _redact_secrets(pair.last_error, known_secrets), max_length=80
                    )
                    safe_error = redacted or None
                issues.append(
                    KeyIssueEntry(
                        key=sanitize_stats_label(pair.key),
                        reason=reason,
                        error=safe_error,
                    )
                )

        entries.append(
            ModelHealthEntry(
                model=sanitize_stats_label(model),
                rank=entry_rank,
                state=state,
                slow=data.slow,
                eligible_keys=data.eligible_keys,
                total_keys=data.total_keys,
                busy_keys=data.busy_keys,
                cooling_keys=data.cooling_keys,
                healthy_keys=data.healthy_keys,
                unknown_keys=data.unknown_keys,
                retryable_keys=data.retryable_keys,
                issues=tuple(issues),
            )
        )
    return entries


def status_indicator(entry: ModelHealthEntry) -> str:
    """Return a status dot reflecting immediate model health."""
    if entry.state == "unavailable":
        return "🔴"
    if entry.state == "busy" or entry.slow or entry.cooling_keys > 0:
        return "🟡"
    return "🟢"


def format_model_counts(entry: ModelHealthEntry, *, ratio: str | None = None) -> str:
    """Format key counts concisely, omitting zero sub-counts."""
    display_ratio = ratio or f"{entry.eligible_keys}/{entry.total_keys}"
    breakdown = [
        f"{count} {label}"
        for count, label in (
            (entry.healthy_keys, "ok"),
            (entry.unknown_keys, "unknown"),
            (entry.retryable_keys, "retryable"),
        )
        if count
    ]
    parts = [f"{display_ratio} eligible" + (f" ({', '.join(breakdown)})" if breakdown else "")]
    if entry.busy_keys:
        parts.append(f"{entry.busy_keys} busy")
    if entry.cooling_keys:
        parts.append(f"{entry.cooling_keys} cooling")
    return " · ".join(parts)


def format_model_health(
    snapshot: SchedulerHealthSnapshot,
    *,
    detailed: bool = False,
    secrets: tuple[str, ...] = (),
) -> list[list[str]]:
    """Format each model in a snapshot into lines (summary + optional per-key issues)."""
    lines: list[list[str]] = []
    for entry in summarize_model_health(snapshot, detailed=detailed, secrets=secrets):
        dot = status_indicator(entry)
        tags = []
        if entry.rank is None:
            tags.append(entry.state)
        if entry.slow:
            tags.append("slow")
        prefix = f"{dot} #{entry.rank} {entry.model}" if entry.rank is not None else f"{dot} {entry.model}"
        title = f"{prefix} · {' · '.join(tags)}" if tags else prefix
        summary = f"{title}\n{format_model_counts(entry)}"
        model_lines = [summary]
        for issue in entry.issues:
            detail = f"• {issue.key}: {issue.reason}"
            if issue.error:
                detail += f" — {issue.error}"
            model_lines.append(detail)
        lines.append(model_lines)
    return lines


async def get_gemini_stats_message(detailed: bool = False, *, include_auxiliary: bool = False) -> str:
    """Return the complete passive health report without platform size limits."""
    sections = await collect_gemini_stats(include_auxiliary=include_auxiliary)
    if not sections:
        return "No Gemini providers configured."

    blocks = [STATS_HEADER]
    for section in sections:
        body = "\n\n".join(
            "\n".join(model_lines) for model_lines in format_model_health(section.snapshot, detailed=detailed)
        )
        blocks.append(f"**{section.title}**\n{body}")
    return "\n\n".join(blocks)
