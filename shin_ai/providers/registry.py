"""Provider ordering built on the application's typed settings."""

from __future__ import annotations

import itertools
import threading
from collections.abc import Iterator

from shin_ai.providers.gemini_keys import get_api_keys
from shin_ai.settings import (
    AISettings,
    FirecrawlSettings,
    GeminiTranscriptionSettings,
    LocalTranscriptionSettings,
    PlatformSettings,
    PreflightSettings,
    ProviderSettings,
    ShinAISettings,
    TranscriptionSettings,
    get_settings,
    parse_settings,
    reload_settings,
)

# Compatibility aliases while callers move to the settings terminology.
ProviderConfig = ProviderSettings
AIConfig = AISettings
PlatformConfig = PlatformSettings
LocalTranscriptionConfig = LocalTranscriptionSettings
TranscriptionConfig = TranscriptionSettings
FirecrawlConfig = FirecrawlSettings
ShinAIConfig = ShinAISettings
_parse_config = parse_settings

_round_robin_counter = itertools.count()
_round_robin_lock = threading.Lock()


def get_config() -> ShinAISettings:
    return get_settings()


def reload_config() -> ShinAISettings:
    return reload_settings()


def get_primary() -> ProviderSettings:
    settings = get_settings()
    return settings.ai.providers[settings.ai.primary]


def get_provider_chain(
    platform: str | None = None, chat_id: int | str | None = None
) -> list[ProviderSettings]:
    settings = get_settings()
    ai = settings.ai
    assigned = [
        provider
        for provider in ai.providers.values()
        if provider.chats and provider.is_available_for(platform, chat_id)
    ]
    names = [name for name in dict.fromkeys([ai.primary, *ai.fallbacks]) if not ai.providers[name].chats]
    if ai.rotation == "round_robin" and names:
        with _round_robin_lock:
            index = next(_round_robin_counter) % len(names)
        names = names[index:] + names[:index]
    return [*assigned, *(ai.providers[name] for name in names)]


def get_first_gemini_provider(
    platform: str | None = None, chat_id: int | str | None = None
) -> ProviderSettings | None:
    return _first_gemini_provider(get_settings().ai, platform, chat_id)


def _first_gemini_provider(
    ai: AISettings, platform: str | None, chat_id: int | str | None
) -> ProviderSettings | None:
    eligible = [
        provider
        for provider in ai.providers.values()
        if provider.type == "gemini" and provider.is_available_for(platform, chat_id)
    ]
    return next(
        (provider for provider in eligible if provider.chats),
        eligible[0] if eligible else None,
    )


def resolve_gemini_pool(
    ai: AISettings,
    config: PreflightSettings | GeminiTranscriptionSettings,
    *,
    platform: str | None,
    chat_id: int | str | None,
    dedicated_name: str = "dedicated",
) -> tuple[str, dict[str, str]] | None:
    """Use dedicated keys, an explicit provider, or the chat's first eligible Gemini provider."""
    if config.api_keys:
        return dedicated_name, dict(config.api_keys)
    if config.provider is None:
        provider = _first_gemini_provider(ai, platform, chat_id)
    else:
        provider = ai.providers.get(config.provider)
        if provider is not None and not provider.is_available_for(platform, chat_id):
            return None
    if provider is None or provider.type != "gemini":
        return None
    loaded = get_api_keys()
    keys = {alias: loaded[alias] for alias in provider.api_keys if alias in loaded} or dict(provider.api_keys)
    return (provider.name, keys) if keys else None


def reachable_gemini_pools(
    ai: AISettings, config: PreflightSettings | GeminiTranscriptionSettings
) -> Iterator[tuple[str, dict[str, str]]]:
    """Resolve the default chat and each configured assignment using the runtime rules."""
    scopes: list[tuple[str | None, str | None]] = [(None, None)]
    if not config.api_keys:
        for provider in ai.providers.values():
            if provider.type == "gemini":
                for platform, ids in provider.chats.items():
                    scopes.extend((platform, chat_id) for chat_id in ids)

    seen: set[str] = set()
    for platform, chat_id in dict.fromkeys(scopes):
        pool = resolve_gemini_pool(ai, config, platform=platform, chat_id=chat_id)
        if pool and pool[0] not in seen:
            yield pool
            seen.add(pool[0])
