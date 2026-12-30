"""Typed, side-effect-free application settings.

The YAML parser lives outside the provider registry so application code and tests
can load configuration without importing provider rotation state or platform SDKs.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import yaml

from shin_ai.utils.chat_identity import normalize_chat_id

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


DEFAULT_QUOTA_RETRY_SECONDS = 12.0
ThinkingLevel = Literal["minimal", "low", "medium", "high"]
_VALID_THINKING_LEVELS = frozenset({"minimal", "low", "medium", "high"})


@dataclass(frozen=True, slots=True)
class ProviderSettings:
    name: str
    type: str
    base_url: str | None = None
    api_key: str | None = None
    model: str | None = None
    models: tuple[str, ...] = ()
    concurrency: int | None = None
    api_keys: dict[str, str] = field(default_factory=dict)
    chats: dict[str, tuple[str, ...]] = field(default_factory=dict)
    thinking_level: ThinkingLevel = "low"
    supports_vision: bool = False

    def is_available_for(self, platform: str | None, chat_id: int | str | None) -> bool:
        if not self.chats:
            return True
        if platform is None or chat_id is None:
            return False
        return normalize_chat_id(platform, chat_id) in self.chats.get(platform, ())


PreflightBackend = Literal["provider", "gemini_decision"]


@dataclass(frozen=True, slots=True)
class PreflightSettings:
    enabled: bool = True
    backend: PreflightBackend = "provider"
    model: str = "gemini-decision-2"
    threshold: float = 0.6
    timeout_seconds: float | None = None
    provider: str | None = None
    api_keys: dict[str, str] = field(default_factory=dict)
    fallback_to_provider: bool = False


@dataclass(frozen=True, slots=True)
class AISettings:
    timeout_seconds: float
    max_retries: int
    global_timeout_seconds: float
    preflight_timeout_seconds: float
    providers: dict[str, ProviderSettings]
    primary: str
    fallbacks: tuple[str, ...]
    rotation: str
    preflight: PreflightSettings = field(default_factory=PreflightSettings)
    quota_retry_seconds: float = DEFAULT_QUOTA_RETRY_SECONDS


@dataclass(frozen=True, slots=True)
class LocalTranscriptionSettings:
    model: str = "large-v3-turbo"
    language: str = "auto"
    cpu_threads: int = 2
    max_concurrent_transcriptions: int = 1
    process_isolation: bool = True
    idle_timeout_seconds: float = 600.0
    timeout_seconds: float = 180.0


TranscriptionProviderType = Literal["gemini", "groq", "local"]


@dataclass(frozen=True, slots=True)
class GeminiTranscriptionSettings:
    enabled: bool = True
    model: str = "gemini-transcribe-1"
    mode: Literal["verbatim", "smart"] = "verbatim"
    language_codes: tuple[str, ...] = ()
    custom_vocabulary: tuple[str, ...] = ()
    timeout_seconds: float = 45.0
    provider: str | None = None
    api_keys: dict[str, str] = field(default_factory=dict)
    inline_max_bytes: int = 12_000_000


@dataclass(frozen=True, slots=True)
class GroqTranscriptionSettings:
    enabled: bool = True
    model: str = "whisper-large-v3"
    base_url: str = "https://api.groq.com/openai/v1"
    api_key: str | None = None
    provider: str | None = None
    language: str = "auto"
    prompt: str | None = None
    timeout_seconds: float = 20.0
    cooldown_seconds: float = 300.0
    max_file_bytes: int = 25_000_000


@dataclass(frozen=True, slots=True)
class TranscriptionSettings:
    providers: tuple[TranscriptionProviderType, ...] = ("gemini", "groq", "local")
    cache_enabled: bool = True
    cache_max_entries: int = 256
    max_file_bytes: int = 25_000_000
    gemini: GeminiTranscriptionSettings = field(default_factory=GeminiTranscriptionSettings)
    groq: GroqTranscriptionSettings = field(default_factory=GroqTranscriptionSettings)
    local: LocalTranscriptionSettings = field(default_factory=LocalTranscriptionSettings)


DEFAULT_EMBEDDING_MODEL = "google/embeddinggemma-2"
DEFAULT_EMBEDDING_MAX_SEQ_LENGTH = 1024
LEGACY_CHROMA_EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
LEGACY_CHROMA_EMBEDDING_DIM = 1024
_NATIVE_DIMENSIONS = {
    "google/embeddinggemma-2": 768,
    "qwen/qwen3-embedding-0.6b": 1024,
    LEGACY_CHROMA_EMBEDDING_MODEL: LEGACY_CHROMA_EMBEDDING_DIM,
}


EmbeddingDtype = Literal["float32", "bfloat16", "auto"]


def embedding_dimension(model: str, truncate_dim: int | None) -> int | None:
    """Check known output sizes before importing vectors or clearing an archive."""
    native = _NATIVE_DIMENSIONS.get(model.lower())
    if native is not None and truncate_dim is not None and truncate_dim > native:
        raise ValueError(
            f"embedding.truncate_dim ({truncate_dim}) exceeds native dimension {native} for {model}"
        )
    return truncate_dim if truncate_dim is not None else native


def is_e5_embedding_model(model_name: str) -> bool:
    """Return True for E5 models that expect explicit 'query: ' / 'passage: ' prefixes."""
    name = model_name.strip().lower().rsplit("/", 1)[-1]
    return bool(re.search(r"(?:^|[-_])e5(?:$|[-_])", name)) and "instruct" not in name


def default_lookup_max_distance(model_name: str) -> float:
    """Pick a calibrated default cosine-distance gate for the active embedding model."""
    name = model_name.strip().lower()
    if is_e5_embedding_model(name):
        # E5 models cluster tightly in cosine space (~0.80+ even for unrelated pairs).
        return 0.16
    if "embeddinggemma" in name:
        # Calibrated on multilingual/Arabic recall: pos ~0.70-0.77, unrelated <=0.66.
        return 0.34
    return 0.55


@dataclass(frozen=True, slots=True)
class EmbeddingSpec:
    """Semantic identity of cached and indexed memory vectors."""

    model: str
    truncate_dim: int | None = None
    query_prefix: str | None = None
    document_prefix: str | None = None
    query_prompt_name: str | None = None
    document_prompt_name: str | None = None

    def to_dict(self) -> dict[str, str | int | None]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_dict(cls, data: Any) -> EmbeddingSpec:
        # Unlike config defaults, absent or unknown fields cannot establish vector provenance.
        if not isinstance(data, dict) or data.keys() != {f.name for f in fields(cls)}:
            raise ValueError("Incomplete or unknown fields in persisted embedding specification")
        model = data["model"]
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Invalid persisted embedding specification")
        dim = data["truncate_dim"]
        if dim is not None and (type(dim) is not int or dim <= 0):
            raise ValueError("Invalid persisted embedding specification")
        for kind in ("query", "document"):
            prefix = data[f"{kind}_prefix"]
            prompt = data[f"{kind}_prompt_name"]
            if prefix is not None and not isinstance(prefix, str):
                raise ValueError("Invalid persisted embedding specification")
            if prompt is not None and (
                prefix is not None or not isinstance(prompt, str) or not prompt.strip()
            ):
                raise ValueError("Invalid persisted embedding specification")
        return cls(**data)

    @classmethod
    def from_json(cls, raw: str) -> EmbeddingSpec:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as error:
            raise ValueError("Invalid persisted embedding specification") from error
        return cls.from_dict(data)


@dataclass(frozen=True, slots=True)
class EmbeddingSettings:
    model: str = DEFAULT_EMBEDDING_MODEL
    max_concurrency: int = 1
    batch_size: int = 16
    max_seq_length: int | None = DEFAULT_EMBEDDING_MAX_SEQ_LENGTH
    cpu_threads: int | None = None
    dtype: EmbeddingDtype = "float32"
    text_only: bool = True
    truncate_dim: int | None = None
    query_prefix: str | None = None
    document_prefix: str | None = None
    query_prompt_name: str | None = None
    document_prompt_name: str | None = None

    @property
    def spec(self) -> EmbeddingSpec:
        return EmbeddingSpec(
            model=self.model,
            truncate_dim=self.truncate_dim,
            query_prefix=self.query_prefix,
            document_prefix=self.document_prefix,
            query_prompt_name=self.query_prompt_name,
            document_prompt_name=self.document_prompt_name,
        )


@dataclass(frozen=True, slots=True)
class RetrievalSettings:
    """Maximum cosine distance for semantic lookups."""

    lookup_max_distance: float


@dataclass(frozen=True, slots=True)
class MemorySettings:
    database_path: Path
    qdrant_url: str
    collection: str
    timeout_seconds: float
    api_key: str | None = field(default=None, repr=False)


@dataclass(frozen=True, slots=True)
class PlatformSettings:
    telegram_enabled: bool
    telegram_api_id: str | None
    telegram_api_hash: str | None
    telegram_bot_token: str | None
    discord_enabled: bool
    discord_bot_token: str | None
    whatsapp_enabled: bool

    @property
    def telegram_configured(self) -> bool:
        return bool(self.telegram_api_id and self.telegram_api_hash and self.telegram_bot_token)

    @property
    def discord_configured(self) -> bool:
        return bool(self.discord_bot_token)


@dataclass(frozen=True, slots=True)
class RuntimeSettings:
    max_concurrent_interactions: int
    max_pending_interactions: int
    per_chat_queue_size: int
    interaction_ttl_seconds: float
    shutdown_grace_seconds: float
    typing_action_timeout_seconds: float
    context_max_chats: int
    context_messages_per_chat: int
    context_message_chars: int
    platform_message_cache_size: int
    media_max_items: int
    media_max_file_bytes: int
    media_max_total_bytes: int
    media_download_timeout_seconds: float
    context_database_path: Path | None = None
    context_retention_seconds: float = 604_800.0
    context_lookup_timeout_seconds: float = 5.0
    context_prompt_messages: int = 30
    context_prompt_max_chars: int = 24_000


@dataclass(frozen=True, slots=True)
class CoordinationSettings:
    backend: str
    namespace: str
    database_path: Path
    lease_seconds: float
    event_dedup_ttl_seconds: float
    reply_state_ttl_seconds: float
    cleanup_interval_seconds: float


@dataclass(frozen=True, slots=True)
class RequestTrackerSettings:
    database_path: Path | None
    max_records: int


@dataclass(frozen=True, slots=True)
class TokenUsageSettings:
    database_path: Path | None


@dataclass(frozen=True, slots=True)
class LoggingSettings:
    debug: bool
    file: Path | None
    max_bytes: int
    backup_count: int
    content_preview_chars: int
    file_format: Literal["text", "json"] = "text"


@dataclass(frozen=True, slots=True)
class FirecrawlSettings:
    api_key: str | None = None


@dataclass(frozen=True, slots=True)
class ShinAISettings:
    platform: PlatformSettings
    admin_user_id: int
    logging: LoggingSettings
    min_delay_seconds: float
    max_delay_seconds: float
    random_trigger_probability: float
    group_rate_limit_max_responses: int
    group_rate_limit_window_seconds: float
    web_search_timeout_seconds: float
    transcription: TranscriptionSettings
    embedding: EmbeddingSettings
    retrieval: RetrievalSettings
    memory: MemorySettings
    runtime: RuntimeSettings
    coordination: CoordinationSettings
    request_tracker: RequestTrackerSettings
    token_usage: TokenUsageSettings
    ai: AISettings
    firecrawl: FirecrawlSettings

    @property
    def debug(self) -> bool:
        return self.logging.debug

    @property
    def embedding_model(self) -> str:
        return self.embedding.model


_settings_cache: ShinAISettings | None = None
_settings_lock = threading.Lock()


def _positive_int(value: Any, *, name: str, default: int) -> int:
    parsed = int(default if value is None else value)
    if parsed <= 0:
        raise ValueError(f"{name} must be greater than zero.")
    return parsed


def _positive_float(value: Any, *, name: str, default: float) -> float:
    parsed = float(default if value is None else value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise ValueError(f"{name} must be a finite number greater than zero.")
    return parsed


def _cosine_distance(value: Any, *, name: str, default: float) -> float:
    parsed = float(default if value is None else value)
    if not 0.0 < parsed <= 2.0:
        raise ValueError(f"{name} must be a cosine distance in (0, 2].")
    return parsed


def _validate_qdrant_url(url: str) -> str:
    message = "memory.qdrant_url must be an HTTP(S) endpoint with a valid port and no credentials, query or fragment."
    url = url.strip()
    try:
        endpoint = urlsplit(url)
        port = endpoint.port
    except ValueError:
        raise ValueError(message) from None
    if (
        endpoint.scheme not in {"http", "https"}
        or not endpoint.hostname
        or endpoint.username is not None
        or port == 0
        or endpoint.netloc.endswith(":")
        or "?" in url
        or "#" in url
    ):
        raise ValueError(message)
    return url.rstrip("/")


def _optional_string(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _string_tuple(value: Any, *, name: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list of non-empty strings.")
    items: list[str] = []
    for entry in value:
        if not isinstance(entry, str) or not entry.strip():
            raise ValueError(f"{name} entries must be non-empty strings.")
        items.append(entry.strip())
    return tuple(dict.fromkeys(items))


def _parse_api_key_map(raw: Any, *, name: str) -> dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"{name} must be a mapping of aliases to API keys.")
    parsed: dict[str, str] = {}
    for alias, key in raw.items():
        if not isinstance(alias, str) or not alias.strip() or not isinstance(key, str) or not key.strip():
            raise ValueError(f"{name} aliases and values must be non-empty strings.")
        normalized_alias = alias.strip()
        if normalized_alias in parsed:
            raise ValueError(f"{name}: duplicate key alias '{normalized_alias}'.")
        parsed[normalized_alias] = key.strip()
    return parsed


def _parse_preflight(raw: Any, providers: dict[str, ProviderSettings]) -> PreflightSettings:
    if raw is None:
        return PreflightSettings()
    if not isinstance(raw, dict):
        raise ValueError("ai.preflight must be a mapping.")

    backend = str(raw.get("backend", "provider")).strip().lower()
    if backend not in {"provider", "gemini_decision"}:
        raise ValueError(f"ai.preflight.backend must be 'provider' or 'gemini_decision', got '{backend}'.")
    model = str(raw.get("model", "gemini-decision-2")).strip()
    if not model:
        raise ValueError("ai.preflight.model cannot be empty.")

    threshold = float(0.6 if raw.get("threshold") is None else raw["threshold"])
    if not math.isfinite(threshold) or not 0.0 < threshold <= 1.0:
        raise ValueError("ai.preflight.threshold must be a finite number in (0, 1].")

    timeout_raw = raw.get("timeout_seconds")
    timeout_seconds = (
        None
        if timeout_raw is None
        else _positive_float(timeout_raw, name="ai.preflight.timeout_seconds", default=6.0)
    )

    provider_name = _optional_string(raw.get("provider"))
    if provider_name is not None:
        target = providers.get(provider_name)
        if target is None or target.type != "gemini":
            raise ValueError(
                f"ai.preflight.provider '{provider_name}' must reference a type=gemini entry in ai.providers."
            )

    return PreflightSettings(
        enabled=bool(raw.get("enabled", True)),
        backend=backend,  # type: ignore[arg-type]
        model=model,
        threshold=threshold,
        timeout_seconds=timeout_seconds,
        provider=provider_name,
        api_keys=_parse_api_key_map(raw.get("api_keys"), name="ai.preflight.api_keys"),
        fallback_to_provider=bool(raw.get("fallback_to_provider", False)),
    )


def _parse_local_transcription(raw: Any) -> LocalTranscriptionSettings:
    if raw is None:
        return LocalTranscriptionSettings()
    if not isinstance(raw, dict):
        raise ValueError("transcription.local must be a mapping.")
    return LocalTranscriptionSettings(
        model=str(raw.get("model", "large-v3-turbo")),
        language=str(raw.get("language", "auto")),
        cpu_threads=_positive_int(
            raw.get("cpu_threads"),
            name="transcription.local.cpu_threads",
            default=2,
        ),
        max_concurrent_transcriptions=_positive_int(
            raw.get("max_concurrent_transcriptions"),
            name="transcription.local.max_concurrent_transcriptions",
            default=1,
        ),
        process_isolation=bool(raw.get("process_isolation", True)),
        idle_timeout_seconds=_positive_float(
            raw.get("idle_timeout_seconds"),
            name="transcription.local.idle_timeout_seconds",
            default=600.0,
        ),
        timeout_seconds=_positive_float(
            raw.get("timeout_seconds"),
            name="transcription.local.timeout_seconds",
            default=180.0,
        ),
    )


def _parse_transcription(
    raw: Any,
    providers: dict[str, ProviderSettings],
) -> TranscriptionSettings:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("transcription must be a mapping.")

    providers_raw = raw.get("providers")
    if providers_raw is None:
        ordered_providers: tuple[TranscriptionProviderType, ...] = ("gemini", "groq", "local")
    else:
        if not isinstance(providers_raw, list) or not providers_raw:
            raise ValueError("transcription.providers must be a non-empty list.")
        allowed = {"gemini", "groq", "local"}
        normalized: list[TranscriptionProviderType] = []
        for entry in providers_raw:
            provider_type = str(entry or "").strip().lower()
            if provider_type not in allowed:
                raise ValueError(
                    f"transcription.providers entries must be 'gemini', 'groq', or 'local', got '{entry}'."
                )
            if provider_type not in normalized:
                normalized.append(provider_type)  # type: ignore[arg-type]
        ordered_providers = tuple(normalized)

    max_file_bytes = _positive_int(
        raw.get("max_file_bytes"),
        name="transcription.max_file_bytes",
        default=25_000_000,
    )

    gemini_raw = raw.get("gemini") or {}
    if not isinstance(gemini_raw, dict):
        raise ValueError("transcription.gemini must be a mapping.")
    gemini_mode = str(gemini_raw.get("mode", "verbatim")).strip().lower()
    if gemini_mode not in {"verbatim", "smart"}:
        raise ValueError(f"transcription.gemini.mode must be 'verbatim' or 'smart', got '{gemini_mode}'.")
    gemini_model = str(gemini_raw.get("model", "gemini-transcribe-1")).strip()
    if not gemini_model:
        raise ValueError("transcription.gemini.model cannot be empty.")
    gemini_provider = _optional_string(gemini_raw.get("provider"))
    if gemini_provider is not None:
        target = providers.get(gemini_provider)
        if target is None or target.type != "gemini":
            raise ValueError(
                f"transcription.gemini.provider '{gemini_provider}' must reference a type=gemini entry in ai.providers."
            )
    gemini_vocab = _string_tuple(
        gemini_raw.get("custom_vocabulary"), name="transcription.gemini.custom_vocabulary"
    )
    if len(gemini_vocab) > 1_000:
        raise ValueError("transcription.gemini.custom_vocabulary supports at most 1000 phrases.")
    gemini_settings = GeminiTranscriptionSettings(
        enabled=bool(gemini_raw.get("enabled", True)),
        model=gemini_model,
        mode=gemini_mode,  # type: ignore[arg-type]
        language_codes=_string_tuple(
            gemini_raw.get("language_codes"), name="transcription.gemini.language_codes"
        ),
        custom_vocabulary=gemini_vocab,
        timeout_seconds=_positive_float(
            gemini_raw.get("timeout_seconds"),
            name="transcription.gemini.timeout_seconds",
            default=45.0,
        ),
        provider=gemini_provider,
        api_keys=_parse_api_key_map(gemini_raw.get("api_keys"), name="transcription.gemini.api_keys"),
        inline_max_bytes=_positive_int(
            gemini_raw.get("inline_max_bytes"),
            name="transcription.gemini.inline_max_bytes",
            default=12_000_000,
        ),
    )

    groq_raw = raw.get("groq") or {}
    if not isinstance(groq_raw, dict):
        raise ValueError("transcription.groq must be a mapping.")
    groq_model = str(groq_raw.get("model", "whisper-large-v3")).strip()
    if not groq_model:
        raise ValueError("transcription.groq.model cannot be empty.")
    groq_base_url = str(groq_raw.get("base_url", "https://api.groq.com/openai/v1")).strip()
    if not groq_base_url:
        raise ValueError("transcription.groq.base_url cannot be empty.")
    groq_provider = _optional_string(groq_raw.get("provider"))
    if groq_provider is not None:
        target = providers.get(groq_provider)
        if target is None or target.type != "openai":
            raise ValueError(
                f"transcription.groq.provider '{groq_provider}' must reference a type=openai entry in ai.providers."
            )
    groq_settings = GroqTranscriptionSettings(
        enabled=bool(groq_raw.get("enabled", True)),
        model=groq_model,
        base_url=groq_base_url,
        api_key=_optional_string(groq_raw.get("api_key")),
        provider=groq_provider,
        language=str(groq_raw.get("language", "auto")).strip() or "auto",
        prompt=_optional_string(groq_raw.get("prompt")),
        timeout_seconds=_positive_float(
            groq_raw.get("timeout_seconds"),
            name="transcription.groq.timeout_seconds",
            default=20.0,
        ),
        cooldown_seconds=_positive_float(
            groq_raw.get("cooldown_seconds"),
            name="transcription.groq.cooldown_seconds",
            default=300.0,
        ),
        max_file_bytes=_positive_int(
            groq_raw.get("max_file_bytes"),
            name="transcription.groq.max_file_bytes",
            default=25_000_000,
        ),
    )

    local_settings = _parse_local_transcription(raw.get("local"))

    return TranscriptionSettings(
        providers=ordered_providers,
        cache_enabled=bool(raw.get("cache_enabled", True)),
        cache_max_entries=_positive_int(
            raw.get("cache_max_entries"),
            name="transcription.cache_max_entries",
            default=256,
        ),
        max_file_bytes=max_file_bytes,
        gemini=gemini_settings,
        groq=groq_settings,
        local=local_settings,
    )


def _parse_provider(raw: dict[str, Any]) -> ProviderSettings:
    name = str(raw.get("name") or "").strip()
    provider_type = str(raw.get("type") or "").strip().lower()
    if not name:
        raise ValueError("Each provider entry must have a 'name' field.")
    if provider_type not in {"gemini", "openai"}:
        raise ValueError(f"Provider '{name}': type must be 'gemini' or 'openai', got '{provider_type}'.")
    if provider_type == "openai":
        missing = [key for key in ("base_url", "api_key", "model") if not raw.get(key)]
        if missing:
            raise ValueError(f"Provider '{name}' (type=openai) is missing required fields: {missing}")

    models = tuple(str(model).strip() for model in raw.get("models", ()) if str(model).strip())
    if provider_type == "gemini" and not models:
        raise ValueError(f"Provider '{name}' (type=gemini) must define at least one model.")

    api_keys: dict[str, str] = {}
    if provider_type == "gemini":
        keys_raw = raw.get("api_keys")
        if not isinstance(keys_raw, dict) or not keys_raw:
            raise ValueError(
                f"Provider '{name}' (type=gemini) must define api_keys "
                "as a non-empty mapping of aliases to API keys."
            )
        for alias, key in keys_raw.items():
            if not isinstance(alias, str) or not alias.strip() or not isinstance(key, str) or not key.strip():
                raise ValueError(f"Provider '{name}': api_keys aliases and values must be non-empty strings.")
            if alias.strip() in api_keys:
                raise ValueError(f"Provider '{name}': duplicate Gemini key alias '{alias.strip()}'.")
            api_keys[alias.strip()] = key.strip()

    supports_vision = raw.get("supports_vision", False)
    if not isinstance(supports_vision, bool):
        raise ValueError(f"Provider '{name}': supports_vision must be a boolean.")

    concurrency = raw.get("concurrency")
    if concurrency is not None:
        concurrency = _positive_int(
            concurrency,
            name=f"ai.providers[{name}].concurrency",
            default=1,
        )

    chats_raw = raw.get("chats", {})
    if not isinstance(chats_raw, dict):
        raise ValueError(f"Provider '{name}': chats must be a mapping of platforms to chat ID lists.")
    chats: dict[str, tuple[str, ...]] = {}
    for platform, chat_ids in chats_raw.items():
        if platform not in {"telegram", "discord", "whatsapp"}:
            raise ValueError(f"Provider '{name}': chats platform must be telegram, discord, or whatsapp.")
        if not isinstance(chat_ids, list) or not chat_ids:
            raise ValueError(f"Provider '{name}': chats.{platform} must be a non-empty list of chat IDs.")
        if any(
            isinstance(chat_id, bool) or not isinstance(chat_id, (int, str)) or not str(chat_id).strip()
            for chat_id in chat_ids
        ):
            raise ValueError(
                f"Provider '{name}': chats.{platform} chat IDs must be integers or non-empty strings."
            )
        chats[platform] = tuple(dict.fromkeys(normalize_chat_id(platform, chat_id) for chat_id in chat_ids))
    thinking_raw = raw.get("thinking_level", "low")
    thinking_level = str(thinking_raw or "low").strip().lower()
    if thinking_level not in _VALID_THINKING_LEVELS:
        raise ValueError(
            f"Provider '{name}': thinking_level must be one of "
            f"{sorted(_VALID_THINKING_LEVELS)}, got '{thinking_level}'."
        )

    return ProviderSettings(
        name=name,
        type=provider_type,
        base_url=_optional_string(raw.get("base_url")),
        api_key=_optional_string(raw.get("api_key")),
        model=_optional_string(raw.get("model")),
        models=models,
        concurrency=concurrency,
        supports_vision=supports_vision,
        api_keys=api_keys,
        chats=chats,
        thinking_level=thinking_level,  # type: ignore[arg-type]
    )


def parse_settings(raw: dict[str, Any], *, project_root: Path = PROJECT_ROOT) -> ShinAISettings:
    """Validate a decoded YAML mapping and return immutable settings."""
    platform_raw = raw.get("platform") or {}
    telegram = platform_raw.get("telegram") or {}
    discord = platform_raw.get("discord") or {}
    whatsapp = platform_raw.get("whatsapp") or {}
    platform = PlatformSettings(
        telegram_enabled=bool(telegram.get("enabled", True)),
        telegram_api_id=_optional_string(telegram.get("api_id")),
        telegram_api_hash=_optional_string(telegram.get("api_hash")),
        telegram_bot_token=_optional_string(telegram.get("bot_token")),
        discord_enabled=bool(discord.get("enabled", False)),
        discord_bot_token=_optional_string(discord.get("bot_token")),
        whatsapp_enabled=bool(whatsapp.get("enabled", False)),
    )

    response = raw.get("response") or {}
    min_delay = float(response.get("min_delay_seconds", 0.0))
    max_delay = float(response.get("max_delay_seconds", 0.0))
    if min_delay < 0 or max_delay < min_delay:
        raise ValueError("response delays must satisfy 0 <= min_delay_seconds <= max_delay_seconds.")
    probability = float(response.get("random_trigger_probability", 0.05))
    if not 0.0 <= probability <= 1.0:
        raise ValueError("response.random_trigger_probability must be between 0 and 1.")

    logging_raw = raw.get("logging") or {}
    log_file_value = logging_raw.get("file", "shinai_bot.log")
    log_file = None if log_file_value in (None, "", False) else Path(str(log_file_value))
    if log_file is not None and not log_file.is_absolute():
        log_file = project_root / log_file
    file_format = logging_raw.get("file_format", "text")
    if file_format not in ("text", "json"):
        raise ValueError("logging.file_format must be text or json.")
    logging_settings = LoggingSettings(
        debug=bool(logging_raw.get("debug", raw.get("debug", False))),
        file=log_file,
        max_bytes=_positive_int(logging_raw.get("max_bytes"), name="logging.max_bytes", default=25_000_000),
        backup_count=_positive_int(logging_raw.get("backup_count"), name="logging.backup_count", default=5),
        content_preview_chars=max(0, int(logging_raw.get("content_preview_chars", 120))),
        file_format=file_format,
    )

    tracker_raw = raw.get("request_tracker") or {}
    tracker_database = _optional_string(tracker_raw.get("database_path", "data/requests.sqlite3"))
    request_tracker = RequestTrackerSettings(
        database_path=project_root / tracker_database if tracker_database is not None else None,
        max_records=_positive_int(
            tracker_raw.get("max_records"), name="request_tracker.max_records", default=10_000
        ),
    )

    token_usage_raw = raw.get("token_usage") or {}
    token_usage_database = _optional_string(token_usage_raw.get("database_path", "data/token_usage.sqlite3"))
    token_usage = TokenUsageSettings(
        database_path=(
            (
                Path(token_usage_database)
                if Path(token_usage_database).is_absolute()
                else project_root / token_usage_database
            )
            if token_usage_database is not None
            else None
        ),
    )

    runtime_raw = raw.get("runtime") or {}
    context_raw = runtime_raw.get("context") or {}
    context_db_raw = context_raw.get("database_path", "data/chat_context.sqlite3")
    if context_db_raw in (None, "", False):
        context_database_path: Path | None = None
    else:
        context_db_str = _optional_string(context_db_raw)
        if context_db_str is None:
            context_database_path = None
        else:
            candidate = Path(context_db_str)
            context_database_path = candidate if candidate.is_absolute() else project_root / candidate
    runtime = RuntimeSettings(
        max_concurrent_interactions=_positive_int(
            runtime_raw.get("max_concurrent_interactions"),
            name="runtime.max_concurrent_interactions",
            default=24,
        ),
        max_pending_interactions=_positive_int(
            runtime_raw.get("max_pending_interactions"),
            name="runtime.max_pending_interactions",
            default=256,
        ),
        per_chat_queue_size=_positive_int(
            runtime_raw.get("per_chat_queue_size"),
            name="runtime.per_chat_queue_size",
            default=20,
        ),
        interaction_ttl_seconds=_positive_float(
            runtime_raw.get("interaction_ttl_seconds"),
            name="runtime.interaction_ttl_seconds",
            default=300.0,
        ),
        shutdown_grace_seconds=_positive_float(
            runtime_raw.get("shutdown_grace_seconds"),
            name="runtime.shutdown_grace_seconds",
            default=30.0,
        ),
        typing_action_timeout_seconds=_positive_float(
            runtime_raw.get("typing_action_timeout_seconds"),
            name="runtime.typing_action_timeout_seconds",
            default=2.0,
        ),
        context_max_chats=_positive_int(
            context_raw.get("max_chats"), name="runtime.context.max_chats", default=2_000
        ),
        context_messages_per_chat=_positive_int(
            context_raw.get("messages_per_chat"),
            name="runtime.context.messages_per_chat",
            default=100,
        ),
        context_prompt_messages=_positive_int(
            context_raw.get("prompt_messages"),
            name="runtime.context.prompt_messages",
            default=30,
        ),
        context_message_chars=_positive_int(
            context_raw.get("message_chars"),
            name="runtime.context.message_chars",
            default=4_096,
        ),
        context_prompt_max_chars=_positive_int(
            context_raw.get("prompt_max_chars"),
            name="runtime.context.prompt_max_chars",
            default=24_000,
        ),
        context_database_path=context_database_path,
        context_retention_seconds=_positive_float(
            context_raw.get("retention_seconds"),
            name="runtime.context.retention_seconds",
            default=604_800.0,
        ),
        context_lookup_timeout_seconds=_positive_float(
            runtime_raw.get("context_lookup_timeout_seconds"),
            name="runtime.context_lookup_timeout_seconds",
            default=5.0,
        ),
        platform_message_cache_size=_positive_int(
            runtime_raw.get("platform_message_cache_size"),
            name="runtime.platform_message_cache_size",
            default=500,
        ),
        media_max_items=_positive_int(
            runtime_raw.get("media_max_items"),
            name="runtime.media_max_items",
            default=5,
        ),
        media_max_file_bytes=_positive_int(
            runtime_raw.get("media_max_file_bytes"),
            name="runtime.media_max_file_bytes",
            default=10_000_000,
        ),
        media_max_total_bytes=_positive_int(
            runtime_raw.get("media_max_total_bytes"),
            name="runtime.media_max_total_bytes",
            default=20_000_000,
        ),
        media_download_timeout_seconds=_positive_float(
            runtime_raw.get("media_download_timeout_seconds"),
            name="runtime.media_download_timeout_seconds",
            default=15.0,
        ),
    )
    if runtime.media_max_total_bytes < runtime.media_max_file_bytes:
        raise ValueError(
            "runtime.media_max_total_bytes must be greater than or equal to runtime.media_max_file_bytes."
        )

    coordination_raw = raw.get("coordination") or {}
    coordination_backend = str(coordination_raw.get("backend", "sqlite")).strip().lower()
    if coordination_backend not in {"sqlite", "memory"}:
        raise ValueError("coordination.backend must be 'sqlite' or 'memory'.")
    namespace = str(coordination_raw.get("namespace", "shinai")).strip()
    if not namespace:
        raise ValueError("coordination.namespace cannot be empty.")
    database_path = Path(str(coordination_raw.get("database_path", "data/coordination.sqlite3")))
    if not database_path.is_absolute():
        database_path = project_root / database_path
    coordination = CoordinationSettings(
        backend=coordination_backend,
        namespace=namespace,
        database_path=database_path,
        lease_seconds=_positive_float(
            coordination_raw.get("lease_seconds"),
            name="coordination.lease_seconds",
            default=240.0,
        ),
        event_dedup_ttl_seconds=_positive_float(
            coordination_raw.get("event_dedup_ttl_seconds"),
            name="coordination.event_dedup_ttl_seconds",
            default=86_400.0,
        ),
        reply_state_ttl_seconds=_positive_float(
            coordination_raw.get("reply_state_ttl_seconds"),
            name="coordination.reply_state_ttl_seconds",
            default=86_400.0,
        ),
        cleanup_interval_seconds=_positive_float(
            coordination_raw.get("cleanup_interval_seconds"),
            name="coordination.cleanup_interval_seconds",
            default=300.0,
        ),
    )

    embedding_raw = raw.get("embedding")
    if embedding_raw is None:
        embedding_raw = {}
    if not isinstance(embedding_raw, dict):
        raise ValueError("embedding must be a mapping.")

    def _strict_positive_int(value: Any, *, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer.")
        return value

    cpu_threads_raw = embedding_raw.get("cpu_threads", 2)
    embedding_cpu_threads: int | None = (
        None
        if cpu_threads_raw is None
        else _strict_positive_int(cpu_threads_raw, name="embedding.cpu_threads")
    )
    truncate_dim_raw = embedding_raw.get("truncate_dim")
    embedding_truncate_dim: int | None = (
        None
        if truncate_dim_raw is None
        else _strict_positive_int(truncate_dim_raw, name="embedding.truncate_dim")
    )
    max_concurrency_raw = embedding_raw.get("max_concurrency", 1)
    embedding_max_concurrency = (
        1
        if max_concurrency_raw is None
        else _strict_positive_int(max_concurrency_raw, name="embedding.max_concurrency")
    )
    batch_size_raw = embedding_raw.get("batch_size", 16)
    embedding_batch_size = (
        16 if batch_size_raw is None else _strict_positive_int(batch_size_raw, name="embedding.batch_size")
    )
    max_seq_length_raw = embedding_raw.get("max_seq_length", DEFAULT_EMBEDDING_MAX_SEQ_LENGTH)
    embedding_max_seq_length: int | None = (
        None
        if max_seq_length_raw is None
        else _strict_positive_int(max_seq_length_raw, name="embedding.max_seq_length")
    )

    dtype_raw = embedding_raw.get("dtype", "float32")
    if not isinstance(dtype_raw, str):
        raise ValueError("embedding.dtype must be one of: float32, bfloat16, auto.")
    dtype_normalized = dtype_raw.strip().lower()
    if dtype_normalized not in ("float32", "bfloat16", "auto"):
        raise ValueError("embedding.dtype must be one of: float32, bfloat16, auto.")
    embedding_dtype: EmbeddingDtype = dtype_normalized  # type: ignore[assignment]

    text_only_raw = embedding_raw.get("text_only", True)
    if not isinstance(text_only_raw, bool):
        raise ValueError("embedding.text_only must be a boolean.")

    def _optional_prefix(value: Any, name: str) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError(f"{name} must be a string or null.")
        return value

    def _optional_prompt_name(value: Any, name: str) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string or null.")
        return value.strip()

    query_prefix = _optional_prefix(embedding_raw.get("query_prefix"), "embedding.query_prefix")
    document_prefix = _optional_prefix(embedding_raw.get("document_prefix"), "embedding.document_prefix")
    query_prompt_name = _optional_prompt_name(
        embedding_raw.get("query_prompt_name"), "embedding.query_prompt_name"
    )
    document_prompt_name = _optional_prompt_name(
        embedding_raw.get("document_prompt_name"), "embedding.document_prompt_name"
    )
    if query_prefix is not None and query_prompt_name is not None:
        raise ValueError("Set only one of embedding.query_prefix or embedding.query_prompt_name.")
    if document_prefix is not None and document_prompt_name is not None:
        raise ValueError("Set only one of embedding.document_prefix or embedding.document_prompt_name.")

    if "model" in embedding_raw:
        model_raw = embedding_raw["model"]
    elif "embedding_model" in raw:
        model_raw = raw["embedding_model"]
    else:
        model_raw = DEFAULT_EMBEDDING_MODEL
    if not isinstance(model_raw, str) or not model_raw.strip():
        raise ValueError("embedding.model must be a non-empty string.")
    embedding_model_name = model_raw.strip()
    embedding_dimension(embedding_model_name, embedding_truncate_dim)

    embedding = EmbeddingSettings(
        model=embedding_model_name,
        max_concurrency=embedding_max_concurrency,
        batch_size=embedding_batch_size,
        max_seq_length=embedding_max_seq_length,
        cpu_threads=embedding_cpu_threads,
        dtype=embedding_dtype,
        text_only=text_only_raw,
        truncate_dim=embedding_truncate_dim,
        query_prefix=query_prefix,
        document_prefix=document_prefix,
        query_prompt_name=query_prompt_name,
        document_prompt_name=document_prompt_name,
    )

    retrieval_raw = raw.get("retrieval") or {}
    retrieval = RetrievalSettings(
        lookup_max_distance=_cosine_distance(
            retrieval_raw.get("lookup_max_distance"),
            name="retrieval.lookup_max_distance",
            default=default_lookup_max_distance(embedding.model),
        ),
    )

    memory_raw = raw.get("memory") or {}
    database = _optional_string(memory_raw.get("database_path", "data/memories.sqlite3"))
    if not database or database == ":memory:":
        raise ValueError("memory.database_path must be a persistent SQLite file.")
    url = _validate_qdrant_url(
        os.environ.get("SHINAI_QDRANT_URL") or str(memory_raw.get("qdrant_url", "http://127.0.0.1:6333"))
    )
    collection = str(memory_raw.get("collection", "chat_memories"))
    if not re.fullmatch(r"[A-Za-z0-9_-]+", collection):
        raise ValueError("Invalid memory.collection name.")
    memory = MemorySettings(
        database_path=project_root / database,
        qdrant_url=url,
        collection=collection,
        api_key=_optional_string(memory_raw.get("api_key")),
        timeout_seconds=_positive_float(
            memory_raw.get("timeout_seconds"), name="memory.timeout_seconds", default=5
        ),
    )

    ai_raw = raw.get("ai") or {}
    providers_raw = ai_raw.get("providers") or []
    if not providers_raw:
        raise ValueError("config.yaml must define at least one provider under ai.providers.")
    providers: dict[str, ProviderSettings] = {}
    gemini_keys: dict[str, str] = {}
    for entry in providers_raw:
        provider = _parse_provider(entry)
        if provider.name in providers:
            raise ValueError(f"Duplicate provider name: '{provider.name}'")
        providers[provider.name] = provider
        for alias, key in provider.api_keys.items():
            if alias in gemini_keys and gemini_keys[alias] != key:
                raise ValueError(
                    f"Conflicting Gemini key alias '{alias}' across providers; use unique aliases."
                )
            gemini_keys[alias] = key

    primary = str(ai_raw.get("primary") or "").strip()
    if not primary:
        raise ValueError("config.yaml must specify ai.primary.")
    if primary not in providers:
        raise ValueError(
            f"ai.primary '{primary}' is not defined in ai.providers. Available: {list(providers)}"
        )
    fallbacks: list[str] = []
    for fallback_value in ai_raw.get("fallbacks") or []:
        fallback = str(fallback_value)
        if fallback not in providers:
            raise ValueError(
                f"Fallback provider '{fallback}' is not defined in ai.providers. Available: {list(providers)}"
            )
        if fallback != primary and fallback not in fallbacks:
            fallbacks.append(fallback)
    rotation = str(ai_raw.get("rotation", "failover")).lower()
    if rotation not in {"failover", "round_robin"}:
        raise ValueError(f"ai.rotation must be 'failover' or 'round_robin', got '{rotation}'.")
    preflight = _parse_preflight(ai_raw.get("preflight"), providers)
    quota_raw = ai_raw.get("quota_retry_seconds")
    if isinstance(quota_raw, bool):
        raise ValueError("ai.quota_retry_seconds must be a finite non-negative number.")
    quota_retry_seconds = DEFAULT_QUOTA_RETRY_SECONDS if quota_raw is None else float(quota_raw)
    if not math.isfinite(quota_retry_seconds) or quota_retry_seconds < 0:
        raise ValueError("ai.quota_retry_seconds must be a finite non-negative number.")
    ai = AISettings(
        quota_retry_seconds=quota_retry_seconds,
        timeout_seconds=_positive_float(
            ai_raw.get("timeout_seconds"), name="ai.timeout_seconds", default=12.0
        ),
        max_retries=_positive_int(ai_raw.get("max_retries"), name="ai.max_retries", default=3),
        global_timeout_seconds=_positive_float(
            ai_raw.get("global_timeout_seconds"),
            name="ai.global_timeout_seconds",
            default=45.0,
        ),
        preflight_timeout_seconds=_positive_float(
            ai_raw.get("preflight_timeout_seconds"),
            name="ai.preflight_timeout_seconds",
            default=6.0,
        ),
        providers=providers,
        primary=primary,
        fallbacks=tuple(fallbacks),
        rotation=rotation,
        preflight=preflight,
    )

    transcription = _parse_transcription(raw.get("transcription"), providers)

    web_search_raw = raw.get("web_search") or {}
    firecrawl_raw = raw.get("firecrawl") or {}
    return ShinAISettings(
        platform=platform,
        admin_user_id=int(raw.get("admin_user_id", 0)),
        logging=logging_settings,
        min_delay_seconds=min_delay,
        max_delay_seconds=max_delay,
        random_trigger_probability=probability,
        group_rate_limit_max_responses=_positive_int(
            response.get("group_max_responses"),
            name="response.group_max_responses",
            default=3,
        ),
        group_rate_limit_window_seconds=_positive_float(
            response.get("group_rate_limit_window_seconds"),
            name="response.group_rate_limit_window_seconds",
            default=10.0,
        ),
        web_search_timeout_seconds=_positive_float(
            web_search_raw.get("timeout_seconds"),
            name="web_search.timeout_seconds",
            default=30.0,
        ),
        transcription=transcription,
        embedding=embedding,
        retrieval=retrieval,
        memory=memory,
        runtime=runtime,
        coordination=coordination,
        request_tracker=request_tracker,
        token_usage=token_usage,
        ai=ai,
        firecrawl=FirecrawlSettings(api_key=_optional_string(firecrawl_raw.get("api_key"))),
    )


def load_settings(path: Path | None = None) -> ShinAISettings:
    path = path or DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"config.yaml not found at {path}. Copy config.yaml.example to config.yaml and edit it."
        )
    with path.open("r", encoding="utf-8") as config_file:
        decoded = yaml.safe_load(config_file) or {}
    if not isinstance(decoded, dict):
        raise ValueError("config.yaml must contain a YAML mapping at its top level.")
    return parse_settings(decoded, project_root=path.resolve().parent)


def get_settings() -> ShinAISettings:
    global _settings_cache
    if _settings_cache is None:
        with _settings_lock:
            if _settings_cache is None:
                _settings_cache = load_settings()
    return _settings_cache


def reload_settings() -> ShinAISettings:
    global _settings_cache
    with _settings_lock:
        _settings_cache = load_settings()
    return _settings_cache
