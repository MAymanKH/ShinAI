import traceback

import pytest

from shin_ai import settings


def test_suite_always_uses_the_example_configuration() -> None:
    expected_path = settings.PROJECT_ROOT / "config.yaml.example"

    assert settings.DEFAULT_CONFIG_PATH == expected_path
    parsed = settings.load_settings(expected_path)
    assert parsed.coordination.backend == "sqlite"
    assert parsed.coordination.reply_state_ttl_seconds == 86_400
    assert parsed.runtime.typing_action_timeout_seconds == 2
    assert parsed.runtime.context_lookup_timeout_seconds == 5.0
    assert parsed.runtime.context_messages_per_chat == 100
    assert parsed.runtime.context_prompt_messages == 30
    assert parsed.runtime.context_message_chars == 4_096
    assert parsed.runtime.context_prompt_max_chars == 24_000
    assert parsed.runtime.context_database_path == settings.PROJECT_ROOT / "data/chat_context.sqlite3"
    assert parsed.runtime.context_retention_seconds == 604_800.0
    assert parsed.embedding.cpu_threads == 2
    assert parsed.runtime.media_max_items == 5
    assert parsed.runtime.media_max_total_bytes == 20_000_000
    assert parsed.memory.database_path == settings.PROJECT_ROOT / "data/memories.sqlite3"
    assert parsed.memory.collection == "chat_memories"
    assert parsed.token_usage.database_path == settings.PROJECT_ROOT / "data/token_usage.sqlite3"
    assert parsed.ai.primary in parsed.ai.providers
    assert parsed.transcription.providers == ("gemini", "groq", "local")
    assert parsed.transcription.gemini.model == "gemini-transcribe-1"
    assert parsed.transcription.gemini.mode == "verbatim"
    assert parsed.transcription.groq.model == "whisper-large-v3"
    assert parsed.transcription.groq.language == "auto"
    assert parsed.transcription.max_file_bytes == 25_000_000
    assert parsed.transcription.local.model == "large-v3-turbo"
    assert parsed.transcription.local.idle_timeout_seconds == 600.0


def _minimal_raw_config(**extra) -> dict:
    return {
        "ai": {
            "primary": "gem",
            "providers": [
                {
                    "name": "gem",
                    "type": "gemini",
                    "models": ["gemini-3.5-flash"],
                    "api_keys": {"k1": "secret"},
                },
                {
                    "name": "groq_chat",
                    "type": "openai",
                    "base_url": "https://api.groq.com/openai/v1",
                    "api_key": "gsk_test",
                    "model": "llama-3.3-70b-versatile",
                },
            ],
        },
        **extra,
    }


def test_transcription_settings_defaults_and_custom_values() -> None:
    default_parsed = settings.parse_settings(_minimal_raw_config())
    assert default_parsed.transcription.providers == ("gemini", "groq", "local")
    assert default_parsed.transcription.cache_enabled is True
    assert default_parsed.transcription.max_file_bytes == 25_000_000
    assert default_parsed.transcription.local.model == "large-v3-turbo"
    assert default_parsed.transcription.local.language == "auto"

    custom_parsed = settings.parse_settings(
        _minimal_raw_config(
            transcription={
                "providers": ["groq", "gemini", "groq", "local"],
                "cache_enabled": False,
                "cache_max_entries": 64,
                "max_file_bytes": 10_000_000,
                "gemini": {
                    "model": "gemini-transcribe-1",
                    "mode": "smart",
                    "language_codes": ["ar-EG", "en-US"],
                    "custom_vocabulary": ["ShinAI", "backend", "ShinAI"],
                    "provider": "gem",
                },
                "groq": {
                    "model": "whisper-large-v3-turbo",
                    "provider": "groq_chat",
                    "language": "ar",
                    "prompt": "Egyptian Arabic and English tech terms",
                },
                "local": {
                    "model": "small",
                    "language": "en",
                    "cpu_threads": 4,
                    "idle_timeout_seconds": 120,
                    "timeout_seconds": 90,
                },
            }
        )
    )
    tr = custom_parsed.transcription
    assert tr.providers == ("groq", "gemini", "local")
    assert tr.cache_enabled is False
    assert tr.cache_max_entries == 64
    assert tr.max_file_bytes == 10_000_000
    assert tr.gemini.mode == "smart"
    assert tr.gemini.language_codes == ("ar-EG", "en-US")
    assert tr.gemini.custom_vocabulary == ("ShinAI", "backend")
    assert tr.gemini.provider == "gem"
    assert tr.groq.model == "whisper-large-v3-turbo"
    assert tr.groq.provider == "groq_chat"
    assert tr.groq.language == "ar"
    assert tr.groq.prompt == "Egyptian Arabic and English tech terms"
    assert tr.local.model == "small"
    assert tr.local.language == "en"
    assert tr.local.cpu_threads == 4
    assert tr.local.idle_timeout_seconds == 120.0
    assert tr.local.timeout_seconds == 90.0


@pytest.mark.parametrize(
    ("transcription_cfg", "match"),
    [
        ({"providers": []}, "non-empty list"),
        ({"providers": ["invalid"]}, "gemini"),
        ({"gemini": {"mode": "creative"}}, "verbatim"),
        ({"gemini": {"provider": "groq_chat"}}, "type=gemini"),
        ({"gemini": {"custom_vocabulary": [f"term-{i}" for i in range(1001)]}}, "1000"),
        ({"groq": {"provider": "gem"}}, "type=openai"),
        ({"local": "small"}, "transcription.local"),
    ],
)
def test_transcription_settings_rejects_invalid_values(transcription_cfg: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        settings.parse_settings(_minimal_raw_config(transcription=transcription_cfg))


def test_preflight_settings_defaults_and_custom_values() -> None:
    default_parsed = settings.parse_settings(_minimal_raw_config())
    assert default_parsed.ai.preflight.enabled is True
    assert default_parsed.ai.preflight.backend == "provider"
    assert default_parsed.ai.preflight.model == "gemini-decision-2"
    assert default_parsed.ai.preflight.threshold == 0.6
    assert default_parsed.ai.preflight.timeout_seconds is None
    assert default_parsed.ai.preflight.fallback_to_provider is False

    raw = _minimal_raw_config()
    raw["ai"]["preflight"] = {
        "enabled": False,
        "backend": "gemini_decision",
        "model": "gemini-decision-2",
        "threshold": 0.75,
        "timeout_seconds": 8.0,
        "provider": "gem",
        "fallback_to_provider": True,
    }
    custom = settings.parse_settings(raw).ai.preflight
    assert custom.enabled is False
    assert custom.backend == "gemini_decision"
    assert custom.model == "gemini-decision-2"
    assert custom.threshold == 0.75
    assert custom.timeout_seconds == 8.0
    assert custom.provider == "gem"
    assert custom.fallback_to_provider is True


@pytest.mark.parametrize(
    ("preflight_cfg", "match"),
    [
        ({"backend": "unknown"}, "gemini_decision"),
        ({"model": "  "}, "cannot be empty"),
        ({"threshold": 0.0}, "threshold"),
        ({"threshold": 1.5}, "threshold"),
        ({"provider": "groq_chat"}, "type=gemini"),
    ],
)
def test_preflight_settings_rejects_invalid_values(preflight_cfg: dict, match: str) -> None:
    raw = _minimal_raw_config()
    raw["ai"]["preflight"] = preflight_cfg
    with pytest.raises(ValueError, match=match):
        settings.parse_settings(raw)


def test_openai_native_vision_is_opt_in():
    raw = _minimal_raw_config()
    provider = raw["ai"]["providers"][1]
    assert settings.parse_settings(raw).ai.providers["groq_chat"].supports_vision is False
    provider["supports_vision"] = True
    assert settings.parse_settings(raw).ai.providers["groq_chat"].supports_vision is True
    provider["supports_vision"] = "false"
    with pytest.raises(ValueError, match="supports_vision"):
        settings.parse_settings(raw)


def test_token_usage_database_path_can_be_customized_or_disabled() -> None:
    default_parsed = settings.parse_settings(_minimal_raw_config())
    assert default_parsed.token_usage.database_path == settings.PROJECT_ROOT / "data/token_usage.sqlite3"

    disabled = settings.parse_settings(_minimal_raw_config(token_usage={"database_path": None}))
    assert disabled.token_usage.database_path is None

    custom = settings.parse_settings(
        _minimal_raw_config(token_usage={"database_path": "/tmp/custom.sqlite3"})
    )
    assert str(custom.token_usage.database_path) == "/tmp/custom.sqlite3"


def test_context_store_and_embedding_cpu_thread_settings() -> None:
    default_parsed = settings.parse_settings(_minimal_raw_config())
    assert default_parsed.runtime.context_messages_per_chat == 100
    assert default_parsed.runtime.context_prompt_messages == 30
    assert default_parsed.runtime.context_message_chars == 4_096
    assert default_parsed.runtime.context_prompt_max_chars == 24_000
    assert default_parsed.runtime.context_database_path == (
        settings.PROJECT_ROOT / "data/chat_context.sqlite3"
    )
    assert default_parsed.runtime.context_retention_seconds == 604_800.0
    assert default_parsed.runtime.context_lookup_timeout_seconds == 5.0
    assert default_parsed.embedding.cpu_threads == 2
    assert (
        settings.parse_settings(_minimal_raw_config(embedding={"cpu_threads": None})).embedding.cpu_threads
        is None
    )

    disabled = settings.parse_settings(
        _minimal_raw_config(
            runtime={
                "context_lookup_timeout_seconds": 3.5,
                "context": {"database_path": None, "retention_seconds": 3600},
            },
            embedding={"cpu_threads": 4},
        )
    )
    assert disabled.runtime.context_database_path is None
    assert disabled.runtime.context_retention_seconds == 3600.0
    assert disabled.runtime.context_lookup_timeout_seconds == 3.5
    assert disabled.embedding.cpu_threads == 4

    with pytest.raises(ValueError, match=r"embedding\.cpu_threads"):
        settings.parse_settings(_minimal_raw_config(embedding={"cpu_threads": 0}))
    with pytest.raises(ValueError, match=r"embedding\.cpu_threads"):
        settings.parse_settings(_minimal_raw_config(embedding={"cpu_threads": True}))


@pytest.mark.parametrize(
    ("raw_url", "expected"),
    [
        ("http://127.0.0.1:6333", "http://127.0.0.1:6333"),
        ("http://127.0.0.1:6333/", "http://127.0.0.1:6333"),
        ("https://qdrant.example.com", "https://qdrant.example.com"),
        ("https://qdrant.example.com:6333/prefix/", "https://qdrant.example.com:6333/prefix"),
        ("http://[::1]:6333", "http://[::1]:6333"),
        ("http://[::1]", "http://[::1]"),
        ("http://localhost:1", "http://localhost:1"),
        ("http://localhost:65535", "http://localhost:65535"),
    ],
)
def test_memory_qdrant_url_accepts_valid_endpoints(
    monkeypatch: pytest.MonkeyPatch, raw_url: str, expected: str
) -> None:
    monkeypatch.delenv("SHINAI_QDRANT_URL", raising=False)
    parsed = settings.parse_settings(_minimal_raw_config(memory={"qdrant_url": raw_url}))
    assert parsed.memory.qdrant_url == expected


@pytest.mark.parametrize(
    ("bad_url", "secret"),
    [
        ("http://:supersecret@localhost", "supersecret"),
        ("http://:supersecret@localhost:6333", "supersecret"),
        ("http://:supersecret@localhost:nan", "supersecret"),
        ("http://@localhost", None),
        ("http://:@localhost", None),
        ("http://alice@localhost", "alice"),
        ("http://alice:@localhost", "alice"),
        ("http://alice:supersecret@localhost:6333", "supersecret"),
        ("http://alice:supersecret@[::1", "supersecret"),
        ("http://localhost:nan", None),
        ("http://localhost:supersecret", "supersecret"),
        ("http://localhost:0", None),
        ("http://localhost:-1", None),
        ("http://localhost:65536", None),
        ("http://localhost:+80", None),
        ("http://localhost:80:80", None),
        ("http://localhost:", None),
        ("http://[::1]:", None),
        ("http://[::1]:nan", None),
        ("http://[::1]:0", None),
        ("http://[::1]:65536", None),
        ("ftp://localhost:6333", None),
        ("http://localhost:6333?token=supersecret", "supersecret"),
        ("http://localhost:6333#supersecret", "supersecret"),
    ],
)
def test_memory_qdrant_url_rejects_userinfo_and_invalid_ports_without_leaking_credentials(
    monkeypatch: pytest.MonkeyPatch, bad_url: str, secret: str | None
) -> None:
    monkeypatch.delenv("SHINAI_QDRANT_URL", raising=False)
    with pytest.raises(ValueError, match=r"memory\.qdrant_url") as exc_info:
        settings.parse_settings(_minimal_raw_config(memory={"qdrant_url": bad_url}))
    rendered = "".join(traceback.format_exception(exc_info.value))
    assert exc_info.value.__cause__ is None
    if secret is not None:
        assert secret not in str(exc_info.value)
        assert secret not in rendered


def test_memory_qdrant_url_env_override_is_validated_without_leaking_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SHINAI_QDRANT_URL", "http://:envsecret@localhost:nan")
    with pytest.raises(ValueError, match=r"memory\.qdrant_url") as exc_info:
        settings.parse_settings(_minimal_raw_config())
    rendered = "".join(traceback.format_exception(exc_info.value))
    assert "envsecret" not in str(exc_info.value)
    assert "envsecret" not in rendered
