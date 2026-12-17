import json
from dataclasses import replace

import pytest

from shin_ai.providers import gemini_keys
from shin_ai.settings import ProviderSettings, get_settings


@pytest.fixture
def key_file(monkeypatch, tmp_path):
    path = tmp_path / "data" / "gemini_keys.json"
    monkeypatch.setattr(gemini_keys, "GEMINI_KEYS_FILE", path)
    monkeypatch.setattr(gemini_keys, "DATA_DIR", path.parent)
    monkeypatch.setattr(gemini_keys, "_api_keys", None)
    return path


def test_startup_replaces_stale_keys_and_refreshes_cached_keys(key_file) -> None:
    key_file.parent.mkdir()
    key_file.write_text('{"removed": "old-secret"}')
    assert gemini_keys.get_api_keys() == {"removed": "old-secret"}
    providers = {
        "first": ProviderSettings(name="first", type="gemini", api_keys={"one": "secret-one"}),
        "second": ProviderSettings(name="second", type="gemini", api_keys={"two": "secret-two"}),
        "other": ProviderSettings(name="other", type="openai", api_key="openai-secret"),
    }
    settings = replace(get_settings().ai, providers=providers)

    gemini_keys.initialize_keys(settings)

    expected = {"one": "secret-one", "two": "secret-two"}
    assert json.loads(key_file.read_text()) == expected
    assert gemini_keys.get_api_keys() == expected
    gemini_keys.initialize_keys(settings)
    assert gemini_keys.load_keys() == expected


def test_startup_creates_key_file_and_clears_keys_without_gemini_providers(key_file) -> None:
    gemini_keys.initialize_keys(get_settings().ai)
    assert gemini_keys.get_api_keys()

    gemini_keys.initialize_keys(replace(get_settings().ai, providers={}))

    assert json.loads(key_file.read_text()) == {}
    assert gemini_keys.get_api_keys() == {}


@pytest.mark.asyncio
async def test_gstats_details_delivers_all_80_cooldowns_without_disclosing_secrets(monkeypatch):
    from unittest.mock import AsyncMock

    from pyrogram.parser import Parser

    from shin_ai.coordination import InMemoryCoordinationStore
    from shin_ai.handlers import stats
    from shin_ai.providers import gemini
    from shin_ai.providers.gemini_errors import classify_gemini_error
    from shin_ai.providers.gemini_scheduler import GeminiScheduler

    provider = ProviderSettings(
        name="shared",
        type="gemini",
        api_keys={f"key_{n}": f"secret-{n}" for n in range(20)},
        models=tuple(f"model-{n}" for n in range(4)),
    )
    base = get_settings()
    settings = replace(base, ai=replace(base.ai, providers={provider.name: provider}))
    monkeypatch.setattr(gemini_keys, "get_settings", lambda: settings)
    scheduler = GeminiScheduler(provider.api_keys, provider.models, InMemoryCoordinationStore())
    monkeypatch.setattr(gemini, "get_gemini_scheduler", lambda _: scheduler)
    for model in provider.models:
        for _ in provider.api_keys:
            pair = await scheduler.reserve(model)
            await pair.failed(classify_gemini_error(RuntimeError(f"429 quota on {pair.api_key}")))
    msg = AsyncMock()
    await stats._reply_with_stats(msg, detailed=True)
    pages = [call.args[0] for call in msg.reply_text.await_args_list]
    assert len(pages) > 1
    for page in pages:
        assert len(page.encode("utf-16-le")) <= 8192
        assert "secret-" not in page
        assert page.count("```") == 2
        assert "**Provider: shared**" in page
        await Parser(None).parse(page)
    report = "\n".join(pages)
    assert report.count("Eligible keys: 0/20") == 4
    assert report.count("rate_limit until") == 80
    assert report.count(" UTC") == 80
