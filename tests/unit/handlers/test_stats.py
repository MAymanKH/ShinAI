from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from pyrogram.parser import Parser
from pyrogram.raw.types import MessageEntityPre

from shin_ai.coordination import InMemoryCoordinationStore
from shin_ai.handlers import stats
from shin_ai.providers import gemini, gemini_stats
from shin_ai.providers.gemini_errors import classify_gemini_error
from shin_ai.providers.gemini_scheduler import GeminiScheduler
from shin_ai.settings import (
    GeminiTranscriptionSettings,
    PreflightSettings,
    ProviderSettings,
    TranscriptionSettings,
)


@pytest.mark.asyncio
async def test_gstats_details_delivers_all_80_cooldowns_without_disclosing_secrets(
    override_settings, monkeypatch
) -> None:
    provider = ProviderSettings(
        name="shared",
        type="gemini",
        api_keys={f"key_{n}": f"secret-{n}" for n in range(20)},
        models=tuple(f"model-{n}" for n in range(4)),
    )
    override_settings(
        gemini_stats,
        ai=replace(
            override_settings(gemini_stats).ai,
            providers={provider.name: provider},
            primary=provider.name,
            preflight=PreflightSettings(enabled=False),
        ),
        transcription=TranscriptionSettings(gemini=GeminiTranscriptionSettings(enabled=False)),
    )
    scheduler = GeminiScheduler(provider.api_keys, provider.models, InMemoryCoordinationStore())
    monkeypatch.setattr(gemini, "get_gemini_scheduler", lambda _: scheduler)
    for model in provider.models:
        for _ in provider.api_keys:
            pair = await scheduler.reserve(model)
            assert pair is not None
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
        rendered = await Parser(None).parse(page)
        assert any(isinstance(entity, MessageEntityPre) for entity in rendered["entities"])

    report = "\n".join(pages)
    assert report.count("Eligible keys: 0/20") == 4
    assert report.count("rate_limit until") == 80
    assert report.count(" UTC") == 80
    assert "[REDACTED]" in report


@pytest.mark.asyncio
async def test_gstats_includes_preflight_and_transcription_gemini_pools(
    override_settings, monkeypatch
) -> None:
    provider = ProviderSettings(
        name="main",
        type="gemini",
        api_keys={"k1": "secret-1"},
        models=("gemini-4-hydrogen",),
    )
    store = InMemoryCoordinationStore("stats-aux-test")
    monkeypatch.setattr(gemini_stats, "get_coordination_store", lambda: store)
    base = override_settings(gemini_stats)
    override_settings(
        gemini_stats,
        ai=replace(
            base.ai,
            providers={provider.name: provider},
            primary=provider.name,
            preflight=PreflightSettings(
                enabled=True,
                backend="gemini_decision",
                model="gemini-decision-2",
            ),
        ),
        transcription=replace(
            base.transcription,
            providers=("gemini",),
            gemini=GeminiTranscriptionSettings(enabled=True, model="gemini-transcribe-1"),
        ),
    )
    chat_scheduler = GeminiScheduler(provider.api_keys, provider.models, store)
    monkeypatch.setattr(gemini, "get_gemini_scheduler", lambda _: chat_scheduler)
    monkeypatch.setattr(gemini_stats, "get_api_keys", lambda: dict(provider.api_keys))

    decision_scheduler = GeminiScheduler(provider.api_keys, ("gemini-decision-2",), store)
    decision_pair = await decision_scheduler.reserve("gemini-decision-2")
    assert decision_pair is not None
    await decision_pair.failed(classify_gemini_error(RuntimeError("429 quota retry after 60s")))

    transcribe_scheduler = GeminiScheduler(provider.api_keys, ("gemini-transcribe-1",), store)
    transcribe_pair = await transcribe_scheduler.reserve("gemini-transcribe-1")
    assert transcribe_pair is not None

    msg = AsyncMock()
    await stats._reply_with_stats(msg, detailed=True)
    report = "\n\n".join(call.args[0] for call in msg.reply_text.await_args_list)

    assert "**Provider: main**" in report
    assert "**Preflight (main)**" in report
    assert "Model: gemini-decision-2 (unavailable)" in report
    assert "k1: rate_limit until" in report
    assert "**Transcription (main)**" in report
    assert "Model: gemini-transcribe-1 (busy)" in report
    assert "Eligible keys: 0/1 | Busy: 1 | Cooling: 0" in report
    assert "secret-1" not in report
    await transcribe_pair.release()


@pytest.mark.asyncio
async def test_stats_show_reachable_chat_assignments_and_respect_auxiliary_overrides(
    override_settings, monkeypatch
):
    shared = ProviderSettings(name="shared", type="gemini", api_keys={"a": "shared-secret"})
    scoped = ProviderSettings(
        name="scoped", type="gemini", api_keys={"b": "scoped-secret"}, chats={"telegram": ("10", "11")}
    )
    shadowed = replace(scoped, name="shadowed", api_keys={"c": "other-secret"})
    providers = {p.name: p for p in (shared, scoped, shadowed)}
    store = InMemoryCoordinationStore()
    monkeypatch.setattr(
        gemini, "get_gemini_scheduler", lambda p: GeminiScheduler(p.api_keys, p.models, store)
    )
    monkeypatch.setattr(gemini_stats, "get_coordination_store", lambda: store)
    base = override_settings(gemini_stats)
    decision = PreflightSettings(backend="gemini_decision")
    transcription = GeminiTranscriptionSettings()
    for model in (decision.model, transcription.model):
        pair = await GeminiScheduler(scoped.api_keys, [model], store).reserve(model)
        await pair.failed(classify_gemini_error(RuntimeError("429 quota")))

    async def sections(preflight, audio):
        override_settings(
            gemini_stats,
            ai=replace(base.ai, primary="shared", providers=providers, preflight=preflight),
            transcription=replace(base.transcription, providers=("gemini",), gemini=audio),
        )
        return [
            (section.title, model.eligible_keys)
            for section in await gemini_stats.collect_gemini_stats()
            for model in section.snapshot.models.values()
        ]

    assert await sections(decision, transcription) == [
        ("Preflight (shared)", 1),
        ("Preflight (scoped)", 0),
        ("Transcription (shared)", 1),
        ("Transcription (scoped)", 0),
    ]
    assert await sections(
        replace(decision, provider="scoped"), replace(transcription, api_keys={"x": "dedicated-secret"})
    ) == [
        ("Preflight (scoped)", 0),
        ("Transcription (dedicated)", 1),
    ]
