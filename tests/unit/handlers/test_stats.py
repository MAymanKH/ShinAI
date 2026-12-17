from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pyrogram import StopPropagation
from pyrogram.enums import ParseMode
from pyrogram.parser import Parser
from pyrogram.raw.types import MessageEntityBlockquote, MessageEntityCode, MessageEntityPre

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
            await pair.failed(classify_gemini_error(RuntimeError(f"429 quota <tag> on {pair.api_key}")))

    msg = AsyncMock()
    await stats._reply_with_stats(msg, detailed=True)
    pages = [call.args[0] for call in msg.reply_text.await_args_list]
    assert len(pages) > 1
    rendered_texts = []
    for call in msg.reply_text.await_args_list:
        page = call.args[0]
        assert call.kwargs["parse_mode"] == ParseMode.HTML
        assert len(page.encode("utf-16-le")) <= 8192
        assert "secret-" not in page
        assert "```" not in page
        assert page.count("<blockquote>") == page.count("</blockquote>") == 1
        assert "<b>shared</b>" in page
        rendered = await Parser(None).parse(page, ParseMode.HTML)
        assert any(isinstance(entity, MessageEntityBlockquote) for entity in rendered["entities"])
        assert any(isinstance(entity, MessageEntityCode) for entity in rendered["entities"])
        assert not any(isinstance(entity, MessageEntityPre) for entity in rendered["entities"])
        rendered_texts.append(rendered["message"])

    report = "\n".join(rendered_texts)
    assert report.count("0/20 eligible · 20 cooling") == 4
    assert report.count("rate_limit until") == 80
    assert report.count(" UTC") == 80
    assert report.count("<tag>") == 80
    assert "[REDACTED]" in report


@pytest.mark.asyncio
async def test_gstats_hides_auxiliary_pools_by_default_and_shows_them_with_all(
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

    handlers = {}

    class _Client:
        me = SimpleNamespace(username="ShinAIBot", usernames=[])

        def on_message(self, filters=None, group: int = 0):
            def decorator(func):
                handlers[func.__name__] = (func, filters)
                return func

            return decorator

    client = _Client()
    stats.register(client)
    monkeypatch.setattr(stats, "check_gstats_rate_limit", lambda _user_id: 0)
    monkeypatch.setattr(stats, "get_settings", lambda: SimpleNamespace(admin_user_id=42))

    async def run_command(handler_name: str, text: str) -> str:
        func, cmd_filter = handlers[handler_name]
        msg = SimpleNamespace(
            text=text,
            from_user=SimpleNamespace(id=42),
            reply_text=AsyncMock(),
        )
        assert await cmd_filter(client, msg)
        with pytest.raises(StopPropagation):
            await func(client, msg)
        rendered = [
            (await Parser(None).parse(call.args[0], call.kwargs["parse_mode"]))["message"]
            for call in msg.reply_text.await_args_list
        ]
        return "\n\n".join(rendered)

    default_report = await run_command("stats_command", "/gstats")
    assert "main" in default_report
    assert "gemini-4-hydrogen" in default_report
    assert "preflight" not in default_report.casefold()
    assert "transcription" not in default_report.casefold()
    assert "gemini-decision-2" not in default_report
    assert "gemini-transcribe-1" not in default_report

    all_report = await run_command("stats_command", "/gstats all")
    assert "Preflight · main" in all_report
    assert "🔴 gemini-decision-2 · unavailable" in all_report
    assert "Transcription · main" in all_report
    assert "🟡 gemini-transcribe-1 · busy" in all_report
    assert "0/1 eligible · 1 busy" in all_report
    assert "secret-1" not in all_report

    default_details = await run_command("stats_details_command", "/gstats_details")
    assert "preflight" not in default_details.casefold()
    assert "transcription" not in default_details.casefold()

    all_details = await run_command("stats_details_command", "/gstats_details ALL")
    assert "Preflight · main" in all_details
    assert "k1: rate_limit until" in all_details
    assert "Transcription · main" in all_details
    assert "secret-1" not in all_details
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

    async def sections(preflight, audio, *, include_auxiliary: bool = True):
        override_settings(
            gemini_stats,
            ai=replace(base.ai, primary="shared", providers=providers, preflight=preflight),
            transcription=replace(base.transcription, providers=("gemini",), gemini=audio),
        )
        return [
            (section.title, model.eligible_keys)
            for section in await gemini_stats.collect_gemini_stats(include_auxiliary=include_auxiliary)
            for model in section.snapshot.models.values()
        ]

    assert await sections(decision, transcription, include_auxiliary=False) == []
    assert await sections(decision, transcription) == [
        ("Preflight · shared", 1),
        ("Preflight · scoped", 0),
        ("Transcription · shared", 1),
        ("Transcription · scoped", 0),
    ]
    assert await sections(
        replace(decision, provider="scoped"), replace(transcription, api_keys={"x": "dedicated-secret"})
    ) == [
        ("Preflight · scoped", 0),
        ("Transcription · dedicated", 1),
    ]
