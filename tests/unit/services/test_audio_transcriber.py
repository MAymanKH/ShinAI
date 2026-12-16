import asyncio
import base64
import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from shin_ai.coordination import InMemoryCoordinationStore
from shin_ai.providers import registry as registry_module
from shin_ai.services import audio_transcriber, transcription_backends
from shin_ai.services.audio_transcriber import (
    WhisperProcessManager,
    _file_suffix,
    _transcribe_with_model,
    _TranscriptionCancelled,
)
from shin_ai.services.native_work import NativeWorkLimiter
from shin_ai.settings import (
    GeminiTranscriptionSettings,
    GroqTranscriptionSettings,
    ProviderSettings,
    TranscriptionSettings,
    get_settings,
)


class _Segment:
    def __init__(self, text: str) -> None:
        self.text = text


class _FakeModel:
    def __init__(self) -> None:
        self.path: str | None = None
        self.language = "missing"

    def transcribe(self, path: str, **kwargs):
        self.path = path
        self.language = kwargs["language"]
        assert Path(path).read_bytes() == b"audio"
        return iter([_Segment(" hello "), _Segment(""), _Segment("world")]), SimpleNamespace(
            language="en",
            language_probability=0.98,
        )


def test_file_suffix_normalizes_mime_parameters() -> None:
    assert _file_suffix("audio/webm; codecs=opus") == ".webm"
    assert _file_suffix("unknown/type") == ".ogg"


def test_transcribe_with_model_materializes_segments_and_removes_temp_file() -> None:
    model = _FakeModel()

    text, language, probability = _transcribe_with_model(
        model,
        b"audio",
        "audio/webm",
        "auto",
    )

    assert text == "hello world"
    assert language == "en"
    assert probability == 0.98
    assert model.language is None
    assert model.path is not None
    assert not Path(model.path).exists()


def test_process_manager_terminates_worker_after_cancellation(monkeypatch) -> None:
    class FakeConnection:
        def send(self, _command) -> None:
            return None

        def poll(self, _timeout: float) -> bool:
            return False

    manager = WhisperProcessManager(
        model_name="fake",
        cpu_threads=1,
        language="auto",
        idle_timeout_seconds=60,
        timeout_seconds=60,
    )
    manager._connection = FakeConnection()
    cancel_event = threading.Event()
    cancel_event.set()
    discarded: list[bool] = []
    monkeypatch.setattr(manager, "_start_worker", lambda: None)
    monkeypatch.setattr(
        manager,
        "_discard_worker",
        lambda *, terminate: discarded.append(terminate),
    )

    with pytest.raises(_TranscriptionCancelled):
        manager.transcribe(b"audio", "audio/ogg", cancel_event)

    assert discarded == [True]


def test_audio_downloads_are_bounded_before_inference(monkeypatch, override_settings) -> None:
    async def scenario() -> None:
        active = 0
        peak = 0

        async def oversized_loader() -> bytes:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0)
            active -= 1
            return b"1234"

        override_settings(audio_transcriber, "transcription", max_file_bytes=3)
        # One shared limiter: the point of the test is that both downloads
        # contend for the same single slot.
        limiter = NativeWorkLimiter(1, task_name="test-transcription")
        monkeypatch.setattr(audio_transcriber, "_get_limiter", lambda: limiter)
        results = await asyncio.gather(
            audio_transcriber.transcribe_audio_source(oversized_loader),
            audio_transcriber.transcribe_audio_source(oversized_loader),
        )

        assert results == ["", ""]
        assert peak == 1

    asyncio.run(scenario())


def test_cancelled_process_transcription_signals_worker_and_holds_slot(
    monkeypatch, override_settings
) -> None:
    async def scenario() -> None:
        native_started = asyncio.Event()
        cancellation_seen = asyncio.Event()
        calls = 0

        async def fake_to_thread(_function, _audio, _mime, cancel_event):
            nonlocal calls
            calls += 1
            if calls == 1:
                native_started.set()
                while not cancel_event.is_set():  # noqa: ASYNC110 - models a native thread
                    await asyncio.sleep(0)
                cancellation_seen.set()
            return "transcribed"

        base_settings = get_settings()
        local_only = replace(
            base_settings,
            transcription=replace(
                base_settings.transcription,
                providers=("local",),
                cache_enabled=False,
                local=replace(base_settings.transcription.local, process_isolation=True),
            ),
        )
        monkeypatch.setattr(audio_transcriber, "get_settings", lambda: local_only)
        monkeypatch.setattr(asyncio, "to_thread", fake_to_thread)
        limiter = NativeWorkLimiter(1, task_name="test-transcription")
        monkeypatch.setattr(audio_transcriber, "_get_limiter", lambda: limiter)

        first = asyncio.create_task(audio_transcriber.transcribe_audio(b"first"))
        await native_started.wait()
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first

        second = asyncio.create_task(audio_transcriber.transcribe_audio(b"second"))
        await cancellation_seen.wait()
        assert limiter.active_count == 1
        assert await second == "transcribed"
        assert calls == 2
        await limiter.close()

    asyncio.run(scenario())


@pytest.fixture(autouse=True)
def _reset_transcription_state(monkeypatch):
    audio_transcriber._clear_transcript_cache()
    transcription_backends._gemini_transcription_schedulers.clear()
    transcription_backends._groq_clients.clear()
    store = InMemoryCoordinationStore("transcription-test")
    monkeypatch.setattr(transcription_backends, "get_coordination_store", lambda: store)
    yield
    audio_transcriber._clear_transcript_cache()
    transcription_backends._gemini_transcription_schedulers.clear()
    transcription_backends._groq_clients.clear()


def test_mime_normalization_and_upload_mapping() -> None:
    assert transcription_backends.normalize_audio_mime_type("audio/ogg; codecs=opus") == "audio/ogg"
    assert transcription_backends.normalize_audio_mime_type("audio/mp4") == "audio/m4a"
    assert transcription_backends.normalize_audio_mime_type("audio/x-wav") == "audio/wav"
    assert transcription_backends._gemini_mime_type("application/octet-stream") == "audio/ogg"
    assert transcription_backends._groq_upload_info("audio/opus") == ("audio.ogg", "audio/ogg")
    assert transcription_backends._groq_upload_info("audio/ogg; codecs=opus") == ("audio.ogg", "audio/ogg")
    assert transcription_backends._groq_upload_info("audio/mp4") == ("audio.m4a", "audio/mp4")


def test_fallback_chain_prefers_gemini_then_groq_then_local(monkeypatch, caplog) -> None:
    async def scenario() -> None:
        base = get_settings()
        settings = replace(
            base,
            transcription=replace(
                base.transcription,
                providers=("gemini", "groq", "local"),
                cache_enabled=False,
            ),
        )
        monkeypatch.setattr(audio_transcriber, "get_settings", lambda: settings)
        limiter = NativeWorkLimiter(1, task_name="test-fallback")
        monkeypatch.setattr(audio_transcriber, "_get_limiter", lambda: limiter)

        with caplog.at_level("INFO", logger="shin_ai"):
            # 1. Gemini succeeds -> Groq and local are never called.
            long_transcript = "أنا عملت deploy للـ backend " + ("وكل حاجة شغالة تمام " * 10)
            gem = AsyncMock(return_value=long_transcript)
            groq = AsyncMock(return_value="groq text")
            local = AsyncMock(return_value="local text")
            monkeypatch.setattr(audio_transcriber, "transcribe_with_gemini", gem)
            monkeypatch.setattr(audio_transcriber, "transcribe_with_groq", groq)
            monkeypatch.setattr(audio_transcriber, "_transcribe_local", local)

            assert (
                await audio_transcriber.transcribe_audio(b"clip-1", platform="telegram", chat_id=10)
                == long_transcript
            )
            gem.assert_awaited_once_with(b"clip-1", "audio/ogg", platform="telegram", chat_id=10)
            groq.assert_not_awaited()
            local.assert_not_awaited()

            # 2. Gemini fails -> Groq succeeds -> local is never called.
            gem = AsyncMock(side_effect=RuntimeError("429 quota exceeded"))
            groq = AsyncMock(return_value="groq fallback transcript")
            local = AsyncMock(return_value="local text")
            monkeypatch.setattr(audio_transcriber, "transcribe_with_gemini", gem)
            monkeypatch.setattr(audio_transcriber, "transcribe_with_groq", groq)
            monkeypatch.setattr(audio_transcriber, "_transcribe_local", local)

            assert await audio_transcriber.transcribe_audio(b"clip-2") == "groq fallback transcript"
            gem.assert_awaited_once()
            groq.assert_awaited_once()
            local.assert_not_awaited()

            # 3. Gemini unavailable and Groq fails -> local Whisper runs as last resort.
            gem = AsyncMock(side_effect=transcription_backends.BackendUnavailable("no keys"))
            groq = AsyncMock(side_effect=RuntimeError("groq timeout"))
            huge_transcript = "x" * (audio_transcriber._LOG_TRANSCRIPT_MAX_CHARS + 50)
            local = AsyncMock(return_value=huge_transcript)
            monkeypatch.setattr(audio_transcriber, "transcribe_with_gemini", gem)
            monkeypatch.setattr(audio_transcriber, "transcribe_with_groq", groq)
            monkeypatch.setattr(audio_transcriber, "_transcribe_local", local)

            assert await audio_transcriber.transcribe_audio(b"clip-3") == huge_transcript
            local.assert_awaited_once()

            # 4. Gemini succeeds with empty string (silence) -> does not wake local Whisper.
            gem = AsyncMock(return_value="")
            groq = AsyncMock(return_value="should not run")
            local = AsyncMock(return_value="should not run")
            monkeypatch.setattr(audio_transcriber, "transcribe_with_gemini", gem)
            monkeypatch.setattr(audio_transcriber, "transcribe_with_groq", groq)
            monkeypatch.setattr(audio_transcriber, "_transcribe_local", local)

            assert await audio_transcriber.transcribe_audio(b"silence") == ""
            groq.assert_not_awaited()
            local.assert_not_awaited()

        completed = [
            record
            for record in caplog.records
            if getattr(record, "event_name", None) == "transcription.completed"
        ]
        assert [(r.event_fields["provider"], r.event_fields["model"]) for r in completed] == [
            ("gemini", settings.transcription.gemini.model),
            ("groq", settings.transcription.groq.model),
            ("local", settings.transcription.local.model),
            ("gemini", settings.transcription.gemini.model),
        ]
        assert f"provider=gemini model={settings.transcription.gemini.model}" in completed[0].getMessage()
        assert long_transcript in completed[0].getMessage()
        assert completed[0].event_fields["text"] == long_transcript
        assert f"provider=groq model={settings.transcription.groq.model}" in completed[1].getMessage()
        assert completed[1].event_fields["text"] == "groq fallback transcript"
        assert f"provider=local model={settings.transcription.local.model}" in completed[2].getMessage()
        assert (
            completed[2].event_fields["text"] == ("x" * audio_transcriber._LOG_TRANSCRIPT_MAX_CHARS) + "..."
        )

        fallbacks = [
            record
            for record in caplog.records
            if getattr(record, "event_name", None) == "transcription.fallback"
        ]
        assert [(r.event_fields["provider"], r.event_fields["model"]) for r in fallbacks] == [
            ("gemini", settings.transcription.gemini.model),
            ("groq", settings.transcription.groq.model),
        ]

        await limiter.close()

    asyncio.run(scenario())


def test_transcript_cache_hits_and_evicts_lru(monkeypatch, caplog) -> None:
    async def scenario() -> None:
        base = get_settings()
        settings = replace(
            base,
            transcription=replace(
                base.transcription,
                providers=("gemini",),
                cache_enabled=True,
                cache_max_entries=2,
            ),
        )
        monkeypatch.setattr(audio_transcriber, "get_settings", lambda: settings)
        limiter = NativeWorkLimiter(1, task_name="test-cache")
        monkeypatch.setattr(audio_transcriber, "_get_limiter", lambda: limiter)

        calls: list[bytes] = []

        async def fake_gemini(audio_bytes, _mime, **_kwargs):
            calls.append(audio_bytes)
            return f"text:{audio_bytes.decode()}"

        monkeypatch.setattr(audio_transcriber, "transcribe_with_gemini", fake_gemini)

        with caplog.at_level("INFO", logger="shin_ai"):
            assert await audio_transcriber.transcribe_audio(b"a") == "text:a"
            assert await audio_transcriber.transcribe_audio(b"a") == "text:a"
            assert calls == [b"a"]

            assert await audio_transcriber.transcribe_audio(b"b") == "text:b"
            # Touch 'a' so 'b' becomes least-recently-used.
            assert await audio_transcriber.transcribe_audio(b"a") == "text:a"
            assert await audio_transcriber.transcribe_audio(b"c") == "text:c"
            assert calls == [b"a", b"b", b"c"]

            # 'a' is still cached, 'b' was evicted.
            assert await audio_transcriber.transcribe_audio(b"a") == "text:a"
            assert await audio_transcriber.transcribe_audio(b"b") == "text:b"
            assert calls == [b"a", b"b", b"c", b"b"]

        cache_hits = [
            record
            for record in caplog.records
            if getattr(record, "event_name", None) == "transcription.cache_hit"
        ]
        assert len(cache_hits) == 3
        assert cache_hits[0].event_fields["provider"] == "gemini"
        assert cache_hits[0].event_fields["model"] == settings.transcription.gemini.model
        assert cache_hits[0].event_fields["text"] == "text:a"
        assert f"provider=gemini model={settings.transcription.gemini.model}" in cache_hits[0].getMessage()
        assert "text='text:a'" in cache_hits[0].getMessage()

        await limiter.close()

    asyncio.run(scenario())


def test_gemini_backend_inline_payload_and_key_rotation(monkeypatch) -> None:
    async def scenario() -> None:
        base = get_settings()
        settings = replace(
            base,
            transcription=TranscriptionSettings(
                gemini=GeminiTranscriptionSettings(
                    model="gemini-transcribe-1",
                    mode="verbatim",
                    language_codes=("ar-EG", "en-US"),
                    custom_vocabulary=("ShinAI", "deploy"),
                    api_keys={"k1": "secret-1", "k2": "secret-2"},
                    inline_max_bytes=1_024,
                )
            ),
        )
        monkeypatch.setattr(transcription_backends, "get_settings", lambda: settings)

        seen_calls: list[tuple[str, dict]] = []

        def fake_client(api_key: str):
            async def create(**kwargs):
                seen_calls.append((api_key, kwargs))
                if api_key == "secret-1":
                    raise RuntimeError("429 rate limit exceeded")
                return SimpleNamespace(status="completed", output_text="أنا عملت deploy", errors=None)

            return SimpleNamespace(aio=SimpleNamespace(interactions=SimpleNamespace(create=create)))

        monkeypatch.setattr(transcription_backends, "_get_genai_client", fake_client)

        text = await transcription_backends.transcribe_with_gemini(b"ogg-bytes", "audio/ogg; codecs=opus")
        assert text == "أنا عملت deploy"
        assert len(seen_calls) == 2
        assert {key for key, _ in seen_calls} == {"secret-1", "secret-2"}

        payload = seen_calls[-1][1]
        assert payload["model"] == "gemini-transcribe-1"
        assert payload["store"] is False
        assert payload["input"] == [
            {
                "type": "audio",
                "data": base64.b64encode(b"ogg-bytes").decode("ascii"),
                "mime_type": "audio/ogg",
            }
        ]
        assert payload["generation_config"] == {
            "transcription_config": {
                "mode": {"type": "verbatim"},
                "language_codes": ["ar-EG", "en-US"],
                "custom_vocabulary": ["ShinAI", "deploy"],
            }
        }

    asyncio.run(scenario())


def test_gemini_backend_uploads_large_audio_and_cleans_up(monkeypatch) -> None:
    async def scenario() -> None:
        base = get_settings()
        settings = replace(
            base,
            transcription=TranscriptionSettings(
                gemini=GeminiTranscriptionSettings(
                    api_keys={"k1": "secret-1"},
                    inline_max_bytes=4,
                )
            ),
        )
        monkeypatch.setattr(transcription_backends, "get_settings", lambda: settings)

        uploaded_mimes: list[str] = []
        deleted_names: list[str] = []
        received_inputs: list[list[dict]] = []

        async def upload(*, file, config):
            assert file.read() == b"0123456789"
            uploaded_mimes.append(config["mime_type"])
            return SimpleNamespace(uri="https://files.example/abc", name="files/abc")

        async def delete(*, name):
            deleted_names.append(name)

        async def create(**kwargs):
            received_inputs.append(kwargs["input"])
            return SimpleNamespace(
                status="completed",
                output_text=None,
                steps=[{"type": "model_output", "content": [{"type": "text", "text": "uploaded text"}]}],
                errors=None,
            )

        client = SimpleNamespace(
            aio=SimpleNamespace(
                files=SimpleNamespace(upload=upload, delete=delete),
                interactions=SimpleNamespace(create=create),
            )
        )
        monkeypatch.setattr(transcription_backends, "_get_genai_client", lambda _: client)

        text = await transcription_backends.transcribe_with_gemini(b"0123456789", "audio/mp4")
        assert text == "uploaded text"
        assert uploaded_mimes == ["audio/m4a"]
        assert received_inputs == [
            [{"type": "audio", "uri": "https://files.example/abc", "mime_type": "audio/m4a"}]
        ]
        assert deleted_names == ["files/abc"]

    asyncio.run(scenario())


def test_gemini_backend_fails_fast_on_invalid_request_without_burning_keys(monkeypatch) -> None:
    async def scenario() -> None:
        base = get_settings()
        settings = replace(
            base,
            transcription=TranscriptionSettings(
                gemini=GeminiTranscriptionSettings(
                    api_keys={"k1": "secret-1", "k2": "secret-2", "k3": "secret-3"},
                )
            ),
        )
        monkeypatch.setattr(transcription_backends, "get_settings", lambda: settings)

        attempts = 0

        def fake_client(_api_key: str):
            async def create(**_kwargs):
                nonlocal attempts
                attempts += 1
                err = RuntimeError("bad audio format")
                err.status_code = 400
                raise err

            return SimpleNamespace(aio=SimpleNamespace(interactions=SimpleNamespace(create=create)))

        monkeypatch.setattr(transcription_backends, "_get_genai_client", fake_client)

        with pytest.raises(RuntimeError, match="bad audio format"):
            await transcription_backends.transcribe_with_gemini(b"corrupt", "audio/ogg")
        assert attempts == 1

    asyncio.run(scenario())


def test_gemini_backend_respects_chat_scoped_provider_pool(monkeypatch) -> None:
    async def scenario() -> None:
        providers = {
            "shared": ProviderSettings(
                name="shared",
                type="gemini",
                models=("gemini-3.5-flash",),
                api_keys={"shared_k": "shared-secret"},
            ),
            "dedicated": ProviderSettings(
                name="dedicated",
                type="gemini",
                models=("gemini-3.5-flash",),
                api_keys={"ded_k": "dedicated-secret"},
                chats={"telegram": ("42",)},
            ),
        }
        base = get_settings()
        settings = replace(
            base,
            ai=replace(base.ai, providers=providers, primary="shared", fallbacks=()),
            transcription=TranscriptionSettings(),
        )
        monkeypatch.setattr(registry_module, "get_settings", lambda: settings)
        monkeypatch.setattr(transcription_backends, "get_settings", lambda: settings)
        monkeypatch.setattr(
            transcription_backends,
            "get_api_keys",
            lambda: {"shared_k": "shared-secret", "ded_k": "dedicated-secret"},
        )

        used_keys: list[str] = []

        def fake_client(api_key: str):
            async def create(**_kwargs):
                used_keys.append(api_key)
                return SimpleNamespace(status="completed", output_text="ok", errors=None)

            return SimpleNamespace(aio=SimpleNamespace(interactions=SimpleNamespace(create=create)))

        monkeypatch.setattr(transcription_backends, "_get_genai_client", fake_client)

        assert (
            await transcription_backends.transcribe_with_gemini(
                b"x", "audio/ogg", platform="telegram", chat_id=42
            )
            == "ok"
        )
        assert (
            await transcription_backends.transcribe_with_gemini(
                b"x", "audio/ogg", platform="telegram", chat_id=99
            )
            == "ok"
        )
        assert used_keys == ["dedicated-secret", "shared-secret"]

    asyncio.run(scenario())


def test_groq_backend_request_and_rate_limit_cooldown(monkeypatch) -> None:
    async def scenario() -> None:
        providers = {
            "chat_groq": ProviderSettings(
                name="chat_groq",
                type="openai",
                base_url="https://api.groq.com/openai/v1",
                api_key="gsk_from_ai_providers",
                model="llama-3.3-70b-versatile",
            )
        }
        base = get_settings()
        settings = replace(
            base,
            ai=replace(base.ai, providers=providers, primary="chat_groq", fallbacks=()),
            transcription=TranscriptionSettings(
                groq=GroqTranscriptionSettings(
                    model="whisper-large-v3",
                    language="auto",
                    prompt="Arabic and English terms",
                    cooldown_seconds=120.0,
                )
            ),
        )
        monkeypatch.setattr(transcription_backends, "get_settings", lambda: settings)

        recorded: list[dict] = []
        fail_next = False

        async def fake_create(**kwargs):
            recorded.append(kwargs)
            if fail_next:
                err = RuntimeError("429 Too Many Requests")
                err.status_code = 429
                raise err
            return SimpleNamespace(text="  أهلا hello  ")

        fake_client = SimpleNamespace(
            audio=SimpleNamespace(transcriptions=SimpleNamespace(create=fake_create)),
            close=AsyncMock(),
        )
        monkeypatch.setattr(transcription_backends, "_get_groq_client", AsyncMock(return_value=fake_client))

        # Auto-discovered from ai.providers; language='auto' omitted.
        result = await transcription_backends.transcribe_with_groq(b"voice-data", "audio/ogg; codecs=opus")
        assert result == "أهلا hello"
        assert recorded[0]["model"] == "whisper-large-v3"
        assert recorded[0]["file"] == ("audio.ogg", b"voice-data", "audio/ogg")
        assert "language" not in recorded[0]
        assert recorded[0]["prompt"] == "Arabic and English terms"

        # Rate limit sets shared cooldown so subsequent call skips Groq immediately.
        fail_next = True
        with pytest.raises(RuntimeError, match="429"):
            await transcription_backends.transcribe_with_groq(b"voice-data", "audio/ogg")
        with pytest.raises(transcription_backends.BackendUnavailable, match="cooldown"):
            await transcription_backends.transcribe_with_groq(b"voice-data", "audio/ogg")
        assert len(recorded) == 2

    asyncio.run(scenario())


def test_groq_backend_skips_when_unconfigured(monkeypatch) -> None:
    async def scenario() -> None:
        providers = {
            "deepseek": ProviderSettings(
                name="deepseek",
                type="openai",
                base_url="https://api.deepseek.com",
                api_key="sk_test",
                model="deepseek-chat",
            )
        }
        base = get_settings()
        settings = replace(
            base,
            ai=replace(base.ai, providers=providers, primary="deepseek", fallbacks=()),
            transcription=TranscriptionSettings(groq=GroqTranscriptionSettings(api_key=None)),
        )
        monkeypatch.setattr(transcription_backends, "get_settings", lambda: settings)

        with pytest.raises(transcription_backends.BackendUnavailable, match="No Groq API key"):
            await transcription_backends.transcribe_with_groq(b"voice", "audio/ogg")

    asyncio.run(scenario())
