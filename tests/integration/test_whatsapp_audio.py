"""Exercise WhatsApp voice-note downloads and the installed Whisper decoder offline."""

import asyncio
from io import BytesIO
from types import SimpleNamespace

import av
import pytest
from faster_whisper.audio import decode_audio

from shin_ai.platforms import whatsapp
from shin_ai.platforms.whatsapp_runtime import MessageEvent, WaMessage
from shin_ai.services import media as media_service
from shin_ai.services.media import transcribe_chat_audio


@pytest.mark.integration
def test_whisper_decodes_ogg_opus() -> None:
    # 100 ms of silence, encoded locally so CI needs no model or media fixture.
    buffer = BytesIO()
    with av.open(buffer, "w", format="ogg") as output:
        stream = output.add_stream("libopus", rate=48000)
        frame = av.AudioFrame(format="s16", layout="mono", samples=4800)
        frame.sample_rate = 48000
        frame.pts = 0
        frame.planes[0].update(bytes(frame.planes[0].buffer_size))
        output.mux(stream.encode(frame))
        output.mux(stream.encode(None))

    buffer.seek(0)
    assert len(decode_audio(buffer)) == 1600


@pytest.mark.integration
@pytest.mark.parametrize("quoted", [False, True])
def test_wrapped_voice_note_is_transcribed(monkeypatch, quoted) -> None:
    event = MessageEvent()
    event.Info.ID = "current"
    body = event.Message
    if quoted:
        body.extendedTextMessage.text = "What did they say?"
        context = body.extendedTextMessage.contextInfo
        context.stanzaID = "previous"
        body = context.quotedMessage
    audio = body.ephemeralMessage.message.audioMessage
    audio.PTT = True
    audio.mimetype = "audio/ogg; codecs=opus"
    audio.directPath = "/voice-note"
    audio.fileLength = 5

    def download_any(message):
        # Whatsmeow only looks at media on the top-level message.
        return b"voice" if message.audioMessage.directPath == "/voice-note" else b""

    client = SimpleNamespace(me=None, download_any=download_any)
    monkeypatch.setattr(whatsapp, "NewClient", lambda _: client)
    platform = whatsapp.WhatsAppPlatform("test")

    async def transcribe(loader, mime_type, **_kwargs):
        assert mime_type == audio.mimetype
        return "السلام عليكم" if await loader() == b"voice" else ""

    monkeypatch.setattr(media_service, "transcribe_audio_source", transcribe)

    async def scenario():
        message = await platform.ingest_event_message(event)
        return await transcribe_chat_audio(platform, message)

    result = asyncio.run(scenario())
    assert "السلام عليكم" in result


@pytest.mark.integration
def test_wrapped_history_sync_voice_note_is_transcribed(monkeypatch) -> None:
    wrapped = WaMessage()
    audio = wrapped.ephemeralMessage.message.audioMessage
    audio.PTT = True
    audio.mimetype = "audio/ogg; codecs=opus"
    audio.directPath = "/history-voice"
    audio.fileLength = 5

    def download_any(message):
        return b"voice" if message.audioMessage.directPath == "/history-voice" else b""

    client = SimpleNamespace(me=None, download_any=download_any)
    monkeypatch.setattr(whatsapp, "NewClient", lambda _: client)
    platform = whatsapp.WhatsAppPlatform("test")

    sync_event = SimpleNamespace(
        Data=SimpleNamespace(
            phoneNumberToLidMappings=[],
            pushnames=[],
            conversations=[
                SimpleNamespace(
                    ID="120363000111@g.us",
                    name="Group",
                    messages=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                key=SimpleNamespace(
                                    remoteJID="120363000111@g.us",
                                    fromMe=False,
                                    ID="SYNC-VOICE",
                                    participant="201111111111@s.whatsapp.net",
                                ),
                                participant="",
                                pushName="Omar",
                                messageTimestamp=1700000010,
                                message=wrapped,
                            )
                        )
                    ],
                )
            ],
        )
    )
    platform.ingest_history_sync(sync_event)

    async def transcribe(loader, mime_type, **_kwargs):
        assert mime_type == audio.mimetype
        return "أهلاً بك" if await loader() == b"voice" else ""

    monkeypatch.setattr(media_service, "transcribe_audio_source", transcribe)

    async def scenario():
        synced = await platform.get_message("120363000111@g.us", "SYNC-VOICE")
        assert synced is not None
        return await transcribe_chat_audio(platform, synced)

    result = asyncio.run(scenario())
    assert "أهلاً بك" in result


@pytest.mark.integration
def test_whatsapp_voice_note_and_image_survive_cache_eviction_and_restart(monkeypatch) -> None:
    def _voice_event(msg_id: str, direct_path: str) -> MessageEvent:
        event = MessageEvent()
        event.Info.ID = msg_id
        event.Info.Timestamp = 1_798_000_010
        event.Info.MessageSource.Chat.User = "120363408334284615"
        event.Info.MessageSource.Chat.Server = "g.us"
        event.Info.MessageSource.IsGroup = True
        event.Info.MessageSource.Sender.User = "201111111111"
        event.Info.MessageSource.Sender.Server = "s.whatsapp.net"
        event.Info.Pushname = "Ahmed Saed"
        audio = event.Message.audioMessage
        audio.PTT = True
        audio.mimetype = "audio/ogg; codecs=opus"
        audio.directPath = direct_path
        audio.fileLength = 5
        return event

    def _photo_event(msg_id: str, direct_path: str) -> MessageEvent:
        event = MessageEvent()
        event.Info.ID = msg_id
        event.Info.Timestamp = 1_798_000_015
        event.Info.MessageSource.Chat.User = "120363408334284615"
        event.Info.MessageSource.Chat.Server = "g.us"
        event.Info.MessageSource.IsGroup = True
        event.Info.MessageSource.Sender.User = "201111111111"
        event.Info.MessageSource.Sender.Server = "s.whatsapp.net"
        event.Info.Pushname = "Ahmed Saed"
        image = event.Message.imageMessage
        image.mimetype = "image/jpeg"
        image.directPath = direct_path
        image.fileLength = 6
        image.JPEGThumbnail = b"x" * 20_000
        return event

    def _text_event(msg_id: str, text: str) -> MessageEvent:
        event = MessageEvent()
        event.Info.ID = msg_id
        event.Info.Timestamp = 1_798_000_020
        event.Info.MessageSource.Chat.User = "120363408334284615"
        event.Info.MessageSource.Chat.Server = "g.us"
        event.Info.MessageSource.IsGroup = True
        event.Info.MessageSource.Sender.User = "201222222222"
        event.Info.MessageSource.Sender.Server = "s.whatsapp.net"
        event.Info.Pushname = "User"
        event.Message.conversation = text
        return event

    def download_any(message):
        if message.audioMessage.directPath == "/voice-1":
            return b"voice"
        if message.imageMessage.directPath == "/photo-1":
            return b"imgbin"
        return b""

    client = SimpleNamespace(me=None, download_any=download_any)
    monkeypatch.setattr(whatsapp, "NewClient", lambda _: client)

    async def transcribe(loader, mime_type, **_kwargs):
        assert mime_type == "audio/ogg; codecs=opus"
        return "ملخص الريكورد" if await loader() == b"voice" else ""

    monkeypatch.setattr(media_service, "transcribe_audio_source", transcribe)

    async def scenario():
        first_platform = whatsapp.WhatsAppPlatform("test-restart")
        await first_platform.ingest_event_message(_voice_event("AC0E259BB3D0D971", "/voice-1"))
        await first_platform.ingest_event_message(_photo_event("ACPHOTO1", "/photo-1"))
        await first_platform._media_downloads.close()

        # Simulate a bot restart (empty in-memory caches, same persistent SQLite store).
        restarted_platform = whatsapp.WhatsAppPlatform("test-restart")
        try:
            trigger = await restarted_platform.ingest_event_message(
                _text_event("ACB5FD335F08E753", "لخصلي الريكورد اللي فوق")
            )
            transcript = await transcribe_chat_audio(restarted_platform, trigger, "AC0E259BB3D0D971")
            images = await media_service.load_chat_images(restarted_platform, trigger, "ACPHOTO1")
            return transcript, images
        finally:
            await restarted_platform._media_downloads.close()

    transcript, images = asyncio.run(scenario())
    assert "ملخص الريكورد" in transcript
    assert len(images) == 1 and images[0]["bytes"] == b"imgbin"


@pytest.mark.integration
def test_whatsapp_quoted_voice_note_remains_transcribable_in_followup(monkeypatch) -> None:
    def _quoted_voice_reply(msg_id: str, quoted_id: str, direct_path: str) -> MessageEvent:
        event = MessageEvent()
        event.Info.ID = msg_id
        event.Info.Timestamp = 1_798_000_030
        event.Info.MessageSource.Chat.User = "120363408334284615"
        event.Info.MessageSource.Chat.Server = "g.us"
        event.Info.MessageSource.IsGroup = True
        event.Info.MessageSource.Sender.User = "201222222222"
        event.Info.MessageSource.Sender.Server = "s.whatsapp.net"
        event.Message.extendedTextMessage.text = "وده"
        ctx = event.Message.extendedTextMessage.contextInfo
        ctx.stanzaID = quoted_id
        ctx.participant = "201111111111@s.whatsapp.net"
        audio = ctx.quotedMessage.audioMessage
        audio.PTT = True
        audio.mimetype = "audio/ogg; codecs=opus"
        audio.directPath = direct_path
        audio.fileLength = 5
        return event

    def _followup_event(msg_id: str, text: str) -> MessageEvent:
        event = MessageEvent()
        event.Info.ID = msg_id
        event.Info.Timestamp = 1_798_000_040
        event.Info.MessageSource.Chat.User = "120363408334284615"
        event.Info.MessageSource.Chat.Server = "g.us"
        event.Info.MessageSource.IsGroup = True
        event.Info.MessageSource.Sender.User = "201222222222"
        event.Info.MessageSource.Sender.Server = "s.whatsapp.net"
        event.Message.conversation = text
        return event

    def download_any(message):
        return b"voice2" if message.audioMessage.directPath == "/voice-2" else b""

    client = SimpleNamespace(me=None, download_any=download_any)
    monkeypatch.setattr(whatsapp, "NewClient", lambda _: client)

    async def transcribe(loader, mime_type, **_kwargs):
        assert mime_type == "audio/ogg; codecs=opus"
        return "تفاصيل الريكورد التاني" if await loader() == b"voice2" else ""

    monkeypatch.setattr(media_service, "transcribe_audio_source", transcribe)

    async def scenario():
        platform = whatsapp.WhatsAppPlatform("test-quote-cache")
        try:
            # First message quotes an uncached voice note (e.g., from before restart).
            await platform.ingest_event_message(
                _quoted_voice_reply("AC828B45", "AC6E9E2E631A9B1A", "/voice-2")
            )
            # Follow-up message asks about that same voice note by ID without quoting it.
            followup = await platform.ingest_event_message(
                _followup_event("AC81D58F", "طب والريكورد التاني؟")
            )
            return await transcribe_chat_audio(platform, followup, "AC6E9E2E631A9B1A")
        finally:
            await platform._media_downloads.close()

    result = asyncio.run(scenario())
    assert "تفاصيل الريكورد التاني" in result


@pytest.mark.integration
def test_history_sync_voice_note_survives_cross_chat_cache_eviction(monkeypatch, override_settings) -> None:
    override_settings(whatsapp, "runtime", platform_message_cache_size=2)
    voice_msg = WaMessage()
    audio = voice_msg.audioMessage
    audio.PTT = True
    audio.mimetype = "audio/ogg; codecs=opus"
    audio.directPath = "/evicted-sync-voice"
    audio.fileLength = 5

    text_msg = WaMessage()
    text_msg.conversation = "chatter in another group"

    def download_any(message):
        return b"voice" if message.audioMessage.directPath == "/evicted-sync-voice" else b""

    client = SimpleNamespace(me=None, download_any=download_any)
    monkeypatch.setattr(whatsapp, "NewClient", lambda _: client)
    platform = whatsapp.WhatsAppPlatform("test-eviction")

    sync_event = SimpleNamespace(
        Data=SimpleNamespace(
            phoneNumberToLidMappings=[],
            pushnames=[],
            conversations=[
                SimpleNamespace(
                    ID="120363000111@g.us",
                    name="Group A",
                    messages=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                key=SimpleNamespace(
                                    remoteJID="120363000111@g.us",
                                    fromMe=False,
                                    ID="SYNC-VOICE-A",
                                    participant="201111111111@s.whatsapp.net",
                                ),
                                participant="",
                                pushName="Ahmed",
                                messageTimestamp=1_798_000_010,
                                message=voice_msg,
                            )
                        )
                    ],
                ),
                SimpleNamespace(
                    ID="120363000222@g.us",
                    name="Busy Group B",
                    messages=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                key=SimpleNamespace(
                                    remoteJID="120363000222@g.us",
                                    fromMe=False,
                                    ID=f"CHATTER-{i}",
                                    participant="201333333333@s.whatsapp.net",
                                ),
                                participant="",
                                pushName="Busy",
                                messageTimestamp=1_798_000_020 + i,
                                message=text_msg,
                            )
                        )
                        for i in range(4)
                    ],
                ),
            ],
        )
    )
    platform.ingest_history_sync(sync_event)
    assert platform._get_cached_unified_message("120363000111@g.us", "SYNC-VOICE-A") is None

    async def transcribe(loader, mime_type, **_kwargs):
        assert mime_type == audio.mimetype
        return "صوت محفوظ" if await loader() == b"voice" else ""

    monkeypatch.setattr(media_service, "transcribe_audio_source", transcribe)

    async def scenario():
        try:
            restored = await platform.get_message("120363000111@g.us", "SYNC-VOICE-A")
            assert restored is not None
            return await transcribe_chat_audio(platform, restored)
        finally:
            await platform._media_downloads.close()

    assert "صوت محفوظ" in asyncio.run(scenario())


@pytest.mark.integration
def test_whatsapp_send_message_with_target_reports_none_when_quote_missing(monkeypatch) -> None:
    response = SimpleNamespace(ID="SENT-1", Timestamp=1_798_000_050, Message=WaMessage())
    client = SimpleNamespace(me=None, send_message=lambda _jid, _payload: response)
    monkeypatch.setattr(whatsapp, "NewClient", lambda _: client)
    platform = whatsapp.WhatsAppPlatform("test-send-target")

    async def scenario():
        try:
            return await platform.send_message_with_target("120363000111@g.us", "hello", "MISSING-ID")
        finally:
            await platform._media_downloads.close()

    assert asyncio.run(scenario()) == ("SENT-1", None)
