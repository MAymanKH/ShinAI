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
