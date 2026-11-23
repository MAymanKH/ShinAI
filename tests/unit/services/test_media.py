import asyncio
from unittest.mock import AsyncMock

from shin_ai.platforms.models import UnifiedChat, UnifiedMedia, UnifiedMessage, UnifiedUser
from shin_ai.services import media as media_module
from shin_ai.services.media import extract_prompt, load_chat_images, transcribe_chat_audio


def _message(message_id: int, **kwargs) -> UnifiedMessage:
    return UnifiedMessage(
        platform="telegram",
        id=message_id,
        chat=UnifiedChat(id=1, title="chat", type="GROUP"),
        from_user=UnifiedUser(id=2, username="user", first_name="User", is_self=False),
        **kwargs,
    )


class _Platform:
    platform_name = "telegram"
    coordination_scope = "telegram:test"
    uses_integer_message_ids = True

    def __init__(self):
        self.get_message = AsyncMock(return_value=None)
        self.download_media = AsyncMock(side_effect=lambda media: f"content-{media.id}".encode())


def test_extract_prompt_uses_text_then_media_placeholder() -> None:
    assert extract_prompt(_message(1, text="hello")) == "hello"
    assert extract_prompt(_message(2, photo=UnifiedMedia(type="PHOTO", id="photo"))) == "[User sent a photo]"
    assert (
        extract_prompt(_message(3, voice=UnifiedMedia(type="VOICE", id="voice")))
        == "[User sent a voice message]"
    )


def test_image_loader_uses_explicit_id_in_current_chat() -> None:
    platform = _Platform()
    target = _message(1, photo=UnifiedMedia(type="PHOTO", id="photo", mime_type="image/png"))
    platform.get_message.return_value = target

    media = asyncio.run(load_chat_images(platform, _message(2), "1"))

    platform.get_message.assert_awaited_once_with(1, 1)
    platform.download_media.assert_awaited_once_with(target.photo)
    assert media[0]["bytes"] == b"content-photo"
    assert media[0]["mime_type"] == "image/png"
    assert media[0]["position"] == "Message ID 1"


def test_audio_tool_resolves_reply_and_transcribes_inside_whisper_slot(monkeypatch) -> None:
    platform = _Platform()
    voice = UnifiedMedia(type="VOICE", id="voice", mime_type="audio/ogg")
    platform.get_message.return_value = _message(1, voice=voice)

    async def transcriber(loader, mime_type: str) -> str:
        assert mime_type == "audio/ogg"
        platform.download_media.assert_not_awaited()
        assert await loader() == b"content-voice"
        return "heard words"

    monkeypatch.setattr(media_module, "transcribe_audio_source", transcriber)
    result = asyncio.run(transcribe_chat_audio(platform, _message(2, reply_to_message_id=1)))

    assert "heard words" in result
    platform.get_message.assert_awaited_once_with(1, 1)


def test_image_loader_enforces_item_and_total_byte_limits(override_settings) -> None:
    first = _message(1, photo=UnifiedMedia(type="PHOTO", id="first"))
    second = _message(2, photo=UnifiedMedia(type="PHOTO", id="second"), reply_to_message=first)
    current = _message(3, photo=UnifiedMedia(type="PHOTO", id="oversized"), reply_to_message=second)
    platform = _Platform()
    platform.download_media.side_effect = [b"x" * 6, b"y" * 4, b"z" * 4]

    override_settings(
        media_module,
        "runtime",
        media_max_file_bytes=5,
        media_max_total_bytes=6,
        media_max_items=5,
    )

    images = asyncio.run(load_chat_images(platform, current))
    assert [entry["bytes"] for entry in images] == [b"y" * 4]

    platform.download_media.reset_mock(side_effect=True)
    platform.download_media.side_effect = [b"x" * 6, b"y" * 4]
    override_settings(
        media_module, "runtime", media_max_file_bytes=5, media_max_total_bytes=6, media_max_items=1
    )
    assert len(asyncio.run(load_chat_images(platform, current))) == 1
    assert platform.download_media.await_count == 2
