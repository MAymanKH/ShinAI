import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

from shin_ai.core.chat_tools import dispatch_tool
from shin_ai.platforms.models import UnifiedChat, UnifiedMedia, UnifiedMessage, UnifiedUser
from shin_ai.services import media as media_module
from shin_ai.services.media import extract_prompt, load_chat_images, transcribe_chat_audio
from shin_ai.utils import context_manager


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
        self.get_recent_media_before = AsyncMock(return_value=[])
        self.download_media = AsyncMock(
            side_effect=lambda media, *, max_bytes: f"content-{media.id}".encode()
        )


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
    platform.download_media.assert_awaited_once_with(
        target.photo, max_bytes=media_module.get_settings().runtime.media_max_file_bytes
    )
    assert media[0]["bytes"] == b"content-photo"
    assert media[0]["mime_type"] == "image/png"
    assert media[0]["position"] == "Message ID 1"


def test_image_loader_finds_photo_behind_a_selected_text_reply() -> None:
    platform = _Platform()
    photo = _message(1, photo=UnifiedMedia(type="PHOTO", id="photo"))
    middle = _message(2, text="Here's the screenshot", reply_to_message_id=1)
    trigger = _message(3, text="Which option should I use?", reply_to_message=middle)
    platform.get_message.side_effect = lambda chat_id, message_id: {1: photo, 2: middle}[message_id]

    images = asyncio.run(load_chat_images(platform, trigger, "2"))

    assert [image["position"] for image in images] == ["Message ID 1"]
    platform.download_media.assert_awaited_once()


def test_image_loader_uses_attachment_from_inline_quote_without_platform_fetch() -> None:
    platform = _Platform()
    sticker = _message(1, sticker=UnifiedMedia("STICKER", "sticker"))
    trigger = _message(2, reply_to_message=sticker)

    images = asyncio.run(load_chat_images(platform, trigger, "1"))

    assert [image["bytes"] for image in images] == [b"content-sticker"]
    platform.get_message.assert_not_awaited()


def test_telegram_finds_photo_when_only_trigger_is_buffered(monkeypatch) -> None:
    from shin_ai.platforms.telegram import TelegramPlatform

    context_manager.reset_context_buffer()
    trigger = _message(100, text="Read the photo")
    trigger.chat.type = "SUPERGROUP"
    photo = _message(97, photo=UnifiedMedia("PHOTO", "photo"))
    photo.chat.type = "SUPERGROUP"
    foreign_photo = _message(99, photo=UnifiedMedia("PHOTO", "other"))
    foreign_photo.chat.id = 2
    empty = SimpleNamespace(chat=None)
    client = SimpleNamespace(get_messages=AsyncMock(return_value=[foreign_photo, empty, photo]))
    platform = TelegramPlatform(client)
    monkeypatch.setattr(platform, "to_unified_message", lambda message: message)
    download = AsyncMock(return_value=b"photo contents")
    monkeypatch.setattr(platform, "download_media", download)
    context_manager.add_message_to_context(trigger, coordination_scope=platform.coordination_scope)

    images = asyncio.run(load_chat_images(platform, trigger))

    client.get_messages.assert_awaited_once_with(1, list(range(99, 69, -1)), replies=0)
    assert [image["position"] for image in images] == ["Message ID 97"]
    assert download.await_args.args == (photo.photo,)


def test_trigger_message_id_still_falls_back_to_recent_album_and_image_documents(monkeypatch) -> None:
    from shin_ai.platforms.telegram import TelegramPlatform

    context_manager.reset_context_buffer()
    trigger = _message(105, text="Read the photos")
    trigger.chat.type = "GROUP"
    older = _message(90, photo=UnifiedMedia("PHOTO", "old"), media_group_id="album-old")
    older.chat.type = "GROUP"
    pic1 = _message(101, photo=UnifiedMedia("PHOTO", "p1"), media_group_id="album-1")
    pic1.chat.type = "GROUP"
    pic2 = _message(102, photo=UnifiedMedia("PHOTO", "p2"), media_group_id="album-1")
    pic2.chat.type = "GROUP"
    pic3 = _message(
        103,
        document=UnifiedMedia("DOCUMENT", "doc-img", mime_type="image/png", size_bytes=1024),
        media_group_id="album-1",
    )
    pic3.chat.type = "GROUP"

    client = SimpleNamespace(get_messages=AsyncMock(return_value=[older, pic1, pic2, pic3]))
    platform = TelegramPlatform(client)
    monkeypatch.setattr(platform, "to_unified_message", lambda message: message)
    monkeypatch.setattr(
        platform, "download_media", AsyncMock(side_effect=lambda m, **_: f"bytes-{m.id}".encode())
    )

    # Passing the trigger message's own ID ("105") falls back to the recent album (chronological order).
    images = asyncio.run(load_chat_images(platform, trigger, message_id="105"))
    assert [image["position"] for image in images] == [
        "Message ID 101",
        "Message ID 102",
        "Message ID 103",
    ]
    assert [image["bytes"] for image in images] == [b"bytes-p1", b"bytes-p2", b"bytes-doc-img"]
    assert images[2]["mime_type"] == "image/png"


def test_telegram_interaction_history_preserves_anonymous_sender_and_image_docs(monkeypatch) -> None:
    from shin_ai.core import interaction_history, transcript
    from shin_ai.platforms.telegram import TelegramPlatform

    context_manager.reset_context_buffer()
    raw_anon_photo = SimpleNamespace(
        id=98,
        chat=SimpleNamespace(id=1, title="Test Group", type="ChatType.SUPERGROUP"),
        from_user=None,
        sender_chat=SimpleNamespace(id=-1001, username="testgroup", title="Test Group"),
        text=None,
        caption=None,
        date=None,
        mentioned=False,
        reply_to_message_id=None,
        reply_to_message=None,
        photo=None,
        sticker=None,
        video=None,
        animation=None,
        voice=None,
        audio=None,
        document=SimpleNamespace(file_id="doc-1", mime_type="image/png", file_size=512),
        media_group_id="grp-9",
        entities=None,
        caption_entities=None,
    )
    client = SimpleNamespace(get_messages=AsyncMock(return_value=[raw_anon_photo]))
    platform = TelegramPlatform(client)
    trigger = _message(100, text="Read the photo above")
    trigger.chat.type = "SUPERGROUP"
    context_manager.add_message_to_context(trigger, coordination_scope=platform.coordination_scope)

    history = asyncio.run(interaction_history.acquire_interaction_history(platform, trigger))
    rendered = transcript.render_conversation_transcript(
        history.entries, interaction_history.build_trigger_entry(trigger)
    )
    assert "#98 Test Group [u:-1001] [photo]" in rendered.rendered
    assert client.get_messages.await_count == 1
    assert "98" in history.messages_by_id
    assert history.messages_by_id["98"].from_user.is_anonymous is True


def test_find_and_open_attachments_outside_the_prompt_history_without_refetch(monkeypatch) -> None:
    from shin_ai.core import transcript
    from shin_ai.core.request_context import InteractionHistory, set_interaction_history

    context_manager.reset_context_buffer()
    platform = _Platform()
    photo = _message(1, photo=UnifiedMedia("PHOTO", "photo"))
    voice = _message(2, voice=UnifiedMedia("VOICE", "voice"))
    recent = _message(3, sticker=UnifiedMedia("STICKER", "sticker", emoji="👍"))
    unrelated = _message(4, photo=UnifiedMedia("PHOTO", "other"))
    unrelated.chat.id = 99
    trigger = _message(5, text="What was in the earlier photo and voice message?")
    for message in (photo, voice, recent, unrelated):
        context_manager.add_message_to_context(message, coordination_scope=platform.coordination_scope)

    scoped = context_manager.buffered_chat_messages(
        "telegram", trigger.chat.id, coordination_scope=platform.coordination_scope
    )
    rendered = transcript.render_conversation_transcript(
        scoped,
        context_manager.build_message_entry(trigger),
        max_recent_messages=2,
    )
    assert "#3 " in rendered.rendered and "[sticker 👍]" in rendered.rendered
    assert "#1 " not in rendered.rendered and "#2 " not in rendered.rendered

    # Bind InteractionHistory with messages_by_id: tools must share it with ZERO get_message / refetch calls.
    set_interaction_history(
        InteractionHistory(
            platform="telegram",
            chat_id=str(trigger.chat.id),
            coordination_scope=platform.coordination_scope,
            thread_id=None,
            entries=scoped,
            messages_by_id={"1": photo, "2": voice, "3": recent, "5": trigger},
        )
    )
    analyzer = AsyncMock(return_value="image description")
    transcriber = AsyncMock(return_value="voice transcript")
    monkeypatch.setattr(media_module, "transcribe_audio_source", transcriber)

    async def scenario():
        context = (platform, trigger)
        for kind, expected_id in (("photo", "1"), ("voice", "2"), ("sticker", "3")):
            result, _ = await dispatch_tool("test", "search_chat_history", {"media_type": kind}, context)
            matches = json.loads(result)["matches"]
            assert [match["message_id"] for match in matches] == [expected_id]
            assert matches[0]["media_types"][0].split()[0] == kind
        platform.download_media.assert_not_awaited()

        for message_id in ("3", "1"):
            result, _ = await dispatch_tool(
                "test",
                "ask_gemini_about_image",
                {"message_id": message_id, "question": "What does this show?"},
                context,
                analyze_image=analyzer,
            )
            assert result == "image description"
            assert analyzer.await_args.args[1][0]["position"] == f"Message ID {message_id}"
        result, _ = await dispatch_tool("test", "transcribe_audio", {"message_id": "2"}, context)
        assert "voice transcript" in result
        platform.get_message.assert_not_awaited()
        platform.get_recent_media_before.assert_not_awaited()

    asyncio.run(scenario())


def test_audio_tool_resolves_reply_and_transcribes_inside_whisper_slot(monkeypatch) -> None:
    adapter = _Platform()
    voice = UnifiedMedia(type="VOICE", id="voice", mime_type="audio/ogg")
    adapter.get_message.return_value = _message(1, voice=voice)

    async def transcriber(loader, mime_type: str, *, platform=None, chat_id=None) -> str:
        assert mime_type == "audio/ogg"
        assert platform == "telegram"
        assert chat_id == 1
        adapter.download_media.assert_not_awaited()
        assert await loader() == b"content-voice"
        return "heard words"

    monkeypatch.setattr(media_module, "transcribe_audio_source", transcriber)
    result = asyncio.run(transcribe_chat_audio(adapter, _message(2, reply_to_message_id=1)))

    assert "heard words" in result
    adapter.get_message.assert_awaited_once_with(1, 1)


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


def test_captioned_photo_exposes_attachment_without_loading_bytes():
    msg = _message(1, caption="What do you think?", photo=UnifiedMedia("PHOTO", "photo"))
    prompt = extract_prompt(msg)
    assert "What do you think?" in prompt
    assert "[User sent a photo]" in prompt


def test_transcribing_explicit_text_reply_follows_audio_chain(monkeypatch):
    platform = _Platform()
    audio = _message(3, voice=UnifiedMedia("VOICE", "voice"))
    platform.get_message.return_value = _message(2, text="listen", reply_to_message=audio)
    monkeypatch.setattr(media_module, "transcribe_audio_source", AsyncMock(return_value="transcript"))
    assert "transcript" in asyncio.run(transcribe_chat_audio(platform, _message(1), "2"))
    platform.get_message.assert_awaited_once_with(1, 2)


def test_whatsapp_advertised_oversize_photo_never_reaches_native_downloader():
    from neonize.proto.waE2E.WAWebProtobufsE2E_pb2 import ImageMessage, Message

    from shin_ai.platforms.whatsapp import WhatsAppPlatform
    from shin_ai.platforms.whatsapp_message import apply_media

    message = _message(1)
    apply_media(message, Message(imageMessage=ImageMessage(fileLength=1_000_000_000)))
    assert message.photo.size_bytes == 1_000_000_000

    platform = WhatsAppPlatform.__new__(WhatsAppPlatform)
    platform._run_sync = AsyncMock()
    assert asyncio.run(platform.download_media(message.photo, max_bytes=10_000_000)) == b""
    platform._run_sync.assert_not_awaited()


def test_telegram_stream_stops_on_first_chunk_beyond_limit():
    from types import SimpleNamespace

    from shin_ai.platforms.telegram import TelegramPlatform

    chunks_read = []
    stream_closed = []

    async def stream_media(_handle, *, limit):
        assert limit == 1
        try:
            for chunk in (b"abc", b"def", b"never read"):
                chunks_read.append(chunk)
                yield chunk
        finally:
            stream_closed.append(True)

    platform = TelegramPlatform(SimpleNamespace(stream_media=stream_media))
    media = UnifiedMedia("PHOTO", "photo", native_obj=object())
    assert asyncio.run(platform.download_media(media, max_bytes=4)) == b""
    assert chunks_read == [b"abc", b"def"]
    assert stream_closed == [True]


def test_download_timeout_cancels_stream(monkeypatch, override_settings):
    platform = _Platform()
    cancelled = []

    async def download(_media, *, max_bytes):
        try:
            await asyncio.Future()
        finally:
            cancelled.append(True)

    monkeypatch.setattr(platform, "download_media", download)
    override_settings(media_module, "runtime", media_download_timeout_seconds=0.01)
    msg = _message(1, photo=UnifiedMedia("PHOTO", "photo"))
    assert asyncio.run(load_chat_images(platform, msg)) == []
    assert cancelled == [True]


def test_discord_stream_stops_after_capped_chunks(monkeypatch):
    import discord
    import httpx

    from shin_ai.platforms.discord import DiscordPlatform

    chunks_read = []

    class AttachmentStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for index in range(3):
                chunks_read.append(index)
                yield b"x" * (64 * 1024)

    def serve(request):
        assert request.headers["Accept-Encoding"] == "identity"
        return httpx.Response(200, stream=AttachmentStream())

    client = httpx.AsyncClient(transport=httpx.MockTransport(serve))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **_: client)
    attachment = discord.Attachment.__new__(discord.Attachment)
    attachment.size = 4
    attachment.url = "https://cdn.discordapp.com/attachments/test"
    media = UnifiedMedia("PHOTO", "photo", native_obj=attachment)

    platform = DiscordPlatform.__new__(DiscordPlatform)
    assert asyncio.run(platform.download_media(media, max_bytes=64 * 1024)) == b""
    assert chunks_read == [0, 1]


def test_discord_static_sticker_reaches_the_image_loader(monkeypatch):
    from datetime import UTC, datetime
    from types import SimpleNamespace

    import discord
    import httpx

    from shin_ai.platforms.discord import DiscordPlatform

    sticker = discord.StickerItem(
        state=None, data={"id": "5", "name": "wave", "format_type": discord.StickerFormatType.png.value}
    )
    platform = DiscordPlatform.__new__(DiscordPlatform)
    platform.token = "test-token"
    platform.client = SimpleNamespace(user=None)
    msg = platform.to_unified_message(
        SimpleNamespace(
            id=10,
            channel=SimpleNamespace(id=1, name="group"),
            author=SimpleNamespace(id=2, name="alice", display_name="Alice"),
            content="",
            created_at=datetime.now(UTC),
            mentions=[],
            reference=None,
            attachments=[],
            stickers=[sticker],
        )
    )

    class StickerStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"image bytes"

    def serve(request):
        assert str(request.url) == sticker.url
        return httpx.Response(200, stream=StickerStream())

    transport = httpx.MockTransport(serve)
    client = httpx.AsyncClient(transport=transport)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **_: client)

    images = asyncio.run(load_chat_images(platform, msg, str(msg.id)))

    assert images[0]["bytes"] == b"image bytes"
    assert images[0]["media_type"] == "sticker"
    assert images[0]["mime_type"] == "image/png"


def test_multiple_audio_and_image_calls_in_one_interaction(monkeypatch):
    platform = _Platform()
    context = (platform, _message(10))
    platform.get_message.side_effect = lambda _, key: _message(
        key, voice=UnifiedMedia("VOICE", str(key)), photo=UnifiedMedia("PHOTO", str(key))
    )
    analyzer = AsyncMock(return_value="image")
    transcriber = AsyncMock(return_value="transcript")
    monkeypatch.setattr(media_module, "transcribe_audio_source", transcriber)

    async def scenario():
        for key in ("1", "2", "3", "4"):
            result, _ = await dispatch_tool("test", "transcribe_audio", {"message_id": key}, context)
            assert "transcript" in result
            result, _ = await dispatch_tool(
                "test",
                "ask_gemini_about_image",
                {"message_id": key, "question": "what?"},
                context,
                analyze_image=analyzer,
            )
            assert result == "image"

    asyncio.run(scenario())
    assert transcriber.await_count == analyzer.await_count == 4


def test_unsupported_image_does_not_select_an_unrelated_photo():
    platform = _Platform()
    msg = _message(1, photo=UnifiedMedia("PHOTO", "gif", mime_type="image/gif"))
    analyzer = AsyncMock()
    result, _ = asyncio.run(
        dispatch_tool(
            "test",
            "ask_gemini_about_image",
            {"question": "what?"},
            (platform, msg),
            analyze_image=analyzer,
            image_budget=media_module.ImageBudget(inline_only=True),
        )
    )
    assert "Unsupported image format" in result
    platform.download_media.assert_not_awaited()
    platform.get_recent_media_before.assert_not_awaited()
    analyzer.assert_not_awaited()


def test_image_download_uses_only_remaining_conversation_bytes(override_settings):
    override_settings(media_module, "runtime", media_max_file_bytes=5, media_max_total_bytes=6)
    budget = media_module.ImageBudget()
    platform = _Platform()
    platform.download_media.side_effect = [b"12345", b"ab", b"a"]
    msg = _message(1, photo=UnifiedMedia("PHOTO", "pic"))
    analyzer = AsyncMock(return_value="attached")

    async def ask():
        return await dispatch_tool(
            "test",
            "ask_gemini_about_image",
            {"question": "what?"},
            (platform, msg),
            analyze_image=analyzer,
            image_budget=budget,
        )

    async def scenario():
        assert await ask() == ("attached", None)
        assert await ask() == ("No downloadable image found in this chat.", None)
        assert await ask() == ("attached", None)

    asyncio.run(scenario())
    assert [call.kwargs["max_bytes"] for call in platform.download_media.await_args_list] == [5, 1, 1]
    assert budget.retained_bytes == 6
