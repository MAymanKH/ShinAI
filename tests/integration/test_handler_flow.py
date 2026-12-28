import asyncio
from unittest.mock import AsyncMock

import pytest

from shin_ai.core import handler
from shin_ai.core.action_executor import ActionExecutionResult
from shin_ai.platforms.models import UnifiedChat, UnifiedMessage, UnifiedUser


class _Platform:
    platform_name = "telegram"
    coordination_scope = "telegram:test"
    persists_chat_history = True
    uses_integer_message_ids = True

    async def fetch_interaction_history(self, _message, *, limit: int = 100):
        _ = limit
        return None


@pytest.mark.integration
@pytest.mark.parametrize(
    ("trigger", "should_notify"),
    [
        ("private", True),
        ("mention", True),
        ("reply", False),
        ("speculative", False),
        ("private_reply", False),
        ("mention_reply", False),
        ("mention_speculative", False),
        ("random", False),
        ("keyword", False),
        ("keyword_caption", False),
        ("private_keyword", False),
    ],
)
def test_exhausted_attempts_send_bilingual_notice(monkeypatch, trigger, should_notify):
    msg = _message()
    if trigger.startswith("private"):
        msg.chat.type = "PRIVATE"
    if trigger.startswith("mention"):
        msg.mentioned = True
    if trigger.endswith("reply"):
        msg.reply_to_message = _message()
        msg.reply_to_message.from_user.is_self = True
    if trigger.endswith("speculative"):
        msg.is_speculative_reply = True
    if "keyword" in trigger:
        msg.text = "يالبوت"
        if trigger == "keyword_caption":
            msg.text = None
            msg.caption = "يالبوت"

    provider = AsyncMock(return_value=(None, []))
    send = AsyncMock(return_value=[])
    stop = AsyncMock()
    memory = AsyncMock()
    monkeypatch.setattr(handler, "call_ai_provider", provider)
    monkeypatch.setattr(handler, "execute_text_messages", send)
    monkeypatch.setattr(handler, "start_typing", AsyncMock(return_value="session"))
    monkeypatch.setattr(handler, "stop_typing", stop)
    monkeypatch.setattr(handler, "save_interaction_memory", memory)

    asyncio.run(
        handler._execute_frozen_message(
            platform=_Platform(),
            msg=msg,
            prompt="hello",
            conversation="",
            context_block="",
        )
    )

    provider.assert_awaited_once()
    stop.assert_awaited_once_with("session")
    memory.assert_not_awaited()
    if should_notify:
        send.assert_awaited_once()
        assert send.call_args.kwargs["default_reply_to_id"] == msg.id
        messages = send.call_args.kwargs["messages"]
        assert len(messages) == 1
        arabic, english = messages[0].split("\n\n")
        assert arabic.startswith("وصلنا لحد الاستخدام المتاح")
        assert english.startswith("We’ve reached the usage limit")
        assert arabic.endswith("https://ko-fi.com/MAymanKH")
        assert english.endswith("https://ko-fi.com/MAymanKH")
    else:
        send.assert_not_awaited()


def _message() -> UnifiedMessage:
    return UnifiedMessage(
        platform="telegram",
        id=10,
        chat=UnifiedChat(id=20, title="Test", type="GROUP"),
        from_user=UnifiedUser(
            id=30,
            username="user",
            first_name="User",
            is_self=False,
        ),
        text="hello",
    )


@pytest.mark.integration
def test_visible_response_stops_typing_before_memory_persistence(monkeypatch) -> None:
    async def scenario() -> None:
        events: list[str] = []
        session = object()

        async def start_typing(*_args, **_kwargs):
            events.append("typing:start")
            return session

        async def stop_typing(received) -> None:
            assert received is session
            events.append("typing:stop")

        async def call_provider(**_kwargs):
            return "first---second", []

        async def execute_actions(**_kwargs):
            return ActionExecutionResult(errors=[], completed_actions=[])

        async def execute_messages(**_kwargs):
            events.append("response:sent")
            return ["first", "second"]

        async def save_memory(**kwargs) -> None:
            assert kwargs["messages"] == ["first", "second"]
            events.append("memory:saved")

        monkeypatch.setattr(handler, "is_trivial_message", lambda _msg: False)
        monkeypatch.setattr(handler, "start_typing", start_typing)
        monkeypatch.setattr(handler, "stop_typing", stop_typing)
        monkeypatch.setattr(handler, "call_ai_provider", call_provider)
        monkeypatch.setattr(handler, "execute_pending_actions", execute_actions)
        monkeypatch.setattr(handler, "execute_text_messages", execute_messages)
        monkeypatch.setattr(handler, "save_interaction_memory", save_memory)

        await handler._execute_frozen_message(
            platform=_Platform(),
            msg=_message(),
            prompt="hello",
            conversation="",
            context_block="",
        )

        assert events == [
            "typing:start",
            "response:sent",
            "typing:stop",
            "memory:saved",
        ]

    asyncio.run(scenario())


@pytest.mark.integration
def test_handler_strips_leaked_reply_and_sticker_syntax_before_sending(monkeypatch) -> None:
    file_id = "CAACAgQAAx0CbyuUsQACEfxpYq9-VgxIiVV8x2HsX7zRsAkFSAACAxMAAohdWVByi_sDAR-Qgh4E"
    raw_answer = f"[REPLY_\nTO:1202542] صباح الفل يا سيدي\n---\n[REPLY_TO:1202542] [sticker {file_id}]"
    sent_payloads: list[list] = []

    async def call_provider(**_kwargs):
        return raw_answer, []

    async def execute_actions(**_kwargs):
        return ActionExecutionResult(errors=[], completed_actions=[])

    async def execute_messages(*, messages, **_kwargs):
        sent_payloads.append(messages)
        return [text for text, _ in messages]

    monkeypatch.setattr(handler, "call_ai_provider", call_provider)
    monkeypatch.setattr(handler, "execute_pending_actions", execute_actions)
    monkeypatch.setattr(handler, "execute_text_messages", execute_messages)
    monkeypatch.setattr(handler, "start_typing", AsyncMock(return_value="session"))
    monkeypatch.setattr(handler, "stop_typing", AsyncMock())
    monkeypatch.setattr(handler, "save_interaction_memory", AsyncMock())

    outcome = asyncio.run(
        handler._execute_frozen_message(
            platform=_Platform(),
            msg=_message(),
            prompt="منصبح اه",
            conversation="",
            context_block="",
        )
    )

    assert outcome == ("delivered", None)
    assert sent_payloads == [[("صباح الفل يا سيدي", "1202542")]]


@pytest.mark.integration
def test_provider_failure_still_stops_typing(monkeypatch) -> None:
    async def scenario() -> None:
        events: list[str] = []
        session = object()

        async def start_typing(*_args, **_kwargs):
            events.append("typing:start")
            return session

        async def stop_typing(received) -> None:
            assert received is session
            events.append("typing:stop")

        async def call_provider(**_kwargs):
            raise RuntimeError("provider failed")

        monkeypatch.setattr(handler, "is_trivial_message", lambda _msg: False)
        monkeypatch.setattr(handler, "start_typing", start_typing)
        monkeypatch.setattr(handler, "stop_typing", stop_typing)
        monkeypatch.setattr(handler, "call_ai_provider", call_provider)

        with pytest.raises(RuntimeError, match="provider failed"):
            await handler._execute_frozen_message(
                platform=_Platform(),
                msg=_message(),
                prompt="hello",
                conversation="",
                context_block="",
            )

        assert events == ["typing:start", "typing:stop"]

    asyncio.run(scenario())


@pytest.mark.integration
@pytest.mark.parametrize("media", ["photo", "sticker"])
def test_admitted_media_message_reaches_provider_without_a_download(monkeypatch, media):
    from shin_ai.platforms.models import UnifiedMedia

    class Platform(_Platform):
        download_media = AsyncMock()
        get_message = AsyncMock()

    msg = _message()
    msg.text = None
    setattr(msg, media, UnifiedMedia(type=media.upper(), id=media))
    msg.reply_to_message_id = 8
    msg.replies_to_bot = True
    platform = Platform()
    provider = AsyncMock(return_value=("[SKIP]", []))
    for fn in ("check_rate_limit_shared", "check_group_rate_limit_shared", "_passes_speculative_preflight"):
        monkeypatch.setattr(handler, fn, AsyncMock(return_value=True))
    monkeypatch.setattr(
        handler,
        "_resolve_reply_chain_safe",
        AsyncMock(return_value=handler.ReplyChainResult([], {"8"}, 0)),
    )
    monkeypatch.setattr(handler, "call_ai_provider", provider)
    monkeypatch.setattr(handler, "start_typing", AsyncMock())
    monkeypatch.setattr(handler, "stop_typing", AsyncMock())

    monkeypatch.setattr(handler, "track_request", AsyncMock())
    trace = handler.RequestTrace("rid", platform.platform_name, str(msg.chat.id), str(msg.id))
    asyncio.run(handler._process_admitted_interaction(handler._AdmittedInteraction(platform, msg, trace)))

    prompt = provider.await_args.kwargs["prompt"]
    assert f"[{media}]" in prompt
    assert "↳ #8 (unavailable)" in prompt
    assert "Triggered by: #10" in prompt
    assert prompt.count("<conversation>") == prompt.count("</conversation>") == 1
    assert prompt.count("<context>") == prompt.count("</context>") == 1
    platform.download_media.assert_not_awaited()
    platform.get_message.assert_not_awaited()


@pytest.mark.integration
@pytest.mark.parametrize("text", ["@123 transcripe", "transcribe both", "لا الريكورد اللي تحته"])
def test_audio_requests_keep_model_wording_and_identify_the_quoted_note(monkeypatch, text):
    from shin_ai.core.interaction_history import build_trigger_entry
    from shin_ai.core.transcript import render_conversation_transcript
    from shin_ai.platforms.models import UnifiedMedia

    note = _message()
    note.id, note.text, note.reply_to_message_id = 9, None, 8
    note.voice = UnifiedMedia("VOICE", "recording")
    msg = _message()
    msg.mentioned, msg.text, msg.reply_to_message = True, text, note
    answer = "الصوت مش واضح"
    provider = AsyncMock(return_value=(answer, []))
    send = AsyncMock(return_value=[answer])
    monkeypatch.setattr(handler, "call_ai_provider", provider)
    monkeypatch.setattr(handler, "execute_text_messages", send)
    for name in ("start_typing", "stop_typing", "save_interaction_memory"):
        monkeypatch.setattr(handler, name, AsyncMock())

    note_entry = build_trigger_entry(note)
    trigger_entry = build_trigger_entry(msg)
    transcript = render_conversation_transcript([], trigger_entry, ancestors=[note_entry])
    context_block = handler._build_context_block(
        _Platform(), msg, ancestors=[note_entry], transcript=transcript
    )

    asyncio.run(
        handler._execute_frozen_message(
            platform=_Platform(),
            msg=msg,
            prompt=text,
            conversation=transcript.rendered,
            context_block=context_block,
            transcript_stats=transcript,
        )
    )
    provider.assert_awaited_once()
    prompt = provider.await_args.kwargs["prompt"]
    assert text in prompt and "↳ #9 User" in prompt and "[voice]" in prompt and "Triggered by: #10" in prompt
    assert send.await_args.kwargs["messages"] == [(answer, None)]
