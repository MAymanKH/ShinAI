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


@pytest.mark.integration
def test_random_interjection_while_chat_is_busy_is_skipped_without_duplicate_reply(monkeypatch) -> None:
    """Reproduce the 19:09:23 / 19:09:43 WhatsApp incident where a random interjection
    queued behind an active direct reply and immediately re-answered the same message."""
    from shin_ai.coordination.store import InMemoryCoordinationStore
    from shin_ai.core.interaction_scheduler import InteractionScheduler

    async def scenario() -> None:
        chat = UnifiedChat(id="120363408334284615@g.us", title="Homelab Electricans", type="GROUP")
        omar = UnifiedUser(
            id="255765470285892@lid", username="255765470285892", first_name="Omar", is_self=False
        )
        mohamed = UnifiedUser(
            id="167778770284796@lid", username="167778770284796", first_name="Mohamed", is_self=False
        )
        direct_msg = UnifiedMessage(
            platform="whatsapp",
            id="AC7DC92B13181BB9E07D0CBB7BC8DE7E",
            chat=chat,
            from_user=omar,
            text="انت عاوز تنزل علي لينكدان؟",
            mentioned=True,
            date=1_798_485_000.0,
        )
        random_msg = UnifiedMessage(
            platform="whatsapp",
            id="AC999999999999999999999999999999",
            chat=chat,
            from_user=mohamed,
            text="البوت بتاعك بيغش من البوت بتاعي @35953255178404",
            mentioned=False,
            date=1_798_485_020.0,
        )

        class _WhatsAppFake(_Platform):
            platform_name = "whatsapp"
            coordination_scope = "whatsapp:homelab-test"
            uses_integer_message_ids = False

        platform = _WhatsAppFake()
        first_started = asyncio.Event()
        release_first = asyncio.Event()
        provider_calls: list[str] = []
        sent_batches: list[list] = []
        tracked: list[tuple[str, str, str | None]] = []

        async def fake_provider(*, msg, **_kwargs):
            provider_calls.append(str(msg.id))
            if msg.id == direct_msg.id:
                first_started.set()
                await release_first.wait()
                return (
                    f"[REPLY_TO:{direct_msg.id}] لا يا عم انا بقول فكرة عاصم\n---\nمش بتاعتي اصلا",
                    [],
                )
            return (
                f"[REPLY_TO:{direct_msg.id}] لا انا بقول فكرة عاصم\n---\nمش بتاعتي اصلا",
                [],
            )

        async def fake_execute_text(*, messages, **_kwargs):
            sent_batches.append(list(messages))
            return [text for text, _ in messages]

        async def fake_track(trace, status, reason=None):
            tracked.append((trace.message_id, status, reason))

        scheduler = InteractionScheduler(
            handler._process_admitted_interaction,
            max_concurrent=4,
            max_pending=20,
            per_chat_limit=10,
            job_ttl_seconds=60.0,
            on_start=handler._on_interaction_start,
        )
        store = InMemoryCoordinationStore("test-dup-reply")
        monkeypatch.setattr(handler, "_interaction_scheduler", scheduler)
        monkeypatch.setattr(handler, "_shutting_down", False)
        monkeypatch.setattr(handler, "get_coordination_store", lambda: store)
        monkeypatch.setattr(handler, "track_request", fake_track)
        monkeypatch.setattr(handler, "check_rate_limit_shared", AsyncMock(return_value=True))
        monkeypatch.setattr(handler, "check_group_rate_limit_shared", AsyncMock(return_value=True))
        monkeypatch.setattr(handler, "call_ai_provider", fake_provider)
        monkeypatch.setattr(handler, "execute_text_messages", fake_execute_text)
        monkeypatch.setattr(handler, "start_typing", AsyncMock(return_value="session"))
        monkeypatch.setattr(handler, "stop_typing", AsyncMock())
        monkeypatch.setattr(handler, "_enqueue_interaction_memory_save", lambda **_kwargs: True)
        monkeypatch.setattr(handler.random, "uniform", lambda _a, _b: 0.0)

        try:
            await handler.process_message(platform, direct_msg)
            await asyncio.wait_for(first_started.wait(), timeout=2.0)

            # Random interjection arrives while the direct reply is still running.
            await handler.process_message(platform, random_msg)

            release_first.set()
            await asyncio.wait_for(scheduler.wait_idle(), timeout=2.0)
        finally:
            await scheduler.close(grace_seconds=0.5)
            monkeypatch.setattr(handler, "_interaction_scheduler", None)

        assert provider_calls == [direct_msg.id]
        assert len(sent_batches) == 1
        assert any(mid == random_msg.id and status == "skipped" for mid, status, _ in tracked)

    asyncio.run(scenario())


@pytest.mark.integration
def test_already_replied_explicit_reply_to_segment_is_dropped(monkeypatch) -> None:
    """Even when a follow-up interaction reaches the model (e.g. direct/speculative),
    re-targeting a message [YOU] already replied to must drop that segment and its
    untagged continuation parts, while preserving parts aimed at unanswered messages."""
    from shin_ai.core.request_context import InteractionHistory

    async def scenario() -> None:
        chat = UnifiedChat(id="120363408334284615@g.us", title="Homelab Electricans", type="GROUP")
        omar = UnifiedUser(
            id="255765470285892@lid", username="255765470285892", first_name="Omar", is_self=False
        )
        mohamed = UnifiedUser(
            id="167778770284796@lid", username="167778770284796", first_name="Mohamed", is_self=False
        )
        old_id = "AC7DC92B13181BB9E07D0CBB7BC8DE7E"
        trigger = UnifiedMessage(
            platform="whatsapp",
            id="AC_NEW_TRIGGER",
            chat=chat,
            from_user=mohamed,
            text="البوت بتاعك بيغش من البوت بتاعي",
            mentioned=True,
            date=1_798_485_020.0,
        )

        class _WhatsAppFake(_Platform):
            platform_name = "whatsapp"
            coordination_scope = "whatsapp:homelab-dup-guard"
            uses_integer_message_ids = False

        history_entries = [
            {
                "platform": "whatsapp",
                "msg_id": old_id,
                "user_id": omar.id,
                "user_name": "Omar",
                "text": "انت عاوز تنزل علي لينكدان؟",
                "media_types": (),
                "reply_to_id": None,
                "reply_to_user_id": None,
                "mentioned_users": [],
                "timestamp": 1_798_485_000.0,
            },
            {
                "platform": "whatsapp",
                "msg_id": "3EB0554041C2ABE47D7659",
                "user_id": "bot@s.whatsapp.net",
                "user_name": "Tst Bot",
                "text": "لا يا عم انا بقول فكرة عاصم",
                "media_types": (),
                "is_bot": True,
                "reply_to_id": old_id,
                "reply_to_user_id": omar.id,
                "mentioned_users": [],
                "timestamp": 1_798_485_030.0,
            },
            {
                "platform": "whatsapp",
                "msg_id": "3EB0894DEF91304187FA7F",
                "user_id": "bot@s.whatsapp.net",
                "user_name": "Tst Bot",
                "text": "مش بتاعتي اصلا",
                "media_types": (),
                "is_bot": True,
                "reply_to_id": None,
                "reply_to_user_id": None,
                "mentioned_users": [],
                "timestamp": 1_798_485_031.0,
            },
        ]
        fake_history = InteractionHistory(
            platform="whatsapp",
            chat_id=chat.id,
            coordination_scope=_WhatsAppFake.coordination_scope,
            thread_id=None,
            entries=history_entries,
            messages_by_id={},
            deleted_ids=frozenset(),
            extra_entries_by_id={},
            source="sqlite",
        )

        sent_calls: list[list] = []

        async def fake_execute_text(*, messages, **_kwargs):
            sent_calls.append(list(messages))
            return [text for text, _ in messages]

        monkeypatch.setattr(handler, "check_rate_limit_shared", AsyncMock(return_value=True))
        monkeypatch.setattr(handler, "check_group_rate_limit_shared", AsyncMock(return_value=True))
        monkeypatch.setattr(handler, "acquire_interaction_history", AsyncMock(return_value=fake_history))
        monkeypatch.setattr(
            handler,
            "_resolve_reply_chain_safe",
            AsyncMock(return_value=handler.ReplyChainResult([], set(), 0)),
        )
        monkeypatch.setattr(handler, "execute_text_messages", fake_execute_text)
        monkeypatch.setattr(handler, "start_typing", AsyncMock(return_value="session"))
        monkeypatch.setattr(handler, "stop_typing", AsyncMock())
        monkeypatch.setattr(handler, "_enqueue_interaction_memory_save", lambda **_kwargs: True)

        # Case 1: entire output re-targets the already-answered message + untagged follow-up.
        monkeypatch.setattr(
            handler,
            "call_ai_provider",
            AsyncMock(return_value=(f"[REPLY_TO:{old_id}] لا انا بقول فكرة عاصم\n---\nمش بتاعتي اصلا", [])),
        )
        outcome = await handler._run_interaction(_WhatsAppFake(), trigger)
        assert outcome == ("skipped", "duplicate_reply_target")
        assert sent_calls == []

        # Case 2: mixed output drops the duplicate segment but keeps the reply to the new trigger.
        monkeypatch.setattr(
            handler,
            "call_ai_provider",
            AsyncMock(
                return_value=(
                    f"[REPLY_TO:{old_id}] لا انا بقول فكرة عاصم\n---\nمش بتاعتي اصلا\n---\n"
                    f"[REPLY_TO:{trigger.id}] مين اللي بيغش يا عم\n---\nاهدى شوية",
                    [],
                )
            ),
        )
        outcome2 = await handler._run_interaction(_WhatsAppFake(), trigger)
        assert outcome2 == ("delivered", None)
        assert sent_calls == [[("مين اللي بيغش يا عم", trigger.id), ("اهدى شوية", None)]]

        # Case 3: a direct interaction sent *after* the bot's reply (e.g. user asking for
        # elaboration or missing the earlier reply) is still allowed to target old_id.
        followup_trigger = UnifiedMessage(
            platform="whatsapp",
            id="AC_FOLLOWUP_ELABORATE",
            chat=chat,
            from_user=mohamed,
            text="وضح أكتر عن كلام عمر يا بوت",
            mentioned=True,
            date=1_798_485_040.0,
        )
        sent_calls.clear()
        monkeypatch.setattr(
            handler,
            "call_ai_provider",
            AsyncMock(return_value=(f"[REPLY_TO:{old_id}] أقصد إن عاصم اللي اقترح الفكرة أصلاً", [])),
        )
        outcome3 = await handler._run_interaction(_WhatsAppFake(), followup_trigger)
        assert outcome3 == ("delivered", None)
        assert sent_calls == [[("أقصد إن عاصم اللي اقترح الفكرة أصلاً", old_id)]]

    asyncio.run(scenario())


@pytest.mark.integration
def test_random_interjection_skips_when_bot_replied_after_trigger_but_direct_still_runs(
    monkeypatch,
) -> None:
    """A random interjection whose trigger precedes an existing bot reply must skip before
    calling the model, while a direct interaction in the same history still runs normally."""
    from shin_ai.core.request_context import InteractionHistory

    async def scenario() -> None:
        chat = UnifiedChat(id="120363408334284615@g.us", title="Homelab", type="GROUP")
        user = UnifiedUser(id="167778770284796@lid", username="user", first_name="User", is_self=False)
        random_msg = UnifiedMessage(
            platform="whatsapp",
            id="AC_RANDOM_OLD",
            chat=chat,
            from_user=user,
            text="البوت بتاعك بيغش",
            mentioned=False,
            date=1_798_485_020.0,
        )
        direct_msg = UnifiedMessage(
            platform="whatsapp",
            id="AC_DIRECT_OLD",
            chat=chat,
            from_user=user,
            text="يا بوت رد",
            mentioned=True,
            date=1_798_485_020.0,
        )

        class _WhatsAppFake(_Platform):
            platform_name = "whatsapp"
            coordination_scope = "whatsapp:homelab-stale-random"
            uses_integer_message_ids = False

        history = InteractionHistory(
            platform="whatsapp",
            chat_id=chat.id,
            coordination_scope=_WhatsAppFake.coordination_scope,
            thread_id=None,
            entries=[
                {
                    "platform": "whatsapp",
                    "msg_id": "3EB05540",
                    "user_id": "bot@s.whatsapp.net",
                    "user_name": "Tst Bot",
                    "text": "لا يا عم انا بقول فكرة عاصم",
                    "media_types": (),
                    "is_bot": True,
                    "reply_to_id": "AC_OTHER",
                    "reply_to_user_id": None,
                    "mentioned_users": [],
                    "timestamp": 1_798_485_030.0,
                }
            ],
            messages_by_id={},
            deleted_ids=frozenset(),
            extra_entries_by_id={},
            source="sqlite",
        )

        provider = AsyncMock(return_value=("تمام يا عم", []))
        send = AsyncMock(return_value=["تمام يا عم"])
        monkeypatch.setattr(handler, "check_rate_limit_shared", AsyncMock(return_value=True))
        monkeypatch.setattr(handler, "check_group_rate_limit_shared", AsyncMock(return_value=True))
        monkeypatch.setattr(handler, "acquire_interaction_history", AsyncMock(return_value=history))
        monkeypatch.setattr(
            handler,
            "_resolve_reply_chain_safe",
            AsyncMock(return_value=handler.ReplyChainResult([], set(), 0)),
        )
        monkeypatch.setattr(handler, "call_ai_provider", provider)
        monkeypatch.setattr(handler, "execute_text_messages", send)
        monkeypatch.setattr(handler, "start_typing", AsyncMock(return_value="session"))
        monkeypatch.setattr(handler, "stop_typing", AsyncMock())
        monkeypatch.setattr(handler, "_enqueue_interaction_memory_save", lambda **_kwargs: True)

        tracked: list[tuple[str, str | None]] = []

        async def fake_track(_trace, status, reason=None):
            tracked.append((status, reason))

        monkeypatch.setattr(handler, "track_request", fake_track)

        # Case 1: bot replied while random interjection was queued (seq mismatch).
        trace = handler.RequestTrace("rid-seq", "whatsapp", str(chat.id), str(random_msg.id))
        await handler._process_admitted_interaction(
            handler._AdmittedInteraction(_WhatsAppFake(), random_msg, trace, bot_reply_seq=-1)
        )
        assert tracked[-1] == ("skipped", "bot_replied_while_queued")
        provider.assert_not_awaited()

        # Case 2: bot reply exists in history newer than the random trigger.
        outcome_hist = await handler._run_interaction(_WhatsAppFake(), random_msg)
        assert outcome_hist == ("skipped", "bot_replied_after_trigger")
        provider.assert_not_awaited()

        # Case 3: direct interaction still runs even when a newer bot reply exists in history.
        outcome_direct = await handler._run_interaction(_WhatsAppFake(), direct_msg)
        assert outcome_direct == ("delivered", None)
        provider.assert_awaited_once()

    asyncio.run(scenario())
