"""Regression tests for cold backfill, context refresh, embeddings, WhatsApp caching, timeouts, and timings."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from datetime import UTC, datetime
from threading import RLock
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from shin_ai.core import handler, lifecycle
from shin_ai.core.action_executor import ActionExecutionResult
from shin_ai.core.interaction_scheduler import InteractionScheduler
from shin_ai.platforms.discord import DiscordPlatform
from shin_ai.platforms.models import UnifiedChat, UnifiedMessage, UnifiedMessageEntity, UnifiedUser
from shin_ai.platforms.telegram import TelegramPlatform
from shin_ai.platforms.whatsapp import WhatsAppPlatform
from shin_ai.platforms.whatsapp_mentions import WhatsAppParticipantDirectory
from shin_ai.services import embeddings, replies, social
from shin_ai.services.embeddings import EmbeddingService
from shin_ai.stylers import style_retriever
from shin_ai.utils import context_manager, memory


def _tg_native(msg_id: int, text: str, chat_id: int = -1001, user_id: int = 10, name: str = "Alex"):
    return SimpleNamespace(
        id=msg_id,
        chat=SimpleNamespace(id=chat_id, title="Group", type="ChatType.SUPERGROUP"),
        from_user=SimpleNamespace(
            id=user_id, username=name.lower(), first_name=name, last_name=None, is_self=False
        ),
        sender_chat=None,
        text=text,
        caption=None,
        date=datetime(2026, 12, 20, 12, 0, msg_id % 60, tzinfo=UTC),
        mentioned=False,
        reply_to_message_id=None,
        reply_to_message=None,
        photo=None,
        sticker=None,
        video=None,
        animation=None,
        voice=None,
        audio=None,
        document=None,
        media_group_id=None,
        entities=None,
        caption_entities=None,
    )


def _discord_native(msg_id: int, text: str, channel_id: int = 555):
    return SimpleNamespace(
        id=msg_id,
        channel=SimpleNamespace(id=channel_id, name="general"),
        guild=SimpleNamespace(id=777, name="Server"),
        author=SimpleNamespace(id=42, name="alex", display_name="Alex"),
        content=text,
        created_at=datetime(2026, 12, 20, 12, 0, msg_id % 60, tzinfo=UTC),
        mentions=[],
        reference=None,
        attachments=[],
        stickers=[],
    )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_buffered_prior_message_still_backfills_earlier_history() -> None:
    """Known repro: buffered #2 plus trigger #3 must still fetch #1."""
    client = SimpleNamespace(
        get_messages=AsyncMock(return_value=[_tg_native(1, "first message"), _tg_native(2, "fetched two")])
    )
    platform = TelegramPlatform(client)
    chat = UnifiedChat(-1001, "Group", "SUPERGROUP")
    user = UnifiedUser(10, "alex", "Alex", False)

    msg2 = UnifiedMessage("telegram", 2, chat, user, text="live two", date=1_700_000_002.0)
    msg3 = UnifiedMessage("telegram", 3, chat, user, text="@shin hi", mentioned=True, date=1_700_000_003.0)
    context_manager.add_message_to_context(msg2, coordination_scope=platform.coordination_scope)
    context_manager.add_message_to_context(msg3, coordination_scope=platform.coordination_scope)

    await handler._hydrate_cold_context(platform, msg3)

    client.get_messages.assert_awaited_once()
    rendered, _ = context_manager.get_recent_context(
        "telegram", chat.id, msg3.id, coordination_scope=platform.coordination_scope
    )
    lines = rendered.splitlines()
    assert len(lines) == 2
    assert '(id:1) Alex (@alex) [u:10] "first message"' in lines[0]
    assert '(id:2) Alex (@alex) [u:10] "live two"' in lines[1]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_telegram_and_discord_transient_failures_allow_retry_while_empty_history_hydrates() -> None:
    """Known repro: one Telegram timeout must not suppress the next cold backfill fetch."""
    # Telegram: timeout first -> retry succeeds -> third call does not re-fetch.
    tg_client = SimpleNamespace(
        get_messages=AsyncMock(
            side_effect=[TimeoutError("tg slow"), [_tg_native(1, "recovered", chat_id=-1002)]]
        )
    )
    tg_platform = TelegramPlatform(tg_client)
    tg_chat = UnifiedChat(-1002, "TG Retry", "SUPERGROUP")
    user = UnifiedUser(10, "alex", "Alex", False)
    tg_trigger = UnifiedMessage("telegram", 5, tg_chat, user, text="hi", date=1_700_000_005.0)
    context_manager.add_message_to_context(tg_trigger, coordination_scope=tg_platform.coordination_scope)

    await handler._hydrate_cold_context(tg_platform, tg_trigger)
    assert tg_client.get_messages.await_count == 1
    assert not context_manager.is_chat_history_hydrated(
        "telegram", tg_chat.id, coordination_scope=tg_platform.coordination_scope
    )

    await handler._hydrate_cold_context(tg_platform, tg_trigger)
    assert tg_client.get_messages.await_count == 2
    assert context_manager.is_chat_history_hydrated(
        "telegram", tg_chat.id, coordination_scope=tg_platform.coordination_scope
    )
    rendered, _ = context_manager.get_recent_context(
        "telegram", tg_chat.id, tg_trigger.id, coordination_scope=tg_platform.coordination_scope
    )
    assert "(id:1)" in rendered and "recovered" in rendered

    await handler._hydrate_cold_context(tg_platform, tg_trigger)
    assert tg_client.get_messages.await_count == 2

    # Telegram successful empty history marks hydrated and does not re-query.
    empty_tg_client = SimpleNamespace(get_messages=AsyncMock(return_value=[]))
    empty_tg = TelegramPlatform(empty_tg_client)
    new_chat = UnifiedChat(-1003, "Brand New", "SUPERGROUP")
    first_msg = UnifiedMessage("telegram", 2, new_chat, user, text="hello")
    await handler._hydrate_cold_context(empty_tg, first_msg)
    await handler._hydrate_cold_context(empty_tg, first_msg)
    assert empty_tg_client.get_messages.await_count == 1

    # Discord: transient history failure retries on next call; success hydrates.
    attempts = 0

    async def flaky_history(*, limit: int, before):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("discord 502")
        yield _discord_native(10, "discord prior")

    channel = SimpleNamespace(id=555, history=flaky_history)
    dc_platform = DiscordPlatform.__new__(DiscordPlatform)
    dc_platform.client = SimpleNamespace(
        user=SimpleNamespace(id=999),
        get_channel=lambda cid: channel if cid == 555 else None,
        fetch_channel=AsyncMock(return_value=channel),
    )
    dc_platform.token = "dc-retry-token"
    dc_trigger = UnifiedMessage("discord", 11, UnifiedChat(555, "general", "GROUP"), user, text="yo")

    await handler._hydrate_cold_context(dc_platform, dc_trigger)
    assert attempts == 1
    assert not context_manager.is_chat_history_hydrated(
        "discord", 555, coordination_scope=dc_platform.coordination_scope
    )

    await handler._hydrate_cold_context(dc_platform, dc_trigger)
    assert attempts == 2
    assert context_manager.is_chat_history_hydrated(
        "discord", 555, coordination_scope=dc_platform.coordination_scope
    )
    dc_rendered, _ = context_manager.get_recent_context(
        "discord", 555, dc_trigger.id, coordination_scope=dc_platform.coordination_scope
    )
    assert "(id:10)" in dc_rendered and "discord prior" in dc_rendered


@pytest.mark.integration
@pytest.mark.asyncio
async def test_new_message_during_retrieval_reaches_provider_prompt_with_accurate_trigger_and_reply(
    monkeypatch, caplog
) -> None:
    """Known repro: a new message arriving during parallel retrieval must appear in the final prompt."""
    chat = UnifiedChat(77, "Busy Group", "GROUP")
    alex = UnifiedUser(10, "alex", "Alex", False)
    nora = UnifiedUser(11, "nora", "Nora", False)
    parent = UnifiedMessage("telegram", 1, chat, nora, text="Original question", date=1_700_000_001.0)
    trigger = UnifiedMessage(
        "telegram",
        2,
        chat,
        alex,
        text="secret-trigger-body",
        mentioned=True,
        reply_to_message_id=1,
        reply_to_message=parent,
        date=1_700_000_002.0,
    )
    scope = "telegram:refresh"
    context_manager.add_message_to_context(parent, coordination_scope=scope)
    context_manager.add_message_to_context(trigger, coordination_scope=scope)
    context_manager.mark_chat_history_hydrated("telegram", chat.id, coordination_scope=scope)

    async def slow_style(_prompt: str) -> str:
        # Simulate another chat message arriving while retrieval is in flight.
        mid_flight = UnifiedMessage(
            "telegram", 3, chat, nora, text="Actually wait, check this too!", date=1_700_000_003.0
        )
        context_manager.add_message_to_context(mid_flight, coordination_scope=scope)
        await asyncio.sleep(0)
        return ""

    platform = SimpleNamespace(
        platform_name="telegram",
        coordination_scope=scope,
        get_chat_member_statuses=AsyncMock(return_value={"10": "MEMBER", "11": "MEMBER"}),
    )
    provider = AsyncMock(return_value=("[SKIP]", []))
    for name in ("check_rate_limit_shared", "check_group_rate_limit_shared"):
        monkeypatch.setattr(handler, name, AsyncMock(return_value=True))
    monkeypatch.setattr(handler, "_get_style_examples", slow_style)
    monkeypatch.setattr(handler, "get_social_context", AsyncMock(return_value=""))
    monkeypatch.setattr(handler, "_get_memory_section", AsyncMock(return_value=""))
    monkeypatch.setattr(handler, "call_ai_provider", provider)
    monkeypatch.setattr(handler, "start_typing", AsyncMock(return_value=None))
    monkeypatch.setattr(handler, "stop_typing", AsyncMock(return_value=None))

    with caplog.at_level("INFO", logger="shin_ai"):
        status, reason = await handler._run_interaction(platform, trigger)

    assert (status, reason) == ("skipped", "model_skipped")
    prompt_sent = provider.await_args.kwargs["prompt"]
    assert "(id:3)" in prompt_sent
    assert "Actually wait, check this too!" in prompt_sent
    # Original trigger remains the trigger and is excluded from <chat_history>, with reply chain intact.
    assert "Trigger (id:2)" in prompt_sent
    assert "Trigger replies to (id:1)" in prompt_sent
    assert "Original question" in prompt_sent

    retrieved = [r for r in caplog.records if getattr(r, "event_name", None) == "context.retrieved"]
    assert len(retrieved) == 1
    assert retrieved[0].event_fields["refreshed"] is True
    assert "secret-trigger-body" not in retrieved[0].getMessage()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_empty_collections_skip_encoding_and_non_empty_collections_share_one_query_embedding(
    monkeypatch,
) -> None:
    """Known repro: empty collections encoded twice on plain text; now 0 encodes when empty and 1 when shared."""

    class CountingModel:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def encode(self, texts, **_kwargs):
            self.calls.append(texts)
            return np.array([1.0, 0.0], dtype=np.float32)

    model = CountingModel()
    embed_service = EmbeddingService(
        "fake-e5",
        max_concurrency=2,
        model_factory=lambda _name: model,
        configure_threads=lambda _n: None,
    )
    monkeypatch.setattr(style_retriever, "get_embedding_service", lambda: embed_service)
    monkeypatch.setattr(social, "get_embedding_service", lambda: embed_service)
    monkeypatch.setattr(memory, "get_embedding_service", lambda: embed_service)
    monkeypatch.setattr(
        social,
        "MEMBERS",
        {
            "dev": {
                "preferred_name": "Mayman",
                "names": ["Mayman"],
                "role": "Creator",
                "backstory": "",
                "location": "",
            }
        },
    )

    class EmptyCollection:
        def count(self) -> int:
            return 0

        def query(self, **_kwargs):
            raise AssertionError("Empty collection must not be queried")

    monkeypatch.setattr(style_retriever, "_get_collection", lambda: EmptyCollection())
    monkeypatch.setattr(social, "_get_social_collection", lambda: EmptyCollection())
    monkeypatch.setattr(memory, "_get_memory_collection", lambda: EmptyCollection())

    chat = UnifiedChat(1, "Group", "GROUP")
    user = UnifiedUser(10, "alex", "Alex", False)
    msg = UnifiedMessage("telegram", 1, chat, user, text="remember who built this bot")

    with embeddings.interaction_embedding_scope():
        s_res, soc_res, mem_res = await asyncio.gather(
            style_retriever.get_style_examples(msg.text or ""),
            social.get_social_context(msg, ""),
            memory.retrieve_memories(msg.text or "", platform="telegram", chat_id=1),
        )
    assert s_res == []
    assert soc_res == ""
    assert mem_res == []
    assert model.calls == []

    # Now make all three collections non-empty: concurrent plain-text retrieval must encode ONLY ONCE.
    class PopulatedCollection:
        def __init__(self, kind: str) -> None:
            self.kind = kind

        def count(self) -> int:
            return 5

        def query(self, **_kwargs):
            if self.kind == "style":
                return {"documents": [["style sample"]]}
            if self.kind == "social":
                return {"ids": [["dev"]], "distances": [[0.05]]}
            return {
                "documents": [["past memory"]],
                "distances": [[0.05]],
                "embeddings": [[[1.0, 0.0]]],
            }

    monkeypatch.setattr(style_retriever, "_get_collection", lambda: PopulatedCollection("style"))
    monkeypatch.setattr(social, "_get_social_collection", lambda: PopulatedCollection("social"))
    monkeypatch.setattr(memory, "_get_memory_collection", lambda: PopulatedCollection("memory"))

    with embeddings.interaction_embedding_scope():
        s_res, soc_res, mem_res = await asyncio.gather(
            style_retriever.get_style_examples(msg.text or ""),
            social.get_social_context(msg, ""),
            memory.retrieve_memories(msg.text or "", platform="telegram", chat_id=1),
        )

    assert s_res == ["style sample"]
    assert "Mayman" in soc_res
    assert mem_res == ["past memory"]
    assert model.calls == ["query: remember who built this bot"]
    await embed_service.close()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_social_skips_trivial_and_mention_only_semantic_lookups_while_keeping_exact_matches(
    monkeypatch,
) -> None:
    embed_calls: list[str] = []

    class RecordingEmbedder:
        async def encode(self, text):
            embed_calls.append(text)
            return np.array([1.0, 0.0], dtype=np.float32)

    class NonEmptySocial:
        def count(self) -> int:
            return 2

        def query(self, **_kwargs):
            return {"ids": [[]], "distances": [[]]}

    monkeypatch.setattr(social, "get_embedding_service", lambda: RecordingEmbedder())
    monkeypatch.setattr(social, "_get_social_collection", lambda: NonEmptySocial())
    monkeypatch.setattr(
        social,
        "MEMBERS",
        {
            "omar": {
                "preferred_name": "عمور",
                "names": ["Omar"],
                "telegram_username": "omar_tg",
                "role": "Friend",
                "backstory": "",
                "location": "",
            },
            "dev": {
                "preferred_name": "Mayman",
                "names": ["Mayman"],
                "telegram_username": "mayman",
                "role": "Creator",
                "backstory": "",
                "location": "",
            },
        },
    )

    chat = UnifiedChat(1, "Group", "GROUP")
    sender = UnifiedUser(10, "stranger", "Stranger", False)
    omar = UnifiedUser(20, "omar_tg", "Omar", False)

    for text in ("@shinai", "<@999> <@20>", "@shinai 😂😂😂", "يالبوت ههههه", "@shinai ok"):
        msg = UnifiedMessage(
            "telegram",
            1,
            chat,
            sender,
            text=text,
            entities=[UnifiedMessageEntity("MENTION", 0, 5, omar)],
        )
        ctx = await social.get_social_context(msg, "")
        assert "عمور" in ctx  # Exact mention entity match preserved!
        assert embed_calls == []


@pytest.mark.integration
@pytest.mark.asyncio
async def test_whatsapp_deduplicates_group_info_calls_for_sender_and_reply_target() -> None:
    """Known repro: two WhatsApp group lookups for different sender/target must make only 1 RPC."""
    from neonize.proto.Neonize_pb2 import JID, GroupInfo, GroupParticipant

    group_info = GroupInfo(
        Participants=[
            GroupParticipant(JID=JID(User="201111111111", Server="s.whatsapp.net"), IsAdmin=True),
            GroupParticipant(JID=JID(User="202222222222", Server="s.whatsapp.net"), IsSuperAdmin=True),
        ]
    )
    get_group_info = MagicMock(return_value=group_info)

    platform = WhatsAppPlatform.__new__(WhatsAppPlatform)
    platform._cache_lock = RLock()
    platform._cache_limit = 64
    platform._group_title_cache = OrderedDict()
    platform._participant_directory = WhatsAppParticipantDirectory()
    platform.client = SimpleNamespace(get_group_info=get_group_info)

    chat = UnifiedChat("120363000111@g.us", "Friends", "GROUP")
    sender = UnifiedUser("201111111111@s.whatsapp.net", "201111111111", "Nora", False)
    target = UnifiedUser("202222222222@s.whatsapp.net", "202222222222", "Omar", False)
    parent = UnifiedMessage("whatsapp", "WA1", chat, target, text="hey")
    trigger = UnifiedMessage("whatsapp", "WA2", chat, sender, text="hi", reply_to_message=parent)

    user_status, reply_target_status = await handler._get_member_statuses(platform, trigger)
    assert (user_status, reply_target_status) == ("ADMINISTRATOR", "OWNER")
    assert get_group_info.call_count == 1

    # Calling again within TTL reuses cached group info rather than hitting RPC again.
    again = await handler._get_member_statuses(platform, trigger)
    assert again == ("ADMINISTRATOR", "OWNER")
    assert get_group_info.call_count == 1

    # Action authorization must see role changes made by another admin.
    get_group_info.return_value = GroupInfo(
        Participants=[GroupParticipant(JID=JID(User="201111111111", Server="s.whatsapp.net"))]
    )
    assert await platform.get_chat_member_status(chat.id, sender.id) == "MEMBER"
    assert get_group_info.call_count == 2


@pytest.mark.integration
@pytest.mark.asyncio
async def test_external_context_lookup_timeouts_fall_back_gracefully(monkeypatch, override_settings) -> None:
    override_settings(handler, "runtime", context_lookup_timeout_seconds=0.05)
    override_settings(replies, "runtime", context_lookup_timeout_seconds=0.05)

    async def hang(*_args, **_kwargs):
        await asyncio.sleep(5.0)

    chat = UnifiedChat(50, "Slow Group", "GROUP")
    user = UnifiedUser(10, "alex", "Alex", False)
    parent = UnifiedMessage("telegram", 1, chat, UnifiedUser(11, "nora", "Nora", False), text="old")
    trigger = UnifiedMessage("telegram", 2, chat, user, text="hi", reply_to_message_id=1)

    platform = SimpleNamespace(
        platform_name="telegram",
        coordination_scope="telegram:timeout",
        get_recent_messages_before=hang,
        get_message=hang,
        get_chat_member_statuses=hang,
    )

    # 1. Cold backfill timeout falls back without marking hydrated.
    await handler._hydrate_cold_context(platform, trigger)
    assert not context_manager.is_chat_history_hydrated(
        "telegram", chat.id, coordination_scope=platform.coordination_scope
    )

    # 2. Reply chain remote lookup timeout falls back to empty list.
    assert await replies.get_reply_chain(trigger, platform, included_ids=set()) == []

    # 3. Member status lookup timeout falls back to Unknown.
    trigger.reply_to_message = parent
    assert await handler._get_member_statuses(platform, trigger) == ("Unknown", "Unknown")

    # 4. WhatsApp _ensure_group_participants timeout falls back cleanly without raising.
    from shin_ai.platforms import whatsapp as wa_module
    from shin_ai.platforms.whatsapp_runtime import build_jid

    override_settings(wa_module, "runtime", context_lookup_timeout_seconds=0.05)
    wa_platform = WhatsAppPlatform.__new__(WhatsAppPlatform)
    wa_platform._cache_lock = RLock()
    wa_platform._cache_limit = 64
    wa_platform._group_title_cache = OrderedDict()
    wa_platform._participant_directory = WhatsAppParticipantDirectory()
    wa_platform.client = SimpleNamespace(get_group_info=lambda _jid: None)
    wa_platform._run_sync = hang
    assert (
        await wa_platform._ensure_group_participants(build_jid("120363000111", "g.us"), "120363000111@g.us")
        is None
    )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_background_memory_save_is_non_blocking_bounded_drains_cleanly_and_logs_timings(
    monkeypatch, override_settings, caplog
) -> None:
    override_settings(handler, "runtime", memory_save_queue_size=1, shutdown_grace_seconds=2.0)

    save_started = asyncio.Event()
    save_release = asyncio.Event()
    saved_prompts: list[str] = []

    async def slow_save(**kwargs) -> None:
        save_started.set()
        await save_release.wait()
        saved_prompts.append(kwargs["original_prompt"])

    monkeypatch.setattr(handler, "call_ai_provider", AsyncMock(return_value=("reply text", [])))
    monkeypatch.setattr(
        handler, "execute_pending_actions", AsyncMock(return_value=ActionExecutionResult([], []))
    )
    monkeypatch.setattr(handler, "execute_text_messages", AsyncMock(return_value=["reply text"]))
    monkeypatch.setattr(handler, "start_typing", AsyncMock(return_value=None))
    monkeypatch.setattr(handler, "stop_typing", AsyncMock(return_value=None))
    monkeypatch.setattr(handler, "save_interaction_memory", slow_save)

    chat = UnifiedChat(1, "Group", "GROUP")
    user = UnifiedUser(2, "alex", "Alex", False)
    msg1 = UnifiedMessage("telegram", 10, chat, user, text="secret-prompt-one")
    msg2 = UnifiedMessage("telegram", 11, chat, user, text="secret-prompt-two")
    msg3 = UnifiedMessage("telegram", 12, chat, user, text="secret-prompt-three")
    platform = SimpleNamespace(platform_name="telegram", coordination_scope="telegram:bg")

    with caplog.at_level("INFO", logger="shin_ai"):
        # First call returns immediately while slow_save is still blocked!
        outcome1 = await asyncio.wait_for(
            handler._execute_frozen_message(
                platform=platform,
                msg=msg1,
                prompt=msg1.text or "",
                reply_text="",
                recent_context_section="",
                style_examples="",
                social_context_section="",
                memory_section="",
                runtime_context="",
                target_instructions="",
            ),
            timeout=0.5,
        )
        assert outcome1 == ("delivered", None)
        await asyncio.wait_for(save_started.wait(), timeout=0.5)
        assert saved_prompts == []

        # Second call fills max_pending=1; third call is dropped with memory.save_dropped.
        await handler._execute_frozen_message(
            platform=platform,
            msg=msg2,
            prompt=msg2.text or "",
            reply_text="",
            recent_context_section="",
            style_examples="",
            social_context_section="",
            memory_section="",
            runtime_context="",
            target_instructions="",
        )
        await handler._execute_frozen_message(
            platform=platform,
            msg=msg3,
            prompt=msg3.text or "",
            reply_text="",
            recent_context_section="",
            style_examples="",
            social_context_section="",
            memory_section="",
            runtime_context="",
            target_instructions="",
        )

        # Graceful drain waits for in-flight + queued saves to finish.
        drain_task = asyncio.create_task(handler.shutdown_memory_save_queue(grace_seconds=2.0))
        await asyncio.sleep(0)
        save_release.set()
        await drain_task

    assert saved_prompts == ["secret-prompt-one", "secret-prompt-two"]
    dropped = [r for r in caplog.records if getattr(r, "event_name", None) == "memory.save_dropped"]
    completed = [r for r in caplog.records if getattr(r, "event_name", None) == "memory.save_completed"]
    assert len(dropped) == 1
    assert len(completed) == 2
    assert all("queue_wait_ms" in r.event_fields and "duration_ms" in r.event_fields for r in completed)
    assert all("secret-prompt" not in r.getMessage() for r in dropped + completed)

    # Verify lifecycle closes memory save queue before embeddings and Chroma, and closes chat context store.
    closer_labels = [label for label, _ in lifecycle._default_resource_closers()]
    assert closer_labels.index("memory save queue") < closer_labels.index("embedding service")
    assert closer_labels.index("memory save queue") < closer_labels.index("Chroma client")
    assert "chat context store" in closer_labels


@pytest.mark.integration
@pytest.mark.asyncio
async def test_scheduler_queue_wait_timing_is_logged_without_message_content(monkeypatch, caplog) -> None:
    started_timings: list[tuple[float, float]] = []
    clock = [100.0]

    async def handle(payload) -> None:
        clock[0] += 0.25

    scheduler = InteractionScheduler(
        handle,
        max_concurrent=1,
        max_pending=10,
        per_chat_limit=5,
        job_ttl_seconds=60.0,
        on_start=lambda _p, q_wait, delay: started_timings.append((q_wait, delay)),
        clock=lambda: clock[0],
    )
    await scheduler.submit("chat-1", "first")
    await scheduler.submit("chat-1", "second")
    await asyncio.wait_for(scheduler.wait_idle(), timeout=1.0)
    await scheduler.close()

    assert started_timings[0] == (0.0, 0.0)
    assert started_timings[1][0] == pytest.approx(0.25)

    # Verify handler logs interaction.started and interaction.finished with queue_wait_ms and no message text.
    chat = UnifiedChat(1, "Group", "GROUP")
    user = UnifiedUser(2, "alex", "Alex", False)
    msg = UnifiedMessage("telegram", 50, chat, user, text="super-secret-body")
    platform = SimpleNamespace(platform_name="telegram", coordination_scope="telegram:sched")
    trace = handler.RequestTrace("rid123", "telegram", "1", "50")
    payload = handler._AdmittedInteraction(platform, msg, trace, queue_wait_ms=42, delay_ms=150)

    monkeypatch.setattr(handler, "track_request", AsyncMock())
    monkeypatch.setattr(handler, "_run_interaction", AsyncMock(return_value=("skipped", "trivial_message")))

    with caplog.at_level("INFO", logger="shin_ai"):
        await handler._process_admitted_interaction(payload)

    started = [r for r in caplog.records if getattr(r, "event_name", None) == "interaction.started"]
    finished = [r for r in caplog.records if getattr(r, "event_name", None) == "interaction.finished"]
    assert len(started) == 1
    assert started[0].event_fields == {"queue_wait_ms": 42, "delay_ms": 150}
    assert len(finished) == 1
    assert finished[0].event_fields["queue_wait_ms"] == 42
    assert "super-secret-body" not in started[0].getMessage()
    assert "super-secret-body" not in finished[0].getMessage()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_save_memory_uses_background_priority_and_logs_timings_without_content(
    monkeypatch, caplog
) -> None:
    calls: list[tuple[str, str]] = []

    class PrioritySpyEmbedder:
        async def encode(self, text):
            calls.append(("interactive", text))
            return np.array([1.0, 0.0], dtype=np.float32)

        async def encode_background(self, text):
            calls.append(("background", text))
            return np.array([1.0, 0.0], dtype=np.float32)

    class FakeCollection:
        def add(self, **_kwargs):
            return None

    monkeypatch.setattr(memory, "get_embedding_service", lambda: PrioritySpyEmbedder())
    monkeypatch.setattr(memory, "_get_memory_collection", lambda: FakeCollection())

    with caplog.at_level("INFO", logger="shin_ai"):
        await memory.save_memory(
            platform="telegram",
            user_id=7,
            username="alex",
            prompt="confidential-user-prompt",
            response="confidential-bot-reply",
            chat_id=100,
            chat_title="Secret Chat",
        )

    assert len(calls) == 1 and calls[0][0] == "background"
    saved = [r for r in caplog.records if getattr(r, "event_name", None) == "memory.saved"]
    assert len(saved) == 1
    assert {"platform", "embed_ms", "write_ms", "duration_ms"} <= set(saved[0].event_fields)
    assert "confidential-user-prompt" not in saved[0].getMessage()
    assert "confidential-bot-reply" not in saved[0].getMessage()


@pytest.mark.asyncio
async def test_failed_background_write_does_not_report_success(monkeypatch, caplog):
    collection = MagicMock()
    collection.add.side_effect = RuntimeError("confidential payload")
    monkeypatch.setattr(memory, "_get_memory_collection", lambda: collection)
    monkeypatch.setattr(
        memory,
        "get_embedding_service",
        lambda: SimpleNamespace(encode_background=AsyncMock(return_value=np.array([1.0, 0.0]))),
    )
    msg = UnifiedMessage(
        "telegram", 12, UnifiedChat(1, "Group", "GROUP"), UnifiedUser(2, None, "Alex", False)
    )
    with caplog.at_level("INFO", logger="shin_ai"):
        handler._enqueue_interaction_memory_save(
            platform="telegram",
            msg=msg,
            messages=["reply"],
            completed_actions=[],
            original_prompt="question",
            reply_text="",
        )
        await handler.shutdown_memory_save_queue()
    events = [getattr(record, "event_name", None) for record in caplog.records]
    assert "memory.save_failed" in events
    assert "memory.save_completed" not in events
    assert "confidential payload" not in caplog.text


@pytest.mark.asyncio
async def test_unavailable_context_store_retries_after_platform_success(monkeypatch):
    load = AsyncMock(side_effect=[OSError(), []])
    monkeypatch.setattr(context_manager, "load_persisted_chat_entries", load)
    platform = SimpleNamespace(
        coordination_scope="telegram:retry", get_recent_messages_before=AsyncMock(return_value=[])
    )
    msg = UnifiedMessage(
        "telegram", 12, UnifiedChat(1, "Group", "GROUP"), UnifiedUser(2, None, "Alex", False)
    )
    for _ in range(3):
        await handler._hydrate_cold_context(platform, msg)
    assert load.await_count == 2
    assert platform.get_recent_messages_before.await_count == 1


@pytest.mark.asyncio
async def test_slow_vector_search_preserves_transcript_and_exact_identity(monkeypatch, override_settings):
    for module in (handler, social):
        override_settings(module, "runtime", context_lookup_timeout_seconds=0.05)

    async def stalled(*args, **kwargs):
        await asyncio.Event().wait()

    monkeypatch.setattr(
        social,
        "MEMBERS",
        {
            "ada": {"names": ["Ada"], "preferred_name": "Ada", "role": "Designer"},
            "sam": {"names": ["Sam"], "preferred_name": "Sam", "role": "Writer"},
        },
    )
    monkeypatch.setattr(social, "_get_social_collection", lambda: object())
    monkeypatch.setattr(social, "collection_count", stalled)
    monkeypatch.setattr(handler, "_get_style_examples", stalled)
    monkeypatch.setattr(handler, "_get_memory_section", stalled)
    monkeypatch.setattr(handler, "check_rate_limit_shared", AsyncMock(return_value=True))
    for name in ("start_typing", "stop_typing"):
        monkeypatch.setattr(handler, name, AsyncMock(return_value=None))
    provider = AsyncMock(return_value=("[SKIP]", []))
    monkeypatch.setattr(handler, "call_ai_provider", provider)
    platform = SimpleNamespace(platform_name="telegram", coordination_scope="telegram:slow")
    chat = UnifiedChat(1, "Private", "PRIVATE")
    user = UnifiedUser(2, "ada", "Ada", False)
    context_manager.add_message_to_context(
        UnifiedMessage("telegram", 1, chat, user, text="the previous turn"),
        coordination_scope=platform.coordination_scope,
    )
    trigger = UnifiedMessage("telegram", 2, chat, user, text="do you remember where we stopped?")
    async with asyncio.timeout(1):
        await handler._run_interaction(platform, trigger)
    prompt = provider.await_args.kwargs["prompt"]
    assert "the previous turn" in prompt
    assert "Designer" in prompt
