"""Tests for WhatsApp incoming mention understanding and outgoing mention delivery."""

from __future__ import annotations

from collections import OrderedDict
from threading import RLock
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from shin_ai.core.action_executor import save_interaction_memory
from shin_ai.platforms.models import UnifiedChat, UnifiedMessage, UnifiedUser
from shin_ai.platforms.whatsapp import WhatsAppPlatform
from shin_ai.platforms.whatsapp_mentions import (
    WhatsAppParticipantDirectory,
    contains_bot_text_mention,
    prepare_outgoing_mentions,
)
from shin_ai.platforms.whatsapp_runtime import JID, MessageEvent, WaMessage, build_jid
from shin_ai.services import social
from shin_ai.services.native_work import NativeWorkLimiter
from shin_ai.utils import context_manager


def _make_platform(*, me_pn: str = "201000000000", me_lid: str = "98765432101234", group_info=None):
    platform = WhatsAppPlatform.__new__(WhatsAppPlatform)
    platform._session_name = "test"
    platform._loop = None
    platform._connect_task = None
    platform._bot_user_cache = None
    platform._cache_lock = RLock()
    platform._raw_message_cache = OrderedDict()
    platform._unified_message_cache = OrderedDict()
    platform._cache_limit = 64
    platform._group_title_cache = OrderedDict()
    platform._participant_directory = WhatsAppParticipantDirectory()
    platform._media_downloads = NativeWorkLimiter(1, task_name="test-wa-mentions")

    sent: list[tuple[object, object]] = []

    def fake_send_message(to_jid, message):
        sent.append((to_jid, message))
        return SimpleNamespace(
            ID=f"OUT-{len(sent)}",
            Timestamp=1700000100 + len(sent),
            Message=message if isinstance(message, WaMessage) else WaMessage(conversation=str(message)),
        )

    me = SimpleNamespace(
        JID=build_jid(me_pn, "s.whatsapp.net"),
        LID=build_jid(me_lid, "lid"),
        PushName="Shin",
    )
    platform.client = SimpleNamespace(
        me=me,
        get_group_info=MagicMock(return_value=group_info),
        send_message=MagicMock(side_effect=fake_send_message),
    )
    return platform, sent


def _participant(*, jid: JID, lid: JID | None = None, pn: JID | None = None, display_name: str = ""):
    return SimpleNamespace(
        JID=jid,
        LID=lid or JID(),
        PhoneNumber=pn or JID(),
        DisplayName=display_name,
        IsAdmin=False,
        IsSuperAdmin=False,
    )


def _lid_group_info():
    return SimpleNamespace(
        GroupName=SimpleNamespace(Name="Cairo Friends"),
        Participants=[
            _participant(
                jid=build_jid("98765432101234", "lid"),
                lid=build_jid("98765432101234", "lid"),
                pn=build_jid("201000000000", "s.whatsapp.net"),
                display_name="Shin",
            ),
            _participant(
                jid=build_jid("45776516415716", "lid"),
                lid=build_jid("45776516415716", "lid"),
                pn=build_jid("201234567890", "s.whatsapp.net"),
                display_name="Omar",
            ),
            _participant(
                jid=build_jid("11223344556677", "lid"),
                lid=build_jid("11223344556677", "lid"),
                pn=build_jid("201111111111", "s.whatsapp.net"),
                display_name="Nora",
            ),
        ],
    )


def _group_event(
    *,
    msg_id: str,
    chat_id: str = "120363000111",
    sender_user: str = "11223344556677",
    sender_server: str = "lid",
    sender_alt_user: str = "201111111111",
    sender_alt_server: str = "s.whatsapp.net",
    pushname: str = "Nora",
    text: str = "",
    caption: str = "",
    mentioned_jids: list[str] | None = None,
    quoted_stanza_id: str = "",
    quoted_participant: str = "",
    quoted_text: str = "",
) -> MessageEvent:
    event = MessageEvent()
    event.Info.ID = msg_id
    event.Info.Timestamp = 1700000000
    event.Info.Pushname = pushname
    event.Info.MessageSource.Chat.CopyFrom(build_jid(chat_id, "g.us"))
    event.Info.MessageSource.Sender.CopyFrom(build_jid(sender_user, sender_server))
    if sender_alt_user:
        event.Info.MessageSource.SenderAlt.CopyFrom(build_jid(sender_alt_user, sender_alt_server))
    event.Info.MessageSource.IsGroup = True

    if caption:
        event.Message.imageMessage.caption = caption
        ctx = event.Message.imageMessage.contextInfo
    else:
        event.Message.extendedTextMessage.text = text
        ctx = event.Message.extendedTextMessage.contextInfo

    if mentioned_jids:
        ctx.mentionedJID.extend(mentioned_jids)
    if quoted_stanza_id:
        ctx.stanzaID = quoted_stanza_id
        ctx.participant = quoted_participant
        ctx.quotedMessage.conversation = quoted_text
    return event


@pytest.mark.asyncio
async def test_incoming_lid_mentions_resolve_names_canonical_ids_and_bot_self() -> None:
    platform, _ = _make_platform(group_info=_lid_group_info())

    # Nora mentions the bot (by LID) and Omar (by LID), while quoting an uncached LID message from Omar.
    event = _group_event(
        msg_id="WA-10",
        text="@98765432101234 ask @45776516415716 about tonight",
        mentioned_jids=["98765432101234@lid", "45776516415716@lid"],
        quoted_stanza_id="WA-1",
        quoted_participant="45776516415716@lid",
        quoted_text="I might be late",
    )

    msg = await platform.ingest_event_message(event)

    assert msg.mentioned is True
    assert msg.text == "@201000000000 ask @201234567890 about tonight"
    assert len(msg.entities) == 2
    assert msg.entities[0].user is not None
    assert msg.entities[0].user.is_self is True
    assert msg.entities[0].user.id == "201000000000@s.whatsapp.net"

    assert msg.entities[1].user is not None
    assert msg.entities[1].user.is_self is False
    assert msg.entities[1].user.id == "201234567890@s.whatsapp.net"
    assert msg.entities[1].user.username == "201234567890"
    assert msg.entities[1].user.first_name == "Omar"

    # Uncached quoted LID participant also resolves to Omar's canonical PN identity and name.
    assert msg.reply_to_message is not None
    assert msg.reply_to_message.from_user is not None
    assert msg.reply_to_message.from_user.id == "201234567890@s.whatsapp.net"
    assert msg.reply_to_message.from_user.first_name == "Omar"

    # Mention extraction resolves canonical compact user IDs for bot and Omar.
    assert context_manager.mentioned_users(msg) == ["201000000000", "201234567890"]


@pytest.mark.asyncio
async def test_incoming_caption_lid_mention_normalizes_caption_and_entities() -> None:
    platform, _ = _make_platform(group_info=_lid_group_info())

    event = _group_event(
        msg_id="WA-CAP",
        caption="look @45776516415716",
        mentioned_jids=["45776516415716@lid"],
    )
    msg = await platform.ingest_event_message(event)

    assert msg.caption == "look @201234567890"
    assert msg.entities == []
    assert len(msg.caption_entities) == 1
    assert msg.caption_entities[0].user is not None
    assert msg.caption_entities[0].user.first_name == "Omar"


@pytest.mark.asyncio
async def test_outgoing_quoted_and_unquoted_mentions_set_lid_mentioned_jid() -> None:
    platform, sent = _make_platform(group_info=_lid_group_info())
    incoming = _group_event(msg_id="WA-20", text="ping Omar")
    unified = await platform.ingest_event_message(incoming)

    # 1. Quoted reply: AI writes @201234567890 (phone ID from prompt); WhatsApp gets LID token + mentionedJID.
    await platform.reply_to_message(unified, "@201234567890 wake up, @Nora is waiting")
    _, quoted_wa = sent[-1]
    assert isinstance(quoted_wa, WaMessage)
    assert quoted_wa.extendedTextMessage.text == "@45776516415716 wake up, @11223344556677 is waiting"
    assert list(quoted_wa.extendedTextMessage.contextInfo.mentionedJID) == [
        "45776516415716@lid",
        "11223344556677@lid",
    ]
    assert quoted_wa.extendedTextMessage.contextInfo.stanzaID == "WA-20"
    assert quoted_wa.extendedTextMessage.contextInfo.participant == "11223344556677@lid"

    # 2. Unquoted send_message: also builds extendedTextMessage with mentionedJID, handling +phone and @lid.
    await platform.send_message(
        unified.chat.id,
        "cc @+201234567890 and @45776516415716@lid (email omar@example.com)",
    )
    _, plain_wa = sent[-1]
    assert isinstance(plain_wa, WaMessage)
    assert plain_wa.extendedTextMessage.text == (
        "cc @45776516415716 and @45776516415716 (email omar@example.com)"
    )
    # Deduplicated single JID even though Omar was mentioned twice.
    assert list(plain_wa.extendedTextMessage.contextInfo.mentionedJID) == ["45776516415716@lid"]


@pytest.mark.asyncio
async def test_outgoing_send_message_lazily_indexes_group_and_handles_pn_groups() -> None:
    pn_group = SimpleNamespace(
        GroupName=SimpleNamespace(Name="PN Group"),
        Participants=[
            _participant(
                jid=build_jid("201234567890", "s.whatsapp.net"),
                pn=build_jid("201234567890", "s.whatsapp.net"),
                display_name="Omar",
            ),
        ],
    )
    platform, sent = _make_platform(group_info=pn_group)

    await platform.send_message("120363000999@g.us", "hey @201234567890@s.whatsapp.net")
    platform.client.get_group_info.assert_called_once()
    _, outgoing = sent[-1]
    assert isinstance(outgoing, WaMessage)
    assert outgoing.extendedTextMessage.text == "hey @201234567890"
    assert list(outgoing.extendedTextMessage.contextInfo.mentionedJID) == ["201234567890@s.whatsapp.net"]


def test_outgoing_mentions_ignore_emails_short_numbers_and_ambiguous_names() -> None:
    directory = WhatsAppParticipantDirectory()
    chat_id = "120363000111@g.us"
    directory.record(
        chat_id=chat_id,
        routing_jid="11111111111111@lid",
        pn_jid="201000000001@s.whatsapp.net",
        display_name="Alex",
    )
    directory.record(
        chat_id=chat_id,
        routing_jid="22222222222222@lid",
        pn_jid="201000000002@s.whatsapp.net",
        display_name="Alex",
    )

    text = "mail user@1234567890.com or a@b.com, @123, @Alex, @everyone"
    formatted, jids = prepare_outgoing_mentions(text, chat_id=chat_id, directory=directory)
    assert formatted == text
    assert jids == []


def test_bot_text_mention_uses_token_boundaries() -> None:
    bot_tokens = {"201000000000", "98765432101234"}
    assert contains_bot_text_mention("hey @201000000000!", bot_tokens) is True
    assert contains_bot_text_mention("hey `@201000000000`!", bot_tokens) is True
    assert contains_bot_text_mention("hey @+201000000000!", bot_tokens) is True
    assert contains_bot_text_mention("hey @98765432101234?", bot_tokens) is True
    assert contains_bot_text_mention("hey @201000000000999", bot_tokens) is False
    assert contains_bot_text_mention("contact a@201000000000.com", bot_tokens) is False


@pytest.mark.asyncio
async def test_outgoing_backticked_and_uid_prefixed_mentions_resolve_cleanly() -> None:
    platform, sent = _make_platform(group_info=_lid_group_info())
    incoming = _group_event(msg_id="WA-30", text="ping")
    unified = await platform.ingest_event_message(incoming)

    await platform.send_message(
        unified.chat.id,
        "hey `@201234567890`, `@Nora`, and `@u:201234567890`",
    )
    _, outgoing = sent[-1]
    assert isinstance(outgoing, WaMessage)
    assert outgoing.extendedTextMessage.text == "hey @45776516415716, @11223344556677, and @45776516415716"
    assert list(outgoing.extendedTextMessage.contextInfo.mentionedJID) == [
        "45776516415716@lid",
        "11223344556677@lid",
    ]


@pytest.mark.asyncio
async def test_whatsapp_mention_resolves_memory_recall_and_social_context(tmp_path, monkeypatch) -> None:
    platform, _ = _make_platform(group_info=_lid_group_info())
    chat = UnifiedChat("120363000111@g.us", "Cairo Friends", "GROUP")
    omar = UnifiedUser("201234567890@s.whatsapp.net", "201234567890", "Omar", False)
    earlier = UnifiedMessage("whatsapp", "WA-1", chat, omar, text="I run the photography club.")
    await save_interaction_memory("whatsapp", earlier, ["Nice!"], [], earlier.text, "")

    # Nora asks "who is @<Omar's LID>?" while mentioning the bot by LID.
    ask_event = _group_event(
        msg_id="WA-2",
        text="@98765432101234 who is @45776516415716?",
        mentioned_jids=["98765432101234@lid", "45776516415716@lid"],
    )
    ask_msg = await platform.ingest_event_message(ask_event)
    assert ask_msg.text == "@201000000000 who is @201234567890?"

    from shin_ai.utils.memory_lookup import memory_lookup_tool

    recalled = await memory_lookup_tool(
        usernames=["201234567890"],
        chat_scope=("whatsapp", chat.id),
    )
    assert "photography club" in recalled

    # Member identity lookup also resolves a WhatsApp-mentioned member without the vector index.
    monkeypatch.setattr(
        social,
        "MEMBERS",
        {
            "omar_key": {
                "preferred_name": "عمور",
                "whatsapp_username": "201234567890",
                "role": "Friend",
                "backstory": "",
                "location": "",
            }
        },
    )

    from shin_ai.core.interaction_history import collect_context_participants

    mentioned_omar = [
        entity.user for entity in ask_msg.entities if entity.user is not None and not entity.user.is_self
    ]
    assert mentioned_omar
    participants = collect_context_participants(ask_msg)
    omar_entry = next(p for p in participants if p["user_id"] == "201234567890")
    assert omar_entry["preferred_name"] == "عمور"
    assert omar_entry["username"] == ""
    assert context_manager.mentioned_users(ask_msg) == ["201000000000", "201234567890"]


@pytest.mark.asyncio
async def test_moderation_lookup_never_interprets_aliases_or_lids_as_phone_numbers(monkeypatch):
    platform = WhatsAppPlatform.__new__(WhatsAppPlatform)
    platform.client = SimpleNamespace(get_user_info=object())
    lookup = AsyncMock(return_value=[SimpleNamespace(UserInfo=SimpleNamespace(Status=""))])
    monkeypatch.setattr(platform, "_run_sync", lookup)
    assert await platform.get_user_by_username("member123") is None
    assert await platform.get_user_by_username("123@lid") is None
    lookup.assert_not_awaited()
    user = await platform.get_user_by_username("+201234567890")
    assert user and user.id == "201234567890"


def test_participant_directory_merges_split_lid_and_pn_contacts_without_losing_name() -> None:
    directory = WhatsAppParticipantDirectory()
    directory.record(lid_jid="45776516415716@lid", display_name="Omar")
    directory.record(pn_jid="201234567890@s.whatsapp.net")
    merged = directory.record(pn_jid="201234567890@s.whatsapp.net", lid_jid="45776516415716@lid")
    assert merged is not None
    assert merged.pn_jid == "201234567890@s.whatsapp.net"
    assert merged.lid_jid == "45776516415716@lid"
    assert merged.display_name == "Omar"
    assert directory.lookup("45776516415716@lid") is directory.lookup("201234567890@s.whatsapp.net")


@pytest.mark.asyncio
async def test_whatsapp_persisted_identity_links_survive_restart_and_apply_live_cli_links(
    memory_archive,
) -> None:
    from shin_ai.utils.identity_links import link_identity, resolve_identity
    from shin_ai.utils.learned_memory import commit_memory_updates, load_learned_memory_context

    # 1. First session learns Omar's LID <-> PN mapping from group info and Nora's from SenderAlt.
    first_platform, _ = _make_platform(group_info=_lid_group_info())
    first_event = _group_event(msg_id="WA-P1", text="hello")
    first_msg = await first_platform.ingest_event_message(first_event)
    assert first_msg.from_user and first_msg.from_user.id == "201111111111@s.whatsapp.net"
    assert resolve_identity("whatsapp", "45776516415716@lid") == "201234567890@s.whatsapp.net"
    assert resolve_identity("whatsapp", "11223344556677@lid") == "201111111111@s.whatsapp.net"

    await commit_memory_updates(
        first_msg,
        [{"type": "memory_update", "action": "remember", "scope": "user", "key": "city", "value": "Cairo"}],
    )

    # 2. Fresh session after restart has no group_info and receives a LID-only DM/group message (no SenderAlt).
    restarted, sent = _make_platform(group_info=None)
    lid_only = _group_event(
        msg_id="WA-P2",
        sender_user="11223344556677",
        sender_server="lid",
        sender_alt_user="",
        sender_alt_server="",
        pushname="Nora",
        text="back after restart",
    )
    restored_msg = await restarted.ingest_event_message(lid_only)
    assert restored_msg.from_user and restored_msg.from_user.id == "201111111111@s.whatsapp.net"
    assert "city: Cairo" in await load_learned_memory_context(restored_msg)

    # Outgoing reply still preserves the incoming routing LID for WhatsApp quote validation.
    await restarted.reply_to_message(restored_msg, "welcome back @201111111111")
    _, outgoing = sent[-1]
    assert outgoing.extendedTextMessage.contextInfo.participant == "11223344556677@lid"
    assert list(outgoing.extendedTextMessage.contextInfo.mentionedJID) == ["11223344556677@lid"]

    # 3. Same display name on an unlinked LID never merges automatically.
    stranger_event = _group_event(
        msg_id="WA-P3",
        sender_user="77777777777777",
        sender_server="lid",
        sender_alt_user="",
        sender_alt_server="",
        pushname="Nora",
        text="same display name",
    )
    stranger_msg = await restarted.ingest_event_message(stranger_event)
    assert stranger_msg.from_user and stranger_msg.from_user.id == "77777777777777@lid"
    assert "Cairo" not in await load_learned_memory_context(stranger_msg)

    # 4. Explicit verified link added while running takes effect on the next message without restart.
    link_identity("whatsapp", "77777777777777@lid", "201111111111@s.whatsapp.net", source="manual")
    second_lid_msg = await restarted.ingest_event_message(
        _group_event(
            msg_id="WA-P4",
            sender_user="77777777777777",
            sender_server="lid",
            sender_alt_user="",
            sender_alt_server="",
            pushname="Nora",
            text="linked now",
        )
    )
    assert second_lid_msg.from_user and second_lid_msg.from_user.id == "201111111111@s.whatsapp.net"
    assert "city: Cairo" in await load_learned_memory_context(second_lid_msg)


def test_whatsapp_history_sync_persists_phone_to_lid_mappings(memory_archive) -> None:
    from shin_ai.utils.identity_links import resolve_identity

    platform, _ = _make_platform(group_info=None)
    sync_event = SimpleNamespace(
        Data=SimpleNamespace(
            phoneNumberToLidMappings=[
                SimpleNamespace(pnJID="201234567890@s.whatsapp.net", lidJID="45776516415716@lid"),
            ],
            pushnames=[],
            conversations=[],
        )
    )
    summary = platform.ingest_history_sync(sync_event)
    assert summary["mappings"] == 1
    assert resolve_identity("whatsapp", "45776516415716@lid") == "201234567890@s.whatsapp.net"
