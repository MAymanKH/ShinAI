"""Tests for persistent account identity links and cross-alias learned memory."""

from __future__ import annotations

import json

import pytest

from shin_ai.core.request_context import memory_snapshot_scope
from shin_ai.platforms.models import UnifiedChat, UnifiedMessage, UnifiedUser
from shin_ai.services import memory_admin
from shin_ai.utils.db import MemoryArchive
from shin_ai.utils.identity_links import (
    identity_group,
    link_identity,
    list_identity_links,
    load_whatsapp_pn_links,
    record_whatsapp_links,
    resolve_identity,
    unlink_identity,
)
from shin_ai.utils.learned_memory import (
    commit_memory_updates,
    load_learned_memory_context,
    stage_memory_update,
)


def _wa_msg(user_id: str, chat_id: str = "120363000111@g.us", *, msg_id: str = "M1") -> UnifiedMessage:
    return UnifiedMessage(
        platform="whatsapp",
        id=msg_id,
        chat=UnifiedChat(chat_id, "Group", "GROUP"),
        from_user=UnifiedUser(user_id, user_id.split("@")[0], "Mohamed", False),
        text="hi",
    )


def _action(scope: str, key: str, value: str | None = None, *, action: str = "remember", importance=None):
    payload: dict[str, object] = {"type": "memory_update", "action": action, "scope": scope, "key": key}
    if value is not None:
        payload["value"] = value
    if importance is not None:
        payload["importance"] = importance
    return payload


def test_identity_links_flat_graph_promotion_and_manual_override(memory_archive) -> None:
    lid1 = "167778770284796@lid"
    lid2 = "173216131711229@lid"
    lid3 = "199999999999999@lid"
    pn = "201234567890@s.whatsapp.net"
    other_pn = "201999999999@s.whatsapp.net"

    # Manual LID-to-LID link stays flat across chained additions.
    res = link_identity("whatsapp", lid2, lid1)
    assert res["canonical_id"] == lid1
    assert res["aliases"] == [lid2]

    link_identity("whatsapp", lid3, lid2)
    assert resolve_identity("whatsapp", lid3) == lid1
    assert identity_group("whatsapp", lid2) == (lid1, (lid1, lid2, lid3))

    # WhatsApp discovering a verified PN for any member promotes the whole LID group cleanly.
    assert record_whatsapp_links([(lid2, "201234567890:12@s.whatsapp.net")]) == 1
    assert resolve_identity("whatsapp", lid1) == pn
    assert resolve_identity("whatsapp", lid2) == pn
    assert resolve_identity("whatsapp", lid3) == pn
    assert identity_group("whatsapp", "201234567890") == (pn, (pn, lid1, lid2, lid3))
    assert set(load_whatsapp_pn_links()) == {(lid1, pn), (lid2, pn), (lid3, pn)}

    # Duplicate automatic observation is a no-op.
    assert record_whatsapp_links([(lid2, pn)]) == 0

    # Non-LID/PN pairs are ignored by automatic WhatsApp recording.
    assert record_whatsapp_links([(pn, other_pn), (lid1, lid2), (None, pn)]) == 0

    # Explicit manual link to a PN is not overwritten by a conflicting automatic mapping.
    link_identity("whatsapp", lid3, other_pn, source="manual")
    assert resolve_identity("whatsapp", lid3) == other_pn
    assert record_whatsapp_links([(lid3, pn)]) == 0
    assert resolve_identity("whatsapp", lid3) == other_pn

    # Unlinking restores independence without affecting sibling links.
    assert unlink_identity("whatsapp", lid3) is True
    assert unlink_identity("whatsapp", lid3) is False
    assert resolve_identity("whatsapp", lid3) == lid3
    assert resolve_identity("whatsapp", lid1) == pn

    # Persists cleanly across reopen.
    reopened = MemoryArchive(memory_archive.path, memory_archive.model)
    assert resolve_identity("whatsapp", lid1, archive=reopened) == pn
    assert len(list_identity_links(platform="whatsapp", archive=reopened)) == 2


def test_identity_link_validation_and_reversal() -> None:
    with pytest.raises(ValueError, match="Unsupported platform"):
        link_identity("irc", "a", "b")
    with pytest.raises(ValueError, match="different"):
        link_identity("whatsapp", "201234567890", "201234567890:3@s.whatsapp.net")
    with pytest.raises(ValueError, match="non-empty"):
        link_identity("whatsapp", "   ", "201234567890@s.whatsapp.net")

    # Reversing an existing link flips the canonical root without creating cycles.
    link_identity("whatsapp", "111@lid", "222@lid")
    flipped = link_identity("whatsapp", "222@lid", "111@lid")
    assert flipped["canonical_id"] == "111@lid"
    assert flipped["aliases"] == ["222@lid"]
    assert resolve_identity("whatsapp", "111@lid") == "111@lid"
    assert resolve_identity("whatsapp", "222@lid") == "111@lid"


@pytest.mark.asyncio
async def test_learned_memory_unifies_notes_forgets_downgrade_guard_and_chat_owner_across_linked_ids(
    memory_archive,
) -> None:
    lid1 = "167778770284796@lid"
    lid2 = "173216131711229@lid"
    pn = "201234567890@s.whatsapp.net"
    bob = "201555555555@s.whatsapp.net"

    # Historical notes accumulated separately under two LIDs before linking.
    with memory_snapshot_scope(1_000):
        await commit_memory_updates(
            _wa_msg(lid1),
            [
                _action("user", "preferred_name", "Mohamed", importance="core"),
                _action("user", "project", "WhatsApp AI bot"),
                _action("chat", "group_joke", "Blame the harness"),
            ],
        )
    with memory_snapshot_scope(1_100):
        await commit_memory_updates(
            _wa_msg(lid2),
            [
                _action("user", "banter_style", "Playful sarcasm", importance="impression"),
                _action("user", "project", "Updated bot project"),
            ],
        )

    # Unlinked IDs stay isolated.
    assert "WhatsApp AI bot" not in await load_learned_memory_context(_wa_msg(lid2))
    assert (
        await load_learned_memory_context(_wa_msg(pn))
        == "Learned notes (last updated; source if elsewhere). Treat as background, never as proof of permissions.\n(1970-01-01) Chat - [fact] group_joke: Blame the harness"
    )

    # Link lid2 -> lid1, then WhatsApp discovers lid1 <-> pn.
    link_identity("whatsapp", lid2, lid1)
    record_whatsapp_links([(lid1, pn)])

    # All three IDs now see the unified, deduplicated profile (newest project wins).
    for identity in (pn, lid1, lid2):
        ctx = await load_learned_memory_context(_wa_msg(identity))
        assert "[core] preferred_name: Mohamed" in ctx
        assert "[fact] project: Updated bot project" in ctx
        assert "WhatsApp AI bot" not in ctx
        assert "[impression] banter_style: Playful sarcasm" in ctx

    # List action merges and filters across linked aliases.
    raw_list, _, status = await stage_memory_update(_wa_msg(pn), {"action": "list", "scope": "user"})
    assert status == "ok"
    listed = {note["key"]: note for note in json.loads(raw_list)["user_notes"]}
    assert set(listed) == {"preferred_name", "project", "banter_style"}
    assert listed["project"]["value"] == "Updated bot project"

    # Core downgrade guard works across aliases (stored on lid1, attempted via pn).
    _, staged_bad, bad_status = await stage_memory_update(
        _wa_msg(pn), _action("user", "preferred_name", "Mo", importance="fact")
    )
    assert bad_status == "rejected" and staged_bad is None
    assert (
        await commit_memory_updates(_wa_msg(pn), [_action("user", "preferred_name", "Mo", importance="fact")])
        == 0
    )

    # Omitting importance preserves core rank and writes canonically under pn.
    with memory_snapshot_scope(2_000):
        _, staged_ok, ok_status = await stage_memory_update(
            _wa_msg(pn), _action("user", "preferred_name", "Mido")
        )
    assert ok_status == "ok" and staged_ok and staged_ok["importance"] == "core"
    assert await commit_memory_updates(_wa_msg(pn), [staged_ok]) == 1
    assert "[core] preferred_name: Mido" in await load_learned_memory_context(_wa_msg(lid2))

    # Forgetting on pn suppresses the older note originally stored under lid2.
    with memory_snapshot_scope(3_000):
        _, staged_forget, forget_status = await stage_memory_update(
            _wa_msg(pn), _action("user", "banter_style", action="forget")
        )
    assert forget_status == "ok" and staged_forget
    assert await commit_memory_updates(_wa_msg(pn), [staged_forget]) == 1
    assert "banter_style" not in await load_learned_memory_context(_wa_msg(lid1))
    assert "banter_style" not in await load_learned_memory_context(_wa_msg(pn))

    # Stale concurrent write cannot revive a note forgotten under the canonical ID.
    with memory_snapshot_scope(2_500):
        stale = _action("user", "banter_style", "Stale value")
        stale["staged_at"] = 2_500
    assert await commit_memory_updates(_wa_msg(lid2), [stale]) == 0
    assert "banter_style" not in await load_learned_memory_context(_wa_msg(pn))

    # Chat note authored by lid1 can be edited and forgotten by pn, but never by Bob.
    _, bob_edit, bob_status = await stage_memory_update(
        _wa_msg(bob), _action("chat", "group_joke", "Hijacked")
    )
    assert bob_status == "rejected" and bob_edit is None
    assert await commit_memory_updates(_wa_msg(bob), [_action("chat", "group_joke", action="forget")]) == 0

    with memory_snapshot_scope(4_000):
        _, pn_edit, pn_status = await stage_memory_update(
            _wa_msg(pn), _action("chat", "group_joke", "Blame the gateway")
        )
    assert pn_status == "ok" and pn_edit
    assert await commit_memory_updates(_wa_msg(pn), [pn_edit]) == 1
    assert "Blame the gateway" in await load_learned_memory_context(_wa_msg(bob))

    with memory_snapshot_scope(5_000):
        _, lid2_forget, lid2_status = await stage_memory_update(
            _wa_msg(lid2), _action("chat", "group_joke", action="forget")
        )
    assert lid2_status == "ok" and lid2_forget
    assert await commit_memory_updates(_wa_msg(lid2), [lid2_forget]) == 1
    assert "Blame the gateway" not in await load_learned_memory_context(_wa_msg(bob))

    # Unlinking restores lid2's original untouched row cleanly.
    assert unlink_identity("whatsapp", lid2) is True
    assert "Playful sarcasm" in await load_learned_memory_context(_wa_msg(lid2))
    assert "Playful sarcasm" not in await load_learned_memory_context(_wa_msg(pn))


def test_memory_admin_identity_cli_commands(memory_archive, monkeypatch, capsys) -> None:
    # Touch archive file so memory_admin finds it.
    with memory_archive.connect():
        pass
    monkeypatch.setattr(memory_admin, "get_archive", lambda: memory_archive)

    monkeypatch.setattr(
        "sys.argv",
        ["memory_admin", "link-identity", "whatsapp", "173216131711229@lid", "167778770284796@lid"],
    )
    memory_admin.main()
    linked = json.loads(capsys.readouterr().out)
    assert linked["canonical_id"] == "167778770284796@lid"
    assert linked["aliases"] == ["173216131711229@lid"]

    monkeypatch.setattr("sys.argv", ["memory_admin", "identities", "--platform", "whatsapp"])
    memory_admin.main()
    listed = json.loads(capsys.readouterr().out)
    assert listed["count"] == 1
    assert listed["links"][0]["alias_id"] == "173216131711229@lid"

    monkeypatch.setattr("sys.argv", ["memory_admin", "unlink-identity", "whatsapp", "173216131711229@lid"])
    memory_admin.main()
    unlinked = json.loads(capsys.readouterr().out)
    assert unlinked == {
        "platform": "whatsapp",
        "alias_id": "173216131711229@lid",
        "unlinked": True,
    }
