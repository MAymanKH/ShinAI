import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from shin_ai.services import memory_index
from shin_ai.utils import memory_lookup
from shin_ai.utils.db import Memory


def _mem(key, ts, chat=None, kind=None, platform="telegram", user=None, vec=None, **extra):
    meta = {"platform": platform, "timestamp": ts, **extra}
    for field, val in (("chat_id", chat), ("chat_type", kind), ("username", user)):
        if val is not None:
            meta[field] = val
    return Memory(key, key, meta, "p", vec)


async def _lookup(**kwargs) -> dict:
    return json.loads(await memory_lookup.memory_lookup_tool(**kwargs))


@pytest.mark.asyncio
async def test_cross_chat_lookup_includes_dms_groups_legacy_untyped_and_chat_type(memory_archive):
    memory_archive.insert(
        [
            _mem("own-dm", 1000, "99", "PRIVATE", user="sam"),
            _mem("own-legacy-nbr", 1001, "99"),
            _mem("other-dm", 1002, "101", "PRIVATE", user="sam"),
            _mem("other-untyped", 1005, "104", user="sam"),
            _mem("dc-dm", 1006, "99", "PRIVATE", "discord", "sam"),
            _mem("dc-group", 1007, "500", "GROUP", "discord", "sam"),
            _mem("tg-supergroup", 1008, "-1001", "SUPERGROUP", user="sam"),
            _mem("tg-forum", 1009, "-1002", "FORUM", user="sam"),
            _mem("wa-dm", 1010, "2012@s.whatsapp.net", "PRIVATE", "whatsapp", "w"),
            _mem("ops-group", 2000, "200", "GROUP", chat_title="Ops"),
            _mem("ops-dm", 2001, "300", "PRIVATE", chat_title="Ops"),
        ]
    )
    tg, other = ("telegram", 99), ("telegram", 20)

    # Current-chat lookup prefers the current chat when matches exist.
    own = await _lookup(usernames=["sam"], chat_scope=tg, include_surrounding=True)
    assert [r["text"] for r in own["results"]] == ["own-dm"]
    assert own["results"][0]["chat_type"] == "PRIVATE"
    assert [r["text"] for r in own["results"][0]["surrounding_interactions"]] == ["own-legacy-nbr"]

    # Explicit all_chats=True searches across DMs, groups, and untyped legacy records.
    cross = await _lookup(usernames=["sam"], all_chats=True, limit=8)
    assert {r["text"] for r in cross["results"]} == {
        "own-dm",
        "other-dm",
        "other-untyped",
        "dc-dm",
        "dc-group",
        "tg-supergroup",
        "tg-forum",
    }

    # Platform filter includes both DMs and groups on that platform.
    dc = await _lookup(platform="discord", usernames=["sam"])
    assert {r["text"] for r in dc["results"]} == {"dc-dm", "dc-group"}

    # Fallback from an unrelated group finds a user's DM memories.
    wa = await _lookup(usernames=["w"], chat_scope=other)
    assert [r["text"] for r in wa["results"]] == ["wa-dm"]
    assert wa["results"][0]["chat_type"] == "PRIVATE"

    # Explicit all_chats=True with no other filters still returns empty rather than dumping the DB.
    assert (await _lookup(all_chats=True, chat_scope=other))["results"] == []

    # Title lookup includes both groups and DMs with chat_type labeled.
    ops = await _lookup(chat_titles=["Ops"])
    assert {r["text"] for r in ops["results"]} == {"ops-group", "ops-dm"}
    assert {r["chat_type"] for r in ops["results"]} == {"GROUP", "PRIVATE"}


@pytest.mark.asyncio
async def test_semantic_cross_chat_fallback_returns_dms_and_untyped_neighbors(memory_archive, monkeypatch):
    vec = np.array([1.0, 0.0], dtype="<f4").tobytes()
    memory_archive.insert(
        [
            _mem("private-dm", 2000, "99", "PRIVATE", user="sam", vec=vec),
            _mem("legacy-other", 2001, "88", user="sam", vec=vec),
            _mem("earlier-visible", 1999, "77", "GROUP", vec=vec),
            _mem("group-legacy-nbr", 2001, "77", vec=vec),
            _mem("public-group", 2002, "77", "GROUP", user="sam", vec=vec),
            _mem("group-public-nbr", 2003, "77", "GROUP", vec=vec),
        ]
    )
    hits = [("private-dm", 1.0), ("legacy-other", 0.99), ("public-group", 0.95)]
    index = SimpleNamespace(
        available=True, ensure_search_collection=AsyncMock(), search=AsyncMock(return_value=hits)
    )
    embed = SimpleNamespace(encode_query=AsyncMock(return_value=np.array([1.0, 0.0])))
    monkeypatch.setattr(memory_lookup, "get_index", lambda: index)
    monkeypatch.setattr(memory_lookup, "get_embedding_service", lambda: embed)
    chat = ("telegram", 55)
    res = await _lookup(keywords="topic", chat_scope=chat, include_surrounding=True)
    assert {r["text"] for r in res["results"]} == {"private-dm", "legacy-other", "public-group"}
    group_hit = next(r for r in res["results"] if r["text"] == "public-group")
    assert [r["text"] for r in group_hit["surrounding_interactions"]] == [
        "group-legacy-nbr",
        "group-public-nbr",
    ]
    # First call scopes to current chat; fallback searches without visibility restriction.
    assert index.search.await_args_list[0].args[1] is not None
    assert index.search.await_args_list[1].args[1] is None

    monkeypatch.setattr(memory_lookup, "get_index", lambda: SimpleNamespace(available=False))
    cooldown = await _lookup(keywords="topic", usernames=["sam"], all_chats=True)
    assert {r["text"] for r in cooldown["results"]} == {"private-dm", "legacy-other", "public-group"}
    assert memory_index._FIELDS["chat_type"] == "keyword"
    assert memory_index._payload(_mem("a", 1, kind="GROUP"))["chat_type"] == "GROUP"
    assert "chat_type" not in memory_index._payload(_mem("b", 1))


@pytest.mark.asyncio
async def test_topic_search_widens_before_settling_for_a_name_match(memory_archive, monkeypatch):
    vec = np.array([1.0, 0.0], dtype="<f4").tobytes()
    memory_archive.insert(
        [
            _mem("lunch", 2000, "20", "GROUP", user="sam", vec=vec),
            _mem("telescope", 1000, "30", "GROUP", user="sam", vec=vec),
        ]
    )
    index = SimpleNamespace(
        available=True,
        ensure_search_collection=AsyncMock(),
        search=AsyncMock(side_effect=[[], [("telescope", 1.0)], [], []]),
    )
    embed = SimpleNamespace(encode_query=AsyncMock(return_value=np.array([1.0, 0.0])))
    monkeypatch.setattr(memory_lookup, "get_index", lambda: index)
    monkeypatch.setattr(memory_lookup, "get_embedding_service", lambda: embed)

    filters = dict(usernames=["sam"], chat_scope=("telegram", 20))
    found = await _lookup(keywords="telescope", **filters)
    assert [r["text"] for r in found["results"]] == ["telescope"]
    embed.encode_query.assert_awaited_once_with("telescope")
    index.ensure_search_collection.assert_awaited_once()

    missing = await _lookup(keywords="surfing", **filters)
    assert missing["results"] == []

    index.available = False
    offline = await _lookup(keywords="surfing", **filters)
    assert [r["text"] for r in offline["results"]] == ["lunch"]
    assert "keywords" in offline["warning"]
