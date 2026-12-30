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
async def test_viewer_scope_isolates_dms_untyped_collisions_and_neighbors(memory_archive):
    memory_archive.insert(
        [
            _mem("own-dm", 1000, "99", "PRIVATE", user="sam"),
            _mem("own-legacy-nbr", 1001, "99"),
            _mem("other-dm", 1002, "101", "PRIVATE", user="sam"),
            _mem("other-bot", 1003, "102", "BOT", user="sam"),
            _mem("other-channel", 1004, "103", "CHANNEL", user="sam"),
            _mem("other-untyped", 1005, "104", user="sam"),
            _mem("dc-same-id-dm", 1006, "99", "PRIVATE", "discord", "sam"),
            _mem("dc-group", 1007, "500", "GROUP", "discord", "sam"),
            _mem("tg-supergroup", 1008, "-1001", "SUPERGROUP", user="sam"),
            _mem("tg-forum", 1009, "-1002", "FORUM", user="sam"),
            _mem("wa-dm", 1010, "2012@s.whatsapp.net", "PRIVATE", "whatsapp", "w"),
            _mem("ops-group", 2000, kind="GROUP", chat_title="Ops"),
            _mem("ops-dm", 2001, "300", "PRIVATE", chat_title="Ops"),
        ]
    )
    tg, other = ("telegram", 99), ("telegram", 20)
    own = await _lookup(usernames=["sam"], chat_scope=tg, viewer_scope=tg, include_surrounding=True)
    assert [r["text"] for r in own["results"]] == ["own-dm"]
    assert [r["text"] for r in own["results"][0]["surrounding_interactions"]] == ["own-legacy-nbr"]

    cross = await _lookup(usernames=["sam"], all_chats=True, viewer_scope=tg, limit=8)
    assert {r["text"] for r in cross["results"]} == {"own-dm", "dc-group", "tg-supergroup", "tg-forum"}

    dc = await _lookup(platform="discord", usernames=["sam"], viewer_scope=tg)
    assert [r["text"] for r in dc["results"]] == ["dc-group"]

    wa = await _lookup(usernames=["w"], viewer_scope=("whatsapp", "2012:12@s.whatsapp.net"))
    assert [r["text"] for r in wa["results"]] == ["wa-dm"]

    assert (await _lookup(chat_scope=tg, viewer_scope=other))["results"] == []
    assert (await _lookup(all_chats=True, chat_scope=other, viewer_scope=other))["results"] == []

    ops = await _lookup(chat_titles=["Ops"], viewer_scope=other, include_surrounding=True)
    assert [r["text"] for r in ops["results"]] == ["ops-group"]
    assert ops["results"][0]["surrounding_interactions"] == []


@pytest.mark.asyncio
async def test_semantic_recall_rejects_stale_hits_cooldown_and_untyped_neighbors(memory_archive, monkeypatch):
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
    res = await _lookup(keywords="topic", chat_scope=chat, viewer_scope=chat, include_surrounding=True)
    assert [r["text"] for r in res["results"]] == ["public-group"]
    assert [r["text"] for r in res["results"][0]["surrounding_interactions"]] == [
        "earlier-visible",
        "group-public-nbr",
    ]
    assert "should" not in index.search.await_args_list[0].args[1]
    assert {"is_empty": {"key": "chat_type"}} in index.search.await_args_list[1].args[1]["should"]

    monkeypatch.setattr(memory_lookup, "get_index", lambda: SimpleNamespace(available=False))
    cooldown = await _lookup(keywords="topic", usernames=["sam"], all_chats=True, viewer_scope=chat)
    assert [r["text"] for r in cooldown["results"]] == ["public-group"]
    assert memory_index._FIELDS["chat_type"] == "keyword"
    assert memory_index._payload(_mem("a", 1, kind="GROUP"))["chat_type"] == "GROUP"
    assert "chat_type" not in memory_index._payload(_mem("b", 1))


@pytest.mark.asyncio
async def test_legacy_dm_hits_cannot_fill_the_first_page_of_group_recall(memory_archive, monkeypatch):
    vector = np.array([1.0, 0.0], dtype="<f4").tobytes()
    records = [_mem(f"dm-{i}", i, "99", "PRIVATE", vec=vector) for i in range(24)]
    records.append(_mem("visible", 25, "77", "GROUP", vec=vector))
    memory_archive.insert(records)

    async def search(query, where, limit, *, spec):
        return [(record.id, 1.0) for record in records[:limit]]

    index = SimpleNamespace(available=True, ensure_search_collection=AsyncMock(), search=search)
    embed = SimpleNamespace(encode_query=AsyncMock(return_value=np.array([1.0, 0.0])))
    monkeypatch.setattr(memory_lookup, "get_index", lambda: index)
    monkeypatch.setattr(memory_lookup, "get_embedding_service", lambda: embed)
    result = await _lookup(keywords="topic", all_chats=True, viewer_scope=("telegram", 55))
    assert [row["text"] for row in result["results"]] == ["visible"]
    embed.encode_query.assert_awaited_once()
