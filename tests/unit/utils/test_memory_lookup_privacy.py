import json
from contextlib import nullcontext

import httpx
import pytest

from shin_ai.services import memory_index
from shin_ai.settings import MemorySettings
from shin_ai.utils import memory_lookup
from shin_ai.utils.db import Memory
from shin_ai.utils.memory_lookup_filters import (
    _NON_PUBLIC_CHAT_TYPE_VALUES,
    combine_memory_filters,
    is_memory_visible,
    memory_chat_filter,
    memory_visibility_filter,
    qdrant_visibility_filter,
    same_chat_scope,
    sql_filter,
)


@pytest.mark.parametrize(
    ("metadata", "viewer_scope", "expected"),
    [
        ({"platform": "telegram", "chat_id": "20", "chat_type": "PRIVATE"}, ("telegram", 20), True),
        ({"platform": "telegram", "chat_id": "20"}, ("telegram", 20), True),
        ({"platform": "telegram", "chat_id": "99", "chat_type": "PRIVATE"}, ("telegram", 20), False),
        ({"platform": "telegram", "chat_id": "99", "chat_type": "BOT"}, ("telegram", 20), False),
        ({"platform": "telegram", "chat_id": "99", "chat_type": "CHANNEL"}, ("telegram", 20), False),
        ({"platform": "telegram", "chat_id": "99", "chat_type": "MONOFORUM"}, ("telegram", 20), False),
        ({"platform": "telegram", "chat_id": "99", "chat_type": "Unknown"}, ("telegram", 20), False),
        ({"platform": "telegram", "chat_id": "99", "chat_type": ""}, ("telegram", 20), False),
        ({"platform": "telegram", "chat_id": "99"}, ("telegram", 20), False),
        ({"platform": "discord", "chat_id": "20", "chat_type": "PRIVATE"}, ("telegram", 20), False),
        ({"platform": "discord", "chat_id": "77", "chat_type": "GROUP"}, ("telegram", 20), True),
        ({"platform": "telegram", "chat_id": "-1001", "chat_type": "SUPERGROUP"}, ("telegram", 20), True),
        ({"platform": "telegram", "chat_id": "-1002", "chat_type": "FORUM"}, ("telegram", 20), True),
        ({"platform": "telegram", "chat_id": "-1003", "chat_type": "group"}, ("telegram", 20), True),
        (
            {"platform": "whatsapp", "chat_id": "201234567890@s.whatsapp.net", "chat_type": "PRIVATE"},
            ("whatsapp", "201234567890:12@s.whatsapp.net"),
            True,
        ),
        ({"platform": "telegram", "chat_id": "20", "chat_type": "PRIVATE"}, ("", ""), False),
        ({"platform": "telegram", "chat_id": "77", "chat_type": "GROUP"}, ("", ""), True),
        ({"platform": "telegram", "chat_id": "99", "chat_type": "PRIVATE"}, None, True),
    ],
)
def test_is_memory_visible_enforces_current_chat_and_public_groups(metadata, viewer_scope, expected):
    assert is_memory_visible(metadata, viewer_scope) is expected


def test_visibility_filters_and_sqlite_query_plans(memory_archive, monkeypatch):
    # Current-chat filter preserves the composite chat index without redundant OR predicates.
    current_predicate, current_args = sql_filter(memory_chat_filter("telegram", 20))
    with memory_archive.connect() as db:
        plan = " ".join(
            row[3]
            for row in db.execute(
                f"EXPLAIN QUERY PLAN SELECT document, metadata, rowid FROM memories "
                f"WHERE {current_predicate} ORDER BY timestamp DESC, rowid DESC LIMIT 4",
                current_args,
            )
        )
    assert "USING INDEX chat" in plan

    # Cross-chat candidate verification stays primary-key bound under visibility predicates.
    public_meta = {"platform": "telegram", "chat_id": "77", "chat_type": "GROUP", "timestamp": 1200}
    memory_archive.insert(Memory(str(i), "doc", public_meta, "", bytes(8)) for i in range(2000))
    memory_archive.insert(
        [
            Memory(
                "own-dm",
                "own-dm",
                {"platform": "telegram", "chat_id": "20", "chat_type": "PRIVATE", "timestamp": 1200},
                "",
                bytes(8),
            ),
            Memory(
                "other-dm",
                "other-dm",
                {"platform": "telegram", "chat_id": "99", "chat_type": "PRIVATE", "timestamp": 1200},
                "",
                bytes(8),
            ),
            Memory(
                "legacy-other",
                "legacy-other",
                {"platform": "telegram", "chat_id": "88", "timestamp": 1200},
                "",
                bytes(8),
            ),
        ]
    )
    where = memory_visibility_filter(("telegram", 20))
    with memory_archive.connect() as db:
        db.set_progress_handler(lambda: 1, 2000)
        monkeypatch.setattr(memory_archive, "connect", lambda: nullcontext(db))
        rows = memory_archive.candidates(["1", "1999", "own-dm", "other-dm", "legacy-other"], where)
    assert set(rows) == {"1", "1999", "own-dm"}

    assert same_chat_scope(("Telegram", 20), ("telegram", "20")) is True
    assert same_chat_scope(("telegram", 20), ("telegram", 99)) is False
    assert same_chat_scope(("telegram", ""), ("telegram", "")) is False
    assert combine_memory_filters(None, None) is None
    assert qdrant_visibility_filter(("telegram", "")) == {
        "must_not": [{"key": "chat_type", "match": {"any": sorted(_NON_PUBLIC_CHAT_TYPE_VALUES)}}]
    }


@pytest.mark.asyncio
async def test_viewer_scope_overrides_mismatched_chat_scope_and_blocks_title_fallback_neighbors(
    memory_archive,
):
    memory_archive.insert(
        [
            Memory(
                "dm-99",
                "Secret in 99",
                {"platform": "telegram", "chat_id": "99", "chat_type": "PRIVATE", "timestamp": 1000},
                "",
            ),
            Memory(
                "public-no-id",
                "Public title-only record",
                {"platform": "telegram", "chat_title": "Ops", "chat_type": "GROUP", "timestamp": 2000},
                "",
            ),
            Memory(
                "private-same-title",
                "Private Ops DM",
                {
                    "platform": "telegram",
                    "chat_id": "300",
                    "chat_title": "Ops",
                    "chat_type": "PRIVATE",
                    "timestamp": 2001,
                },
                "",
            ),
        ]
    )

    # Mismatched chat_scope cannot widen access past viewer_scope.
    blocked = json.loads(
        await memory_lookup.memory_lookup_tool(
            chat_scope=("telegram", 99),
            viewer_scope=("telegram", 20),
        )
    )
    assert blocked["results"] == []

    # all_chats=True without any other query filters returns empty instead of dumping public rows.
    empty_dump = json.loads(
        await memory_lookup.memory_lookup_tool(
            all_chats=True,
            chat_scope=("telegram", 20),
            viewer_scope=("telegram", 20),
        )
    )
    assert empty_dump["results"] == []

    # Neighbor fallback via chat_title cannot pull a private DM into surrounding_interactions.
    title_lookup = json.loads(
        await memory_lookup.memory_lookup_tool(
            chat_titles=["Ops"],
            viewer_scope=("telegram", 20),
            include_surrounding=True,
        )
    )
    assert [row["text"] for row in title_lookup["results"]] == ["Public title-only record"]
    assert title_lookup["results"][0]["surrounding_interactions"] == []


@pytest.mark.asyncio
async def test_qdrant_index_adds_chat_type_index_without_rebuild_and_preserves_legacy_payloads(tmp_path):
    created_indexes: list[dict] = []

    async def server(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            legacy_schema = {k: v for k, v in memory_index._FIELDS.items() if k != "chat_type"}
            return httpx.Response(
                200,
                json={
                    "result": {
                        "config": {"params": {"vectors": {"size": 2, "distance": "Cosine"}}},
                        "payload_schema": legacy_schema,
                    }
                },
            )
        if request.method == "PUT" and request.url.path.endswith("/index"):
            created_indexes.append(json.loads(request.content))
            return httpx.Response(200, json={"result": {"status": "completed"}})
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    index = memory_index.QdrantIndex(
        MemorySettings(tmp_path / "m.sqlite3", "http://test", "memories", 1),
        transport=httpx.MockTransport(server),
    )
    async with index.client:
        await index.ensure_collection(2)

    assert created_indexes == [{"field_name": "chat_type", "field_schema": "keyword"}]
    assert memory_index._payload(Memory("a", "d", {"chat_type": "GROUP"}, "p"))["chat_type"] == "GROUP"
    assert "chat_type" not in memory_index._payload(Memory("b", "d", {"platform": "telegram"}, "p"))
