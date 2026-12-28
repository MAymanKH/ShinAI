"""Regression tests for ChatHistoryStore lifecycle, concurrency, pruning, and legacy migration."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
from pathlib import Path

import pytest

from shin_ai.services import history_store
from shin_ai.services.history_store import ChatHistoryStore


def _entry(msg_id: int | str, text: str = "hi", *, platform: str = "telegram", ts: float = 1_000.0) -> dict:
    return {
        "platform": platform,
        "msg_id": msg_id,
        "user_id": 10,
        "user_name": "Alex",
        "text": text,
        "media_types": (),
        "reply_to_id": None,
        "reply_to_user_id": None,
        "mentioned_users": [],
        "timestamp": ts,
    }


def _seed_legacy_db(db_path: Path, rows: list[tuple[str, str, int | None, float, float, dict]]) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE chat_context_chats (
                storage_key TEXT PRIMARY KEY,
                platform TEXT NOT NULL,
                updated_at REAL NOT NULL
            );
            CREATE INDEX idx_chat_context_chats_updated ON chat_context_chats(updated_at DESC);
            CREATE TABLE chat_context_messages (
                storage_key TEXT NOT NULL,
                msg_id TEXT NOT NULL,
                numeric_id INTEGER,
                timestamp REAL NOT NULL,
                recorded_at REAL NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (storage_key, msg_id)
            );
            CREATE INDEX idx_chat_context_messages_order
                ON chat_context_messages(storage_key, timestamp DESC, recorded_at DESC);
            """
        )
        seen_chats: dict[str, tuple[str, float]] = {}
        for storage_key, msg_id, num_id, ts, recorded_at, payload in rows:
            platform = str(payload.get("platform") or storage_key.split("|", 1)[0])
            prev = seen_chats.get(storage_key)
            if prev is None or recorded_at > prev[1]:
                seen_chats[storage_key] = (platform, recorded_at)
            conn.execute(
                "INSERT INTO chat_context_messages VALUES (?, ?, ?, ?, ?, ?)",
                (storage_key, msg_id, num_id, ts, recorded_at, json.dumps(payload)),
            )
        for storage_key, (platform, updated_at) in seen_chats.items():
            conn.execute(
                "INSERT INTO chat_context_chats VALUES (?, ?, ?)",
                (storage_key, platform, updated_at),
            )


@pytest.mark.asyncio
async def test_run_async_concurrent_with_close_never_raises_runtime_error() -> None:
    for iteration in range(10):
        store = ChatHistoryStore(None, max_chats=4, messages_per_chat=10)
        tasks = [
            asyncio.create_task(
                store.run_async(store.upsert, "tg_1", [_entry(i, f"msg-{iteration}-{i}", ts=1_000.0 + i)])
            )
            for i in range(6)
        ]
        tasks.append(asyncio.create_task(asyncio.to_thread(store.close)))
        tasks.append(asyncio.create_task(store.run_async(store.load_messages, "tg_1")))
        results = await asyncio.gather(*tasks)
        assert len(results) == 8
        assert await store.run_async(store.load_messages, "tg_1") is None


@pytest.mark.asyncio
async def test_replacing_store_inside_event_loop_closes_stale_off_loop(tmp_path, override_settings) -> None:
    path1 = tmp_path / "one.sqlite3"
    path2 = tmp_path / "two.sqlite3"
    override_settings(history_store, "runtime", context_database_path=path1)
    first = history_store.get_history_store()

    started = threading.Event()
    release = threading.Event()

    def hold_worker():
        started.set()
        return release.wait(timeout=3)

    busy = asyncio.create_task(first.run_async(hold_worker))
    try:
        assert await asyncio.to_thread(started.wait, 2)
        write = asyncio.create_task(first.run_async(first.upsert, "chat", [_entry(1)]))
        await asyncio.sleep(0)
        override_settings(history_store, "runtime", context_database_path=path2)
        second = history_store.get_history_store()
        assert second is not first
        assert await first.run_async(first.load_messages, "chat") is None
        assert not busy.done()
    finally:
        release.set()
    assert await busy
    assert await write == 1
    await history_store.close_chat_context_store()
    with sqlite3.connect(path1) as db:
        assert db.execute("SELECT msg_id FROM chat_history_messages").fetchall() == [("1",)]


def test_prune_chat_deletes_expired_rows_before_enforcing_messages_per_chat_cap() -> None:
    now = [1_000.0]
    store = ChatHistoryStore(
        None,
        max_chats=4,
        messages_per_chat=2,
        retention_seconds=60.0,
        clock=lambda: now[0],
    )
    try:
        # Insert an expired row with a HIGHER numeric_id (30) first.
        store.upsert("tg_1", [_entry(30, "will expire", ts=1_000.0)])
        now[0] = 1_070.0  # cutoff = 1010 -> #30 (recorded_at=1000) is expired!
        # Now insert two valid rows (#10 and #20) with LOWER numeric_ids.
        store.upsert(
            "tg_1",
            [
                _entry(10, "valid ten", ts=1_070.0),
                _entry(20, "valid twenty", ts=1_071.0),
            ],
        )
        loaded = store.load_messages("tg_1")
        assert [m["msg_id"] for m in loaded] == [10, 20]
    finally:
        store.close()


def test_two_instance_legacy_migration_is_idempotent_under_contention(tmp_path) -> None:
    db_path = tmp_path / "contended_legacy.sqlite3"
    _seed_legacy_db(
        db_path,
        [
            (
                "telegram|telegram:credA_-1001",
                "10",
                10,
                9_900.0,
                9_900.0,
                _entry(10, "migrated ok", platform="telegram", ts=9_900.0),
            ),
        ],
    )

    barrier = threading.Barrier(2)
    errors: list[BaseException] = []
    results: list[list[dict]] = []
    lock = threading.Lock()

    def worker() -> None:
        store = ChatHistoryStore(
            db_path,
            max_chats=10,
            messages_per_chat=100,
            retention_seconds=1_000.0,
            clock=lambda: 10_000.0,
        )
        try:
            barrier.wait(timeout=5.0)
            loaded = store.load_messages("telegram:credA_-1001")
            with lock:
                results.append(loaded)
        except BaseException as exc:
            with lock:
                errors.append(exc)
        finally:
            store.close()

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert errors == []
    assert len(results) == 2
    assert all([m["msg_id"] for m in loaded] == [10] for loaded in results)

    # Reopening after both workers finished must not repeat the migration.
    reopened = ChatHistoryStore(db_path, max_chats=10, messages_per_chat=100, clock=lambda: 10_000.0)
    try:
        assert [m["msg_id"] for m in reopened.load_messages("telegram:credA_-1001")] == [10]
    finally:
        reopened.close()


def test_legacy_migration_drops_discord_rows_without_migrating(tmp_path) -> None:
    db_path = tmp_path / "legacy_with_discord.sqlite3"
    discord_secret = "DISCORD_LEGACY_PLAINTEXT_SECRET_42"
    _seed_legacy_db(
        db_path,
        [
            (
                "telegram|telegram:credA_-1001",
                "10",
                10,
                9_900.0,
                9_900.0,
                _entry(10, "keep telegram", platform="telegram", ts=9_900.0),
            ),
            (
                "whatsapp|whatsapp:credW_120363@g.us",
                "WA-1",
                None,
                9_950.0,
                9_950.0,
                _entry("WA-1", "keep whatsapp", platform="whatsapp", ts=9_950.0),
            ),
            (
                "discord|discord:credD_555",
                "77",
                77,
                9_960.0,
                9_960.0,
                _entry(77, discord_secret, platform="discord", ts=9_960.0),
            ),
        ],
    )

    store = ChatHistoryStore(
        db_path,
        max_chats=10,
        messages_per_chat=100,
        retention_seconds=1_000.0,
        clock=lambda: 10_000.0,
    )
    try:
        assert [m["msg_id"] for m in store.load_messages("telegram:credA_-1001")] == [10]
        assert [m["msg_id"] for m in store.load_messages("whatsapp:credW_120363@g.us")] == ["WA-1"]
        assert store.load_messages("discord:credD_555") == []
        assert store.chat_count() == 2
    finally:
        store.close()

    assert discord_secret.encode("utf-8") not in db_path.read_bytes()


def test_media_descriptors_enforce_bounds_retention_overwrite_and_deletions() -> None:
    now = [1_000.0]
    store = ChatHistoryStore(
        None,
        max_chats=2,
        messages_per_chat=2,
        retention_seconds=100.0,
        clock=lambda: now[0],
    )
    try:
        # Oversized and empty descriptors are rejected cleanly.
        assert store.save_media_descriptors("chat_a", [("m0", b""), ("big", b"x" * 20_000)]) == 0
        assert store.load_media_descriptor("chat_a", "big") is None

        # Per-chat messages_per_chat cap keeps only the newest 2 descriptors.
        assert store.save_media_descriptors("chat_a", [("m1", b"d1")]) == 1
        now[0] = 1_010.0
        assert store.save_media_descriptors("chat_a", [("m2", b"d2")]) == 1
        now[0] = 1_020.0
        assert store.save_media_descriptors("chat_a", [("m3", b"d3")]) == 1
        assert store.load_media_descriptor("chat_a", "m1") is None
        assert store.load_media_descriptor("chat_a", "m2") == b"d2"
        assert store.load_media_descriptor("chat_a", "m3") == b"d3"

        # overwrite=False preserves existing richer descriptors; overwrite=True replaces them.
        assert store.save_media_descriptors("chat_a", [("m2", b"quoted")], overwrite=False) == 0
        assert store.load_media_descriptor("chat_a", "m2") == b"d2"
        assert store.save_media_descriptors("chat_a", [("m2", b"full")], overwrite=True) == 1
        assert store.load_media_descriptor("chat_a", "m2") == b"full"

        # Confirmed deletions remove matching media descriptors too.
        store.reconcile_and_load("chat_a", [], delete_ids=("m2",))
        assert store.load_media_descriptor("chat_a", "m2") is None

        # Global max_chats cap evicts the oldest chat's media descriptors.
        now[0] = 1_030.0
        store.save_media_descriptors("chat_b", [("b1", b"db1")])
        now[0] = 1_040.0
        store.save_media_descriptors("chat_c", [("c1", b"dc1")])
        assert store.load_media_descriptor("chat_a", "m3") is None
        assert store.load_media_descriptor("chat_b", "b1") == b"db1"
        assert store.load_media_descriptor("chat_c", "c1") == b"dc1"

        # Retention expiry hides expired descriptors on load.
        now[0] = 1_200.0
        assert store.load_media_descriptor("chat_b", "b1") is None
        assert store.load_media_descriptor("chat_c", "c1") is None
    finally:
        store.close()
