import asyncio
import time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from bs4 import BeautifulSoup

from shin_ai.handlers import analytics
from shin_ai.services.token_usage import TokenUsageRecord
from shin_ai.utils.db import Memory


@pytest.fixture(autouse=True)
def reset_analytics_cache():
    analytics._analytics_cache = None
    if analytics._analytics_cache_evictor is not None:
        analytics._analytics_cache_evictor.cancel()
        analytics._analytics_cache_evictor = None
    yield
    analytics._analytics_cache = None
    if analytics._analytics_cache_evictor is not None:
        analytics._analytics_cache_evictor.cancel()
        analytics._analytics_cache_evictor = None


def test_all_metadata_streams_lazily_and_closes_cleanly(memory_archive):
    memory_archive.insert(
        [
            Memory("m1", "doc1", {"platform": "telegram", "user_id": "1", "timestamp": 100}, "p1"),
            Memory("m2", "doc2", {"platform": "discord", "user_id": "2", "timestamp": 200}, "p2"),
            Memory("m3", "doc3", {"platform": "whatsapp", "user_id": "3", "timestamp": 300}, "p3"),
        ]
    )

    stream = memory_archive.all_metadata()
    assert not isinstance(stream, list)
    first = next(stream)
    assert first["user_id"] == "1"
    stream.close()

    # Closing mid-stream must release the SQLite cursor/connection so subsequent writes succeed.
    assert memory_archive.insert([Memory("m4", "doc4", {"user_id": "4", "timestamp": 400}, "p4")]) == 1
    assert len(list(memory_archive.all_metadata())) == 4


@pytest.mark.asyncio
async def test_load_analytics_counts_older_records_and_bounds_recent_activity(memory_archive):
    now = int(time.time())
    records = [
        # Historic record older than 1 year (well beyond the 100 latest entries).
        Memory(
            "historic-1",
            "doc",
            {
                "platform": "telegram",
                "user_id": "old_user",
                "username": "elder",
                "chat_id": "old_dm",
                "timestamp": now - 400 * 86400,
                "date_string": "2025-01-01 00:00",
            },
            "p",
        ),
        # Older titled group chat whose title appears before later untitled messages.
        Memory(
            "historic-2",
            "doc",
            {
                "platform": "discord",
                "user_id": "u_old_group",
                "username": "member1",
                "chat_id": "group_1",
                "chat_title": "Founders",
                "timestamp": now - 100 * 86400,
                "date_string": "2026-08-01 00:00",
            },
            "p",
        ),
        # Invalid timestamp record: counts in total and user/chat aggregates, not in time windows.
        Memory(
            "undated",
            "doc",
            {
                "platform": "telegram",
                "user_id": "u_undated",
                "username": "timeless",
                "chat_id": "old_dm",
                "timestamp": "not-a-timestamp",
            },
            "p",
        ),
    ]

    # Add 120 newer records across multiple time windows so historic records fall outside top 100.
    for idx in range(120):
        if idx < 10:
            ts = now - 300 - idx  # within 1h
        elif idx < 30:
            ts = now - 7200 - idx  # within 24h
        elif idx < 60:
            ts = now - 3 * 86400 - idx  # within 7d
        elif idx < 90:
            ts = now - 15 * 86400 - idx  # within 30d
        else:
            ts = now - 60 * 86400 - idx  # within 1y
        records.append(
            Memory(
                f"recent-{idx}",
                "doc",
                {
                    "platform": "discord",
                    "user_id": f"u_{idx % 12}",
                    "username": f"user{idx % 12}",
                    "chat_id": "group_1",
                    "timestamp": ts,
                    "date_string": f"2026-12-01 00:{idx % 60:02d}",
                },
                "p",
            )
        )

    memory_archive.insert(records)
    snapshot = await analytics.load_analytics_data()

    assert "metadatas" not in snapshot
    assert snapshot["total_interactions"] == 123
    assert snapshot["last_1h_interactions"] == 10
    assert snapshot["last_24h_interactions"] == 30
    assert snapshot["last_7d_interactions"] == 60
    assert snapshot["last_30d_interactions"] == 90
    assert snapshot["last_year_interactions"] == 121  # 120 recent + 1 historic (100d ago)

    # Older records beyond the 100-entry recent window still count in exact aggregates and labels.
    assert snapshot["user_counts"][("Telegram", "old_user", "elder")] == 1
    assert snapshot["chat_counts"][("Telegram", "old_dm")] == 2
    assert snapshot["chat_label_by_id"][("Discord", "group_1")] == "Founders"
    assert snapshot["chat_label_by_id"][("Telegram", "old_dm")].startswith("Private with @")

    # Recent activity is strictly bounded to MAX_RECENT_ACTIVITY and ordered newest-first.
    assert len(snapshot["recent_activities"]) == analytics.MAX_RECENT_ACTIVITY
    timestamps = [row["timestamp"] for row in snapshot["recent_activities"]]
    assert timestamps == sorted(timestamps, reverse=True)
    assert all(row["user_id"] != "old_user" for row in snapshot["recent_activities"])

    # Pagination views render cleanly using the bounded snapshot.
    main_text, _ = analytics._render_view(snapshot, "main", 0)
    assert "**Total Interactions:** 123" in main_text
    assert "**Last 1 Hour:** 10" in main_text

    activity_text, _ = analytics._render_view(snapshot, "activity", 4)
    assert "Page 5/5" in activity_text
    assert "Showing 81-100 of 100" in activity_text


@pytest.mark.asyncio
async def test_analytics_cache_reuses_bounded_snapshot_and_auto_evicts(memory_archive, monkeypatch):
    now = int(time.time())
    memory_archive.insert(
        [
            Memory(f"m-{i}", "doc", {"platform": "telegram", "user_id": "1", "timestamp": now - i}, "p")
            for i in range(115)
        ]
    )

    scans = 0
    original = memory_archive.all_metadata

    def counted_stream():
        nonlocal scans
        scans += 1
        return original()

    monkeypatch.setattr(memory_archive, "all_metadata", counted_stream)
    monkeypatch.setattr(analytics, "_ANALYTICS_CACHE_TTL_SECONDS", 0.05)

    first = await analytics.load_analytics_data()
    second = await analytics.load_analytics_data()

    assert first is second
    assert scans == 1
    assert analytics._analytics_cache is not None
    cached_snapshot = analytics._analytics_cache[1]
    assert "metadatas" not in cached_snapshot
    assert len(cached_snapshot["recent_activities"]) == analytics.MAX_RECENT_ACTIVITY

    # Wait past TTL: cache must evict automatically rather than staying resident indefinitely.
    await asyncio.sleep(0.08)
    assert analytics._analytics_cache is None

    third = await analytics.load_analytics_data()
    assert third is not first
    assert scans == 2


@pytest.mark.asyncio
async def test_html_report_streams_full_sqlite_history_in_one_scan_without_caching(
    memory_archive, monkeypatch
):
    now = datetime.now(UTC)
    old_ts = int((now - timedelta(days=45)).timestamp())
    recent_ts = int((now - timedelta(days=2)).timestamp())

    records = [
        Memory(
            "old-renamed",
            "doc",
            {
                "platform": "discord",
                "user_id": "7",
                "username": "old_alias",
                "chat_id": "12",
                "chat_title": "Old Room",
                "guild_id": "4",
                "guild_name": "Old Guild",
                "timestamp": old_ts,
            },
            "p",
        ),
        Memory(
            "old-historic-only",
            "doc",
            {
                "platform": "telegram",
                "user_id": "999",
                "username": "historic_user",
                "chat_id": "999",
                "timestamp": old_ts,
            },
            "p",
        ),
    ]
    # Add 120 newer records so historic records sit well beyond the 100-item summary cap.
    for idx in range(120):
        records.append(
            Memory(
                f"new-{idx}",
                "doc",
                {
                    "platform": "discord",
                    "user_id": "7" if idx == 119 else f"u_{idx % 5}",
                    "username": "current_alias" if idx == 119 else f"active_{idx % 5}",
                    "chat_id": "12",
                    "chat_type": "GROUP",
                    "chat_title": "Current Room" if idx == 119 else "",
                    "guild_id": "4",
                    "guild_name": "Current Guild" if idx == 119 else "",
                    "trigger": "mention",
                    "deliveries": "text",
                    "timestamp": recent_ts + idx,
                },
                "p",
            )
        )
    memory_archive.insert(records)

    scans = 0
    original = memory_archive.all_metadata

    def counted_stream():
        nonlocal scans
        scans += 1
        return original()

    monkeypatch.setattr(memory_archive, "all_metadata", counted_stream)
    monkeypatch.setattr(
        analytics,
        "load_token_usage",
        lambda: [
            TokenUsageRecord(
                day=(now - timedelta(days=2)).date().isoformat(),
                provider="gemini",
                model="gemini-test",
                stage="chat",
                requests=10,
                input_tokens=1000,
                cached_input_tokens=200,
                output_tokens=300,
            )
        ],
    )

    with await asyncio.to_thread(analytics._build_analytics_report) as document:
        html = document.read().decode("utf-8")

    assert scans == 1
    assert analytics._analytics_cache is None

    soup = BeautifulSoup(html, "html.parser")
    assert soup.select(".metrics dd")[0].get_text() == "122"
    assert "@historic_user" in soup.get_text()
    assert "@current_alias" in soup.get_text()
    assert "old_alias" not in soup.get_text()
    assert "Current Room" in soup.get_text()
    assert "Current Guild" in soup.get_text()
    assert "Old Guild" not in soup.get_text()
    assert "1,500" in soup.select_one("#tokens").get_text()

    activity_times = [row.select("td")[0].get_text() for row in soup.select("#activity tbody tr")]
    assert len(activity_times) == 25
    assert activity_times == sorted(activity_times, reverse=True)


def test_metadata_stream_closes_generator_on_exception(monkeypatch):
    closed = False

    def failing_stream():
        nonlocal closed
        try:
            yield {"platform": "telegram", "user_id": "1", "timestamp": 100}
            raise RuntimeError("boom")
        finally:
            closed = True

    monkeypatch.setattr(analytics, "get_archive", lambda: SimpleNamespace(all_metadata=failing_stream))

    with pytest.raises(RuntimeError, match="boom"):
        analytics._compute_analytics_data()
    assert closed
