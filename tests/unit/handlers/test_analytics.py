import asyncio
import time
from datetime import UTC, datetime
from unittest.mock import Mock

import pytest

from shin_ai.handlers import analytics
from shin_ai.handlers.analytics_report import render_analytics_report
from shin_ai.utils.db import Memory


def record(key, timestamp, **metadata):
    return Memory(str(key), "doc", {"timestamp": timestamp, **metadata}, "passage")


def test_summary_keeps_exact_totals_and_only_latest_activity(memory_archive, monkeypatch):
    now = int(time.time())
    monkeypatch.setattr(analytics, "load_token_usage", lambda: ())
    records = [
        record("historical", now - 400 * 86400, username="elder", user_id="old", chat_id="dm"),
        record("title", now - 100 * 86400, chat_id="group", chat_title="Founders"),
        record("undated", "invalid", chat_id="dm"),
    ]
    for i in range(120):
        age = (300, 7200, 3 * 86400, 15 * 86400, 60 * 86400)[i // 24]
        records.append(record(i, now - age, user_id=str(i), chat_id="group", username=f"user{i}"))
    memory_archive.insert(records)
    snapshot = analytics._compute_analytics_data()

    assert "metadatas" not in snapshot
    assert snapshot["total_interactions"] == 123
    windows = ["1h", "24h", "7d", "30d", "year"]
    assert [snapshot[f"last_{w}_interactions"] for w in windows] == [24, 48, 72, 96, 121]
    assert snapshot["user_counts"][("Telegram", "old", "elder")] == 1
    assert snapshot["chat_counts"][("Telegram", "dm")] == 2
    assert snapshot["chat_label_by_id"][("Telegram", "group")] == "Founders"
    assert snapshot["chat_label_by_id"][("Telegram", "dm")] == "Private with @elder"
    assert [row["user_id"] for row in snapshot["recent_activities"]] == [str(i) for i in range(100)]
    text, _ = analytics._render_view(snapshot, "activity", 4)
    assert "Showing 81-100 of 100" in text


@pytest.mark.asyncio
async def test_summary_cache_expires_without_another_command(memory_archive, monkeypatch):
    monkeypatch.setattr(analytics, "_analytics_cache", None)
    monkeypatch.setattr(analytics, "load_token_usage", lambda: ())
    loop = asyncio.get_running_loop()
    scheduled = Mock(wraps=loop.call_later)
    monkeypatch.setattr(loop, "call_later", scheduled)
    first = await analytics.load_analytics_data()
    assert await analytics.load_analytics_data() is first
    created, _ = analytics._analytics_cache
    scheduled.assert_any_call(analytics._ANALYTICS_CACHE_TTL_SECONDS, analytics._expire_snapshot, created)
    analytics._expire_snapshot(created)
    assert analytics._analytics_cache is None


def test_streamed_report_matches_full_history_including_ties(memory_archive, monkeypatch):
    now = datetime(2026, 11, 20, 12, tzinfo=UTC)
    records = [
        record(
            i,
            int(now.timestamp()) - (i // 2 + 1) * 86400,
            user_id=str(i % 5),
            username=f"user_{i}",
            chat_id="12",
            chat_title=f"Room {i}",
            platform="discord",
            guild_id="4",
            guild_name="Team",
            trigger="mention",
        )
        for i in reversed(range(125))
    ]
    records.append(record("legacy", str(int(now.timestamp()) - 90 * 86400), user_id="old"))
    records.append(record("undated", "invalid", user_id="other"))
    memory_archive.insert(records)
    monkeypatch.setattr(analytics, "load_token_usage", lambda: ())
    monkeypatch.setattr(analytics, "_analytics_cache", None)
    monkeypatch.setattr(analytics, "datetime", Mock(now=Mock(return_value=now)))

    rows = sorted(
        (r.metadata for r in records), key=lambda m: analytics._safe_int(m["timestamp"]), reverse=True
    )
    with render_analytics_report(rows, now) as expected, analytics._build_analytics_report() as streamed:
        assert streamed.getvalue() == expected.getvalue()
    assert analytics._analytics_cache is None
