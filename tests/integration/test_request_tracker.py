import asyncio
import json
import subprocess
import sys
from dataclasses import replace
from unittest.mock import AsyncMock

from shin_ai.core import handler
from shin_ai.platforms.models import UnifiedChat, UnifiedMessage, UnifiedUser
from shin_ai.services import request_tracker


class _Platform:
    platform_name = "telegram"
    coordination_scope = "telegram:test"


def _message(id):
    return UnifiedMessage(
        "telegram",
        id,
        UnifiedChat(10, "Test", "GROUP"),
        UnifiedUser(20, "user", "User", False),
        text="message content",
        mentioned=True,
    )


def test_tracker_records_live_requests_and_scheduler_outcomes(tmp_path, monkeypatch, override_settings):
    database = tmp_path / "requests.sqlite3"
    override_settings(request_tracker, "request_tracker", database_path=database, max_records=20)
    settings = override_settings(
        handler,
        "runtime",
        max_concurrent_interactions=1,
        per_chat_queue_size=1,
        max_pending_interactions=1,
        shutdown_grace_seconds=0.01,
    )
    monkeypatch.setattr(
        handler, "get_settings", lambda: replace(settings, min_delay_seconds=0, max_delay_seconds=0)
    )
    monkeypatch.setattr(handler, "_interaction_scheduler", None)
    monkeypatch.setattr(handler, "_shutting_down", False)
    monkeypatch.setattr(handler, "_claim_event", AsyncMock(return_value=(True, None)))

    async def scenario():
        started = asyncio.Event()

        async def run_interaction(*_args):
            started.set()
            await asyncio.Future()

        monkeypatch.setattr(handler, "_run_interaction", run_interaction)
        platform = _Platform()
        try:
            await handler.process_message(platform, _message(1))
            await asyncio.wait_for(started.wait(), timeout=2)
            await handler.process_message(platform, _message(2))
            await handler.process_message(platform, _message(3))

            records = {row["message_id"]: row for row in request_tracker.list_requests(database)}
            assert records["1"]["status"] == "running"
            assert records["2"]["status"] == "queued"
            assert records["3"]["status"] == "rejected"
            assert records["3"]["reason"] == "global_queue_full"
        finally:
            await handler.shutdown_interaction_scheduler()

        records = {row["message_id"]: row for row in request_tracker.list_requests(database)}
        assert records["1"]["status"] == "cancelled"
        assert records["2"]["status"] == "dropped"
        assert records["2"]["reason"] == "scheduler_shutdown"
        assert records["1"]["request_id"] == handler._interaction_id(platform, _message(1))
        return records["1"]["request_id"]

    rid = asyncio.run(scenario())
    command = [
        sys.executable,
        "-m",
        "shin_ai.services.request_tracker",
        "--database",
        str(database),
        "--id",
        rid,
    ]
    output = subprocess.check_output(command, text=True)
    record = json.loads(output)
    assert record["status"] == "cancelled"
    assert record["request_id"] == rid
    assert "message content" not in output


def test_tracker_retains_latest_attempts_and_keeps_terminal_state(tmp_path, override_settings):
    database = tmp_path / "requests.sqlite3"
    override_settings(request_tracker, "request_tracker", database_path=database, max_records=2)

    async def scenario():
        for number in range(3):
            trace = request_tracker.RequestTrace("same_rid", "discord", "1", str(number))
            await request_tracker.track_request(trace, "delivered")
            await request_tracker.track_request(trace, "queued")
            await request_tracker.track_request(trace, "running")

    asyncio.run(scenario())
    rows = request_tracker.list_requests(database, request_id="same_rid")
    assert [(row["message_id"], row["status"]) for row in rows] == [("2", "delivered"), ("1", "delivered")]


def test_out_of_order_completion_cannot_evict_newest_attempt(tmp_path, override_settings):
    database = tmp_path / "requests.sqlite3"
    override_settings(request_tracker, "request_tracker", database_path=database, max_records=1)

    async def scenario():
        older = request_tracker.RequestTrace("older", "discord", "1", "1", started_at=1)
        newer = request_tracker.RequestTrace("newer", "discord", "1", "2", started_at=2)
        await request_tracker.track_request(older, "running")
        await request_tracker.track_request(newer, "delivered")
        await request_tracker.track_request(older, "delivered")

    asyncio.run(scenario())
    assert [row["request_id"] for row in request_tracker.list_requests(database)] == ["newer"]
