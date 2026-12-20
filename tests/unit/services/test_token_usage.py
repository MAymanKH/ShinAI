"""Tests for SQLite daily token usage persistence and log backfill."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime

import pytest

from shin_ai.providers.usage import log_generation_usage
from shin_ai.services import token_usage


def test_split_token_counts_avoids_double_counting_and_handles_edge_cases() -> None:
    assert token_usage.split_token_counts(1_000, 750, 120) == (250, 750, 120, 0)
    assert token_usage.split_token_counts(1_000, 750, 200, 50) == (250, 750, 150, 50)
    assert token_usage.split_token_counts(100, 150, 20, 30) == (0, 150, 0, 30)
    assert token_usage.split_token_counts(None, None, None, None) == (0, 0, 0, 0)
    assert token_usage.split_token_counts(-5, -1, -2, -3) == (0, 0, 0, 0)


def test_record_aggregates_by_day_provider_model_stage_and_persists_across_reopen(
    tmp_path, override_settings
) -> None:
    database = tmp_path / "token_usage.sqlite3"
    override_settings(token_usage, "token_usage", database_path=database)
    token_usage.close_token_usage_store_sync()

    day_one = datetime(2026, 11, 18, 10, 0, tzinfo=UTC).timestamp()
    day_two = datetime(2026, 11, 19, 14, 30, tzinfo=UTC).timestamp()

    token_usage.record_token_usage(
        provider="gemini",
        model="gemini-3-flash",
        stage="chat",
        input_tokens=1_000,
        cached_input_tokens=600,
        output_tokens=150,
        timestamp=day_one,
    )
    token_usage.record_token_usage(
        provider="gemini",
        model="gemini-3-flash",
        stage="chat",
        input_tokens=500,
        cached_input_tokens=200,
        output_tokens=50,
        cached_output_tokens=10,
        timestamp=day_one,
    )
    token_usage.record_token_usage(
        provider="openai",
        model="gpt-test",
        stage="preflight",
        input_tokens=300,
        cached_input_tokens=0,
        output_tokens=5,
        timestamp=day_two,
    )

    records = token_usage.load_token_usage()
    assert records == [
        token_usage.TokenUsageRecord(
            day="2026-11-18",
            provider="gemini",
            model="gemini-3-flash",
            stage="chat",
            requests=2,
            input_tokens=700,
            cached_input_tokens=800,
            output_tokens=190,
            cached_output_tokens=10,
        ),
        token_usage.TokenUsageRecord(
            day="2026-11-19",
            provider="openai",
            model="gpt-test",
            stage="preflight",
            requests=1,
            input_tokens=300,
            cached_input_tokens=0,
            output_tokens=5,
            cached_output_tokens=0,
        ),
    ]
    assert records[0].total_tokens == 1_700

    # Closing and reading directly from disk returns the same persisted totals.
    token_usage.close_token_usage_store_sync()
    assert token_usage.load_token_usage(database=database) == records


def test_disabled_database_path_is_a_noop(override_settings) -> None:
    override_settings(token_usage, "token_usage", database_path=None)
    token_usage.close_token_usage_store_sync()

    token_usage.record_token_usage(
        provider="gemini",
        model="gemini-3-flash",
        stage="chat",
        input_tokens=100,
        cached_input_tokens=50,
        output_tokens=20,
    )
    assert token_usage.load_token_usage() == []


def test_log_generation_usage_persists_record(tmp_path, override_settings) -> None:
    database = tmp_path / "usage_hook.sqlite3"
    override_settings(token_usage, "token_usage", database_path=database)
    token_usage.close_token_usage_store_sync()

    log_generation_usage(
        "openrouter",
        "anthropic/claude-3.5-sonnet",
        "chat",
        1,
        800,
        500,
        140,
        cached_output_tokens=20,
        duration_ms=320,
    )

    records = token_usage.load_token_usage()
    assert len(records) == 1
    row = records[0]
    assert (row.provider, row.model, row.stage, row.requests) == (
        "openrouter",
        "anthropic/claude-3.5-sonnet",
        "chat",
        1,
    )
    assert (row.input_tokens, row.cached_input_tokens, row.output_tokens, row.cached_output_tokens) == (
        300,
        500,
        120,
        20,
    )


def test_backfill_from_text_and_json_logs_is_idempotent(tmp_path) -> None:
    database = tmp_path / "backfill.sqlite3"
    text_log = tmp_path / "shinai_bot.log"
    json_log = tmp_path / "shinai_bot.json.log"

    text_log.write_text(
        "\n".join(
            [
                "2026-12-05 12:00:00.123 | INFO     | lifecycle.ready        | app:start:84 | Ready",
                "2026-12-05 12:01:02.456 | INFO     | provider.usage         | usage:log_generation_usage:60 | "
                "rid=abc | Model usage — provider=gemini model=gemini-3-flash stage=chat turn=1 "
                "input=1000 cached=700 output=120 cache_hit=70.0% duration_ms=400",
                "2026-12-05 12:02:03.789 | INFO     | provider.usage         | usage:log_generation_usage:60 | "
                "rid=def | Model usage — provider=gemini model=gemini-decision-2 stage=preflight turn=1 "
                "input=200 cached=0 output=0 cache_hit=0.0% duration_ms=90",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    json_log.write_text(
        "\n".join(
            [
                json.dumps({"event": "lifecycle.ready", "timestamp": "2026-12-06T08:00:00.000+00:00"}),
                json.dumps(
                    {
                        "timestamp": "2026-12-06T09:15:00.000+00:00",
                        "event": "provider.usage",
                        "fields": {
                            "provider": "openai",
                            "model": "gpt-test",
                            "stage": "chat",
                            "turn": 1,
                            "input_tokens": 500,
                            "cached_tokens": 100,
                            "output_tokens": 80,
                            "cached_output_tokens": 15,
                        },
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    imported, skipped = token_usage.backfill_from_log_files([text_log, json_log], database=database)
    assert (imported, skipped) == (3, 0)

    # Re-running the same files must not double-count.
    imported_again, skipped_again = token_usage.backfill_from_log_files(
        [text_log, json_log], database=database
    )
    assert (imported_again, skipped_again) == (0, 3)

    rows = token_usage.load_token_usage(database=database)
    by_key = {(row.provider, row.model, row.stage): row for row in rows}
    assert by_key["gemini", "gemini-3-flash", "chat"].input_tokens == 300
    assert by_key["gemini", "gemini-3-flash", "chat"].cached_input_tokens == 700
    assert by_key["gemini", "gemini-3-flash", "chat"].output_tokens == 120
    assert by_key["gemini", "gemini-decision-2", "preflight"].input_tokens == 200
    openai_row = by_key["openai", "gpt-test", "chat"]
    assert (
        openai_row.day,
        openai_row.input_tokens,
        openai_row.cached_input_tokens,
        openai_row.output_tokens,
        openai_row.cached_output_tokens,
    ) == ("2026-12-06", 400, 100, 65, 15)


def test_cli_backfill_and_dump(tmp_path) -> None:
    database = tmp_path / "cli.sqlite3"
    json_log = tmp_path / "usage.jsonl"
    json_log.write_text(
        json.dumps(
            {
                "timestamp": "2026-12-10T10:00:00.000+00:00",
                "event": "provider.usage",
                "fields": {
                    "provider": "gemini",
                    "model": "gemini-3-flash",
                    "stage": "chat",
                    "input_tokens": 400,
                    "cached_tokens": 100,
                    "output_tokens": 50,
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    backfill_out = subprocess.check_output(
        [
            sys.executable,
            "-m",
            "shin_ai.services.token_usage",
            "--database",
            str(database),
            "--backfill-logs",
            str(json_log),
        ],
        text=True,
    )
    assert "Imported 1 usage entries (0 duplicates skipped)." in backfill_out
    assert "Stored UTC days: 1 (2026-12-10 to 2026-12-10)." in backfill_out

    dump_out = subprocess.check_output(
        [sys.executable, "-m", "shin_ai.services.token_usage", "--database", str(database)],
        text=True,
    )
    dumped = json.loads(dump_out.strip())
    assert dumped["day"] == "2026-12-10"
    assert dumped["total_tokens"] == 450


def test_backfill_supports_gzip_and_iso_timestamps(tmp_path) -> None:
    import gzip

    database = tmp_path / "gz.sqlite3"
    gz_log = tmp_path / "shinai_bot.log.2.gz"
    with gzip.open(gz_log, "wt", encoding="utf-8") as handle:
        handle.write(
            "2026-12-14T23:30:00.123Z 23:30:00 | INFO | provider.usage | "
            "Model usage — provider=my_gemini model=gemini-3-flash stage=chat turn=1 "
            "input=900 cached=300 output=100 cache_hit=33.3% duration_ms=250\n"
        )

    imported, skipped = token_usage.backfill_from_log_files([gz_log], database=database)
    assert (imported, skipped) == (1, 0)
    rows = token_usage.load_token_usage(database=database)
    assert len(rows) == 1
    assert (rows[0].day, rows[0].input_tokens, rows[0].cached_input_tokens, rows[0].output_tokens) == (
        "2026-12-14",
        600,
        300,
        100,
    )


@pytest.mark.asyncio
async def test_gemini_transcription_logs_and_persists_interaction_usage(
    tmp_path, monkeypatch, override_settings
) -> None:
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from shin_ai.services import transcription_backends

    database = tmp_path / "transcribe_usage.sqlite3"
    override_settings(token_usage, "token_usage", database_path=database)
    token_usage.close_token_usage_store_sync()

    fake_response = SimpleNamespace(
        output_text="hello world",
        usage=SimpleNamespace(
            total_input_tokens=640,
            total_cached_tokens=40,
            total_output_tokens=25,
            total_thought_tokens=5,
        ),
    )
    fake_client = SimpleNamespace(
        aio=SimpleNamespace(
            interactions=SimpleNamespace(create=AsyncMock(return_value=fake_response)),
        )
    )
    monkeypatch.setattr(transcription_backends, "_get_genai_client", lambda _key: fake_client)

    cfg = transcription_backends.get_settings().transcription.gemini
    text = await transcription_backends._call_gemini_transcribe_once(
        "secret",
        b"audio-bytes",
        "audio/ogg",
        cfg,
        provider_name="my_gemini",
    )
    assert text == "hello world"

    records = token_usage.load_token_usage()
    assert len(records) == 1
    assert (
        records[0].provider,
        records[0].model,
        records[0].stage,
        records[0].input_tokens,
        records[0].cached_input_tokens,
        records[0].output_tokens,
        records[0].cached_output_tokens,
    ) == ("my_gemini", cfg.model, "transcription", 600, 40, 30, 0)
