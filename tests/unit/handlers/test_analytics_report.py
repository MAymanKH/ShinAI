from datetime import UTC, datetime, timedelta

from bs4 import BeautifulSoup

from shin_ai.handlers.analytics_report import render_analytics_report
from shin_ai.services.token_usage import TokenUsageRecord


def test_report_groups_platform_ids_and_handles_legacy_metadata():
    now = datetime(2026, 11, 20, 12, tzinfo=UTC)
    recent = int((now - timedelta(days=1)).timestamp())
    earlier = int((now - timedelta(days=40)).timestamp())
    visible_name = '<img src="https://example.invalid">'
    records = [
        {
            "platform": "discord",
            "user_id": "7",
            "username": "renamed",
            "chat_id": "12",
            "chat_type": "GROUP",
            "chat_title": visible_name,
            "guild_id": "4",
            "guild_name": "Team",
            "trigger": "mention",
            "deliveries": "reaction,text",
            "timestamp": recent,
        },
        {"user_id": "7", "chat_id": "7", "timestamp": recent},
        {
            "platform": "discord",
            "user_id": "7",
            "username": "oldname",
            "chat_id": "12",
            "guild_id": "4",
            "timestamp": earlier,
        },
        {"platform": "discord", "user_id": "7", "chat_id": "13", "guild_id": "4", "timestamp": earlier},
        {"platform": "whatsapp", "chat_id": "123@g.us", "timestamp": "invalid"},
    ]

    with render_analytics_report(records, now) as document:
        soup = BeautifulSoup(document.read(), "html.parser")

    assert [node.get_text() for node in soup.select(".metrics dt")] == [
        "Saved interactions",
        "Platform accounts",
        "Chats & channels",
        "Total tokens",
    ]
    assert [node.get_text() for node in soup.select(".metrics dd")] == ["5", "2", "4", "0"]
    assert [node.get_text() for node in soup.select("#people p strong")] == ["2", "1", "1", "0"]
    assert soup.select_one('.day[data-tip="Nov 19 UTC, 2 saved interactions"]')
    assert soup.select_one('.heat td[data-tip="Thu 12:00 UTC, 2 saved interactions"]')
    assert visible_name in soup.get_text()
    assert soup.find("img") is None
    assert "oldname" not in soup.get_text()
    assert "Team · 1 saved in 30 days" in soup.select_one("#servers details summary").get_text()
    assert [cell.get_text() for cell in soup.select("#servers tbody tr:first-child td")] == [
        visible_name,
        "12",
        "1",
        "2",
    ]
    classification = soup.select_one("#interaction-types").get_text()
    assert "Mention or name call" in classification
    assert "Reaction" in classification
    assert "Text" in classification
    assert len(soup.select("#activity tbody tr")) == 4


def test_report_compares_complete_periods_and_ranks_recent_activity_first():
    now = datetime(2026, 11, 20, 12, tzinfo=UTC)
    records = [
        {
            "platform": "discord",
            "user_id": "3",
            "chat_id": "30",
            "username": "today",
            "timestamp": now.timestamp(),
        },
        *(
            {
                "platform": "discord",
                "user_id": "1",
                "chat_id": "10",
                "username": "recent",
                "timestamp": (now - timedelta(days=age)).timestamp(),
            }
            for age in (1, 30)
        ),
        *(
            {
                "platform": "discord",
                "user_id": "2",
                "chat_id": "20",
                "username": "historical",
                "timestamp": (now - timedelta(days=age)).timestamp(),
            }
            for age in (31, 60, 61)
        ),
    ]
    with render_analytics_report(records, now) as document:
        soup = BeautifulSoup(document.read(), "html.parser")

    assert [node.get_text() for node in soup.select("#usage p strong")] == ["2", "2", "1"]
    assert [node.get_text() for node in soup.select("#people p strong")] == ["1", "1", "0", "1"]
    assert [node.get_text() for node in soup.select("#platforms tbody td")] == [
        "Discord",
        "2",
        "2",
        "1",
        "1",
        "6",
    ]
    assert "@recent" in soup.select_one("#people details:first-of-type tbody tr").get_text()
    assert "@historical" in soup.select_one("#people details:last-of-type tbody tr").get_text()
    assert [node.get_text() for node in soup.select("#chats .grid details:first-of-type tbody td.num")] == [
        "1",
        "2",
        "2",
    ]


def test_report_with_no_saved_interactions():
    with render_analytics_report([], datetime(2026, 11, 20, tzinfo=UTC)) as document:
        soup = BeautifulSoup(document.read(), "html.parser")

    assert [node.get_text() for node in soup.select(".metrics dd")] == ["0"] * 4
    assert [node.get_text() for node in soup.select(".token-metrics dd")] == ["0", "0", "—"]
    assert "No dated interactions in this period." in soup.get_text()
    assert "No dated token spend in this period." in soup.get_text()
    assert "No dated model requests in this period." in soup.get_text()


def test_report_renders_spent_tokens_categories_and_request_history():
    now = datetime(2026, 11, 20, 12, tzinfo=UTC)
    usage = [
        # Today (UTC): counted in all-time and "Today so far", excluded from the 30 complete days.
        TokenUsageRecord(
            day="2026-11-20",
            provider="gemini",
            model="gemini-3-flash",
            stage="chat",
            requests=3,
            input_tokens=500,
            cached_input_tokens=1_000,
            output_tokens=200,
            cached_output_tokens=25,
        ),
        # Inside last 30 complete days.
        TokenUsageRecord(
            day="2026-11-19",
            provider="gemini",
            model="gemini-3-flash",
            stage="chat",
            requests=5,
            input_tokens=2_000,
            cached_input_tokens=6_000,
            output_tokens=800,
            cached_output_tokens=100,
        ),
        TokenUsageRecord(
            day="2026-11-19",
            provider="gemini",
            model="gemini-decision-2",
            stage="preflight",
            requests=4,
            input_tokens=400,
            cached_input_tokens=0,
            output_tokens=0,
            cached_output_tokens=0,
        ),
        # Inside previous 30 complete days.
        TokenUsageRecord(
            day="2026-10-15",
            provider="openai<script>",
            model="gpt-test",
            stage="chat",
            requests=2,
            input_tokens=1_000,
            cached_input_tokens=500,
            output_tokens=300,
            cached_output_tokens=0,
        ),
        # Future day relative to snapshot must be ignored.
        TokenUsageRecord(
            day="2026-11-21",
            provider="gemini",
            model="gemini-3-flash",
            stage="chat",
            requests=99,
            input_tokens=99_000,
            cached_input_tokens=0,
            output_tokens=0,
            cached_output_tokens=0,
        ),
    ]

    with render_analytics_report([], now, token_usage=usage) as document:
        soup = BeautifulSoup(document.read(), "html.parser")

    # Top metrics strip shows recorded total tokens when no untracked interactions can be calibrated.
    assert [node.get_text() for node in soup.select(".metrics dd")] == ["0", "0", "0", "12,825"]
    # Token totals live inside #tokens: 1,725 (today) + 9,300 (Nov 19) + 1,800 (Oct 15) = 12,825.
    assert [node.get_text() for node in soup.select(".token-metrics dd")] == ["12,825", "14", "65.8%"]
    # Headline numbers: last 30 complete days (9,300 / 9), prior 30d (1,800 / 2), today so far (1,725 / 3).
    assert [node.get_text() for node in soup.select("#tokens > p strong")] == [
        "9,300",
        "9",
        "1,800",
        "2",
        "1,725",
        "3",
    ]
    # Stacked token bars & daily request bars cover the 30 complete days through Nov 19 (excluding today).
    nov_19_tokens = soup.select_one(
        '#tokens .day-stack[data-tip="Nov 19 UTC, 9,300 tokens (9 reqs) · '
        'In 2,400 · Cached in 6,000 · Out 800 · Cached out 100"]'
    )
    assert nov_19_tokens is not None
    assert len(nov_19_tokens.select("span")) == 4
    assert soup.select_one('#tokens .day-stack[data-tip^="Nov 20"]') is None
    assert soup.select_one('#tokens .day[data-tip="Nov 19 UTC, 9 model requests"]') is not None
    assert soup.select_one('#tokens .day[data-tip^="Nov 20"]') is None

    # All 4 categories appear in the category breakdown with exact counts.
    category_items = [
        (li.select("span")[0].get_text(), li.select("span")[1].get_text())
        for li in soup.select("#tokens .grid > div:first-child .bars li")
    ]
    assert category_items == [
        ("Input", "3,900 (30.4%)"),
        ("Cached input", "7,500 (58.5%)"),
        ("Output", "1,300 (10.1%)"),
        ("Cached output", "125 (1.0%)"),
    ]

    # Provider/model names are HTML-escaped and sorted by total tokens descending.
    assert soup.find("script", string=lambda text: text and "openai" in text) is None
    model_rows = [
        [cell.get_text() for cell in row.select("td")]
        for row in soup.select("#tokens .grid > div:last-child details tbody tr")
    ]
    assert model_rows == [
        ["gemini", "gemini-3-flash", "8", "2,500", "7,000", "1,000", "125", "10,625"],
        ["openai<script>", "gpt-test", "2", "1,000", "500", "300", "0", "1,800"],
        ["gemini", "gemini-decision-2", "4", "400", "0", "0", "0", "400"],
    ]


def test_report_plots_short_token_history_excluding_today_from_charts():
    now = datetime(2026, 12, 20, 22, 0, tzinfo=UTC)
    usage = [
        TokenUsageRecord(
            day="2026-12-19",
            provider="gemini",
            model="gemini-3-flash",
            stage="chat",
            requests=10,
            input_tokens=1_000,
            cached_input_tokens=500,
            output_tokens=200,
            cached_output_tokens=0,
        ),
        TokenUsageRecord(
            day="2026-12-20",
            provider="gemini",
            model="gemini-3-flash",
            stage="chat",
            requests=15,
            input_tokens=2_000,
            cached_input_tokens=1_000,
            output_tokens=300,
            cached_output_tokens=0,
        ),
    ]

    with render_analytics_report([], now, token_usage=usage) as document:
        soup = BeautifulSoup(document.read(), "html.parser")

    tokens_text = soup.select_one("#tokens").get_text()
    assert "over 1 complete tracked day since 2026-12-19 UTC" in tokens_text
    assert "Today so far: 3,300 tokens across 15 requests." in tokens_text
    assert "prior 30 days" not in tokens_text
    assert soup.select_one('#tokens .day[data-tip="Dec 19 UTC, 10 model requests"]') is not None
    assert soup.select_one('#tokens .day[data-tip^="Dec 20"]') is None
    # Expandable daily breakdown table omits leading untracked days and today.
    daily_rows = [row.select("td")[0].get_text() for row in soup.select("#tokens > details tbody tr")]
    assert daily_rows == ["2026-12-19"]


def test_report_estimates_untracked_tokens_and_excludes_partial_first_day():
    now = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)

    def day_ts(day: int) -> int:
        return int(datetime(2026, 12, day, 12, 0, tzinfo=UTC).timestamp())

    records = [
        # 10 untracked interactions on Dec 17 (before token tracking started).
        *(
            {"platform": "discord", "user_id": "1", "chat_id": "1", "timestamp": day_ts(17)}
            for _ in range(10)
        ),
        # 10 interactions on Dec 18, which only has partial token logs (1,000 tokens total).
        *(
            {"platform": "discord", "user_id": "1", "chat_id": "1", "timestamp": day_ts(18)}
            for _ in range(10)
        ),
        # 5 interactions on Dec 19 and 5 on Dec 20 (full tracked days: 1,000 tokens/interaction).
        *({"platform": "discord", "user_id": "1", "chat_id": "1", "timestamp": day_ts(19)} for _ in range(5)),
        *({"platform": "discord", "user_id": "1", "chat_id": "1", "timestamp": day_ts(20)} for _ in range(5)),
    ]
    usage = [
        TokenUsageRecord("2026-12-18", "gemini", "m", "chat", 1, 1_000, 0, 0),
        TokenUsageRecord("2026-12-19", "gemini", "m", "chat", 5, 5_000, 0, 0),
        TokenUsageRecord("2026-12-20", "gemini", "m", "chat", 5, 5_000, 0, 0),
    ]

    with render_analytics_report(records, now, token_usage=usage) as document:
        soup = BeautifulSoup(document.read(), "html.parser")

    # Recorded = 11,000. Full-day rate = 1,000 tok/interaction.
    # Estimated = 10 * 1,000 (Dec 17) + (10 * 1,000 - 1,000) (Dec 18 partial) = 19,000.
    # Combined total = 30,000.
    assert [node.get_text() for node in soup.select(".metrics dd")] == ["30", "1", "1", "~30,000"]
    assert "estimated" not in soup.select_one('section[aria-label="All-time totals"]').get_text()
    assert "estimated" not in soup.select_one("footer").get_text()
    tokens_text = soup.select_one("#tokens").get_text()
    assert "~19,000 estimated" in tokens_text
    assert "~1,000/interaction" in tokens_text


def test_report_streams_arbitrary_order_preserving_historic_counts_labels_and_recent_order():
    now = datetime(2026, 11, 20, 12, tzinfo=UTC)
    records = []
    # 35 dated records spanning historic (>30d) and recent (<=30d) windows.
    for idx in range(35):
        when = now - timedelta(days=idx + 1, hours=idx % 5)
        username = "" if idx == 0 else ("latest_name" if idx == 1 else f"old_name_{idx}")
        records.append(
            {
                "platform": "discord",
                "user_id": "1" if idx < 5 else str(idx),
                "username": username if idx < 5 else f"user_{idx}",
                "chat_id": "100" if idx < 3 else str(200 + idx),
                "chat_type": "GROUP" if idx == 2 else "",
                "chat_title": "" if idx == 0 else ("Latest Title" if idx == 1 else f"Old Title {idx}"),
                "guild_id": "g1",
                "guild_name": "Newest Guild" if idx == 0 else "Older Guild",
                "trigger": "mention",
                "deliveries": "text",
                "timestamp": int(when.timestamp()),
            }
        )
    # Undated record with a label that must not override dated labels.
    records.append(
        {
            "platform": "discord",
            "user_id": "1",
            "username": "undated_name",
            "chat_id": "100",
            "chat_title": "Undated Title",
            "timestamp": "invalid",
        }
    )

    with render_analytics_report(records, now) as doc_newest:
        expected_html = doc_newest.read().decode("utf-8")

    # Oldest-first (typical SQLite scan order) and a one-shot generator in mixed order must match.
    oldest_first = list(reversed(records))
    mixed_order = records[10:] + list(reversed(records[:10]))

    with render_analytics_report(oldest_first, now) as doc_oldest:
        oldest_html = doc_oldest.read().decode("utf-8")
    with render_analytics_report((row for row in mixed_order), now) as doc_stream:
        stream_html = doc_stream.read().decode("utf-8")

    assert oldest_html == expected_html
    assert stream_html == expected_html

    soup = BeautifulSoup(stream_html, "html.parser")
    assert soup.select(".metrics dd")[0].get_text() == "36"
    assert "@latest_name" in soup.get_text()
    assert "old_name_2" not in soup.get_text()
    assert "undated_name" not in soup.get_text()
    assert "Latest Title" in soup.get_text()
    assert "Newest Guild" in soup.get_text()
    assert "Older Guild" not in soup.get_text()
    activity_times = [row.select("td")[0].get_text() for row in soup.select("#activity tbody tr")]
    assert len(activity_times) == 25
    assert activity_times == sorted(activity_times, reverse=True)
