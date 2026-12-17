from html import escape

from pyrogram import Client, StopPropagation, filters
from pyrogram.enums import ParseMode
from pyrogram.types import Message

from shin_ai.handlers.common import COMMAND_HANDLER_GROUP
from shin_ai.providers.gemini_stats import (
    STATS_SUBTITLE,
    STATS_TITLE,
    ModelHealthEntry,
    ProviderStatsSection,
    collect_gemini_stats,
    format_model_counts,
    status_indicator,
    summarize_model_health,
)
from shin_ai.settings import get_settings
from shin_ai.utils.rate_limit import check_gstats_rate_limit

# Telegram enforces a 4,096 UTF-16 code unit limit (8,192 bytes in UTF-16-LE).
# Stay slightly below on the raw HTML payload so both raw and rendered text stay well within bounds.
TELEGRAM_MAX_MESSAGE_UTF16_BYTES = 8_000


def _format_html_model_lines(entry: ModelHealthEntry) -> list[str]:
    dot = status_indicator(entry)
    model_code = f"<code>{escape(entry.model)}</code>"
    tags = []
    if entry.rank is None:
        tags.append(entry.state)
    if entry.slow:
        tags.append("slow")
    if entry.rank is not None:
        title = f"{dot} <b>#{entry.rank}</b> {model_code}"
    else:
        title = f"{dot} {model_code}"
    if tags:
        title += f" · <i>{escape(' · '.join(tags))}</i>"

    counts = format_model_counts(entry, ratio=f"<b>{entry.eligible_keys}/{entry.total_keys}</b>")
    lines = [f"{title}\n{counts}"]
    for issue in entry.issues:
        detail = f"• <code>{escape(issue.key)}</code>: {escape(issue.reason)}"
        if issue.error:
            detail += f" — {escape(issue.error)}"
        lines.append(detail)
    return lines


def format_telegram_stats_pages(
    sections: list[ProviderStatsSection],
    *,
    detailed: bool = False,
) -> list[str]:
    """Split Gemini health sections into Telegram-sized HTML pages."""
    if not sections:
        return ["No Gemini providers configured."]

    pages = [f"<b>{escape(STATS_TITLE)}</b>\n<i>{escape(STATS_SUBTITLE)}</i>"]
    for section in sections:
        header = f"<b>{escape(section.title)}</b>\n<blockquote>"
        footer = "</blockquote>"
        block = ""
        for entry in summarize_model_health(section.snapshot, detailed=detailed):
            model_lines = _format_html_model_lines(entry)
            # Keep the model summary together. Repeat its title line if a long
            # per-key issue list continues on the next page.
            for index, line in enumerate(model_lines):
                separator = "\n" if index else "\n\n"
                candidate = block + separator + line if block else header + line
                if (
                    len((pages[-1] + "\n\n" + candidate + footer).encode("utf-16-le"))
                    > TELEGRAM_MAX_MESSAGE_UTF16_BYTES
                ):
                    if block:
                        pages[-1] = (pages[-1] + "\n\n" + block + footer).strip()
                    pages.append("")
                    title = model_lines[0].splitlines()[0] + "\n" if index else ""
                    block = header + title + line
                else:
                    block = candidate
        if block:
            pages[-1] = (pages[-1] + "\n\n" + block + footer).strip()
    return pages


def _wants_all_sections(msg: Message) -> bool:
    command = getattr(msg, "command", None) or ()
    return [arg.casefold() for arg in command[1:]] == ["all"]


async def _reply_with_stats(msg: Message, *, detailed: bool, include_auxiliary: bool = False) -> None:
    sections = await collect_gemini_stats(include_auxiliary=include_auxiliary)
    for page in format_telegram_stats_pages(sections, detailed=detailed):
        await msg.reply_text(page, parse_mode=ParseMode.HTML)


def register(client) -> None:
    """Attach the Gemini health commands to the Telegram client."""

    @client.on_message(filters.command("gstats"), group=COMMAND_HANDLER_GROUP)
    async def stats_command(client: Client, msg: Message):
        """Display Gemini API key statistics."""
        if msg.from_user:
            # Rate limit check (admin is exempt)
            wait_time = check_gstats_rate_limit(msg.from_user.id)
            if wait_time > 0:
                await msg.reply_text(
                    f"⏳ Please wait {wait_time // 60}m {wait_time % 60}s before checking stats again."
                )
            else:
                await _reply_with_stats(msg, detailed=False, include_auxiliary=_wants_all_sections(msg))
        # A command is never conversation, so it stops here even when ignored.
        raise StopPropagation

    @client.on_message(filters.command("gstats_details"), group=COMMAND_HANDLER_GROUP)
    async def stats_details_command(client: Client, msg: Message):
        """Display detailed Gemini API key statistics (admin only)."""
        if msg.from_user and msg.from_user.id == get_settings().admin_user_id:
            await _reply_with_stats(msg, detailed=True, include_auxiliary=_wants_all_sections(msg))
        raise StopPropagation
